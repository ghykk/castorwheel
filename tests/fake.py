# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""An in-memory package index, served through httpx's mock transport."""

import hashlib
import io
import json
import tarfile
import zipfile
from collections.abc import Sequence
from html import escape
from urllib.parse import quote, unquote

import httpx


def wheel(
    name: str,
    version: str,
    requires: Sequence[str] = (),
    extras: Sequence[str] = (),
    python: str = "",
    tag: str = "py3-none-any",
    pad: int = 0,
) -> tuple[str, bytes]:
    stem = f"{name.replace('-', '_')}-{version}"
    lines = ["Metadata-Version: 2.3", f"Name: {name}", f"Version: {version}"]
    lines += [f"Requires-Python: {python}"] if python else []
    lines += [f"Provides-Extra: {e}" for e in extras] + [f"Requires-Dist: {r}" for r in requires]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        # A fixed time, so that the same wheel built twice is the same bytes.
        z.writestr(
            zipfile.ZipInfo("pad.bin"), bytes(i * 7 % 251 for i in range(pad)), zipfile.ZIP_STORED
        )
        z.writestr(zipfile.ZipInfo(f"{stem}.dist-info/METADATA"), "\n".join(lines) + "\n")
    return f"{stem}-{tag}.whl", out.getvalue()


def sdist(name: str, version: str, files: dict[str, str]) -> tuple[str, bytes]:
    stem = f"{name}-{version}"
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as t:
        for path, text in files.items():
            info = tarfile.TarInfo(f"{stem}/{path}")
            info.size = len(text.encode())
            t.addfile(info, io.BytesIO(text.encode()))
    return f"{stem}.tar.gz", out.getvalue()


def metadata_of(data: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return next(z.read(n) for n in z.namelist() if n.endswith("METADATA"))


class Index:
    """style "json" behaves like PyPI. "html" behaves like PyTorch.

    That means no sizes, no metadata files and no Python bounds.
    """

    def __init__(
        self,
        host: str,
        style: str = "json",
        *,
        metadata: bool = True,
        hashes: bool = True,
        ranges: bool = True,
        files: str | None = None,
    ) -> None:
        self.host, self.style, self.metadata, self.hashes, self.ranges = (
            host,
            style,
            metadata,
            hashes,
            ranges,
        )
        self.files = files or host  # another index's host: both then name the same addresses
        self.projects: dict[str, dict[str, bytes]] = {}
        self.yanked: set[str] = set()
        self.log: list[str] = []
        self.break_after: dict[
            str, int
        ] = {}  # filename -> cut the first reply off after so many bytes
        self.corrupt: set[str] = set()
        self.uploaded: dict[str, str] = {}  # file name -> when it arrived, where the index says
        # (project, version) -> the vulnerabilities PyPI's JSON API would list for that release
        self.advisories: dict[tuple[str, str], list[dict[str, object]]] = {}
        self.refuse: dict[str, int] = {}  # file name -> answer so many requests with HTTP 503
        self.short: set[str] = set()  # file names whose byte ranges come back cut off

    def add(self, project: str, *dists: tuple[str, bytes]) -> None:
        self.projects.setdefault(project, {}).update(dict(dists))

    def page(self, project: str) -> tuple[str, bytes]:
        files = self.projects[project]
        if self.style == "html":
            rows = []
            for n, d in files.items():
                digest = "#sha256=" + hashlib.sha256(d).hexdigest() if self.hashes else ""
                href = f"https://files.{self.files}/{project}/{quote(n)}{digest}"
                when = f' data-upload-time="{self.uploaded[n]}"' if n in self.uploaded else ""
                rows.append(f'<a href="{href}"{when}>{escape(n)}</a>')
            return "text/html", (
                "<html><body>" + "\n".join(rows + rows[:1]) + "</body></html>"
            ).encode()
        entries = []
        for n, d in files.items():
            sha = hashlib.sha256(d).hexdigest()
            meta = (
                {"sha256": hashlib.sha256(metadata_of(d)).hexdigest()}
                if n.endswith(".whl") and self.metadata
                else False
            )
            entries.append(
                {
                    "filename": n,
                    "url": f"https://files.{self.files}/{project}/{quote(n)}",
                    "hashes": {"sha256": sha},
                    "size": len(d),
                    "yanked": n in self.yanked,
                    "core-metadata": meta,
                    **({"upload-time": self.uploaded[n]} if n in self.uploaded else {}),
                }
            )
        return "application/vnd.pypi.simple.v1+json", json.dumps(
            {"meta": {"api-version": "1.4"}, "name": project, "files": entries}
        ).encode()

    def handle(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")
        self.log.append(f"{request.method} {request.url.path}")
        if request.url.host == self.host and parts[0] == "pypi" and parts[-1] == "json":
            if self.refuse.get("advisories", 0) > 0:
                self.refuse["advisories"] -= 1
                return httpx.Response(503)
            known = self.advisories.get((parts[1], parts[2]), [])
            return httpx.Response(200, json={"info": {}, "vulnerabilities": known})
        if request.url.host == self.host:
            if parts[-1] not in self.projects:
                return httpx.Response(404)
            kind, body = self.page(parts[-1])
            etag = f'"{hashlib.sha256(body).hexdigest()}"'
            if request.headers.get("if-none-match") == etag:
                return httpx.Response(304)
            return httpx.Response(200, content=body, headers={"content-type": kind, "etag": etag})
        project, name = parts[0], unquote(parts[1])
        if self.refuse.get(name, 0) > 0:
            self.refuse[name] -= 1
            return httpx.Response(503)
        if name.endswith(".metadata"):
            data = self.projects[project].get(name.removesuffix(".metadata"))
            return (
                httpx.Response(200, content=metadata_of(data))
                if data and self.metadata
                else httpx.Response(404)
            )
        data = self.projects[project].get(name)
        if data is None:
            return httpx.Response(404)
        if name in self.corrupt:
            data = data[:-1] + b"?"
        span = request.headers.get("range")
        if span and self.ranges:
            first, _, last = span.removeprefix("bytes=").partition("-")
            part = data[int(first) : int(last) + 1 if last else None]
            return httpx.Response(
                206, content=part[: len(part) // 2] if name in self.short else part
            )
        if cut := self.break_after.pop(name, 0):
            return httpx.Response(200, stream=Broken(data[:cut]))
        return httpx.Response(200, content=data, headers={"content-length": str(len(data))})


class Broken(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self.data = data

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        yield self.data
        raise httpx.ReadError("connection dropped")


def transport(*indexes: Index) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        index = next(i for i in indexes if request.url.host in (i.host, f"files.{i.host}"))
        return index.handle(request)

    return httpx.MockTransport(handle)
