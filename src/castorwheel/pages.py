# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Read and write simple repository API project pages, and read advisories. No I/O."""

import html
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

ACCEPT = (
    "application/vnd.pypi.simple.v1+json, "
    "application/vnd.pypi.simple.v1+html;q=0.2, text/html;q=0.1"
)
API_VERSION = "1.4"
DIST = re.compile(r"\.(whl|tar\.gz|zip|tar\.bz2|tgz)$")


class PageError(ValueError):
    pass


@dataclass
class File:
    filename: str
    url: str
    hashes: dict[str, str] = field(default_factory=dict)
    size: int | None = None
    requires_python: str | None = None
    yanked: bool | str = False
    metadata: bool | dict[str, str] = (
        False  # hashes of the .metadata file, or True when it exists unhashed
    )
    upload_time: str | None = None

    @property
    def is_wheel(self) -> bool:
        return self.filename.endswith(".whl")


@dataclass
class Page:
    name: str
    files: list[File]
    status: dict[str, Any] | None = None


@dataclass(frozen=True)
class Advisory:
    """A published vulnerability, as far as it matters here: its names and what fixes it."""

    id: str
    aliases: tuple[str, ...]
    fixed_in: frozenset[Version]

    @property
    def name(self) -> str:
        """The CVE number where there is one, as that is the name people look up."""
        return next((a for a in (self.id, *self.aliases) if a.startswith("CVE-")), self.id)


def parse_advisories(body: bytes) -> list[Advisory]:
    """The vulnerabilities of one release, from the reply of PyPI's JSON API for that release.

    An advisory that was withdrawn is left out, and so is anything not in the expected
    form: what cannot be read lets nothing through a cool-down.
    """
    try:
        listed = json.loads(body).get("vulnerabilities") or []
    except (ValueError, AttributeError):
        return []
    out = []
    for entry in listed if isinstance(listed, list) else []:
        if not isinstance(entry, dict) or entry.get("withdrawn") or not entry.get("id"):
            continue
        fixed_in, aliases = entry.get("fixed_in") or [], entry.get("aliases") or []
        if not isinstance(fixed_in, list) or not isinstance(aliases, list):
            continue
        fixed = set()
        for text in fixed_in:
            try:
                fixed.add(Version(str(text)))
            except InvalidVersion:
                continue
        out.append(Advisory(str(entry["id"]), tuple(map(str, aliases)), frozenset(fixed)))
    return out


def safe_filename(name: str) -> bool:
    """File names come from the index, so they must not be able to leave their directory."""
    return bool(name) and not name.startswith(".") and not re.search(r"[/\\:\x00-\x1f]", name)


def _check_major(version: str) -> None:
    if version.split(".")[0] != "1":
        raise PageError(f"unsupported index API version {version}")


def parse(body: bytes, content_type: str, url: str, name: str) -> Page:
    page = (
        _parse_json(body, url)
        if "json" in content_type
        else _parse_html(body.decode("utf-8", "replace"), url)
    )
    seen: dict[str, File] = {}
    for f in page.files:  # PyTorch lists some files twice; the first entry with a hash wins
        if DIST.search(f.filename) and safe_filename(f.filename):
            old = seen.get(f.filename)
            if old is None or (not old.hashes and f.hashes):
                seen[f.filename] = f
    return Page(canonicalize_name(name), list(seen.values()), page.status)


def _parse_json(body: bytes, base: str) -> Page:
    data = json.loads(body)
    _check_major(str(data.get("meta", {}).get("api-version", "1.0")))
    files = []
    for f in data["files"]:
        meta = (
            f.get("core-metadata", f.get("dist-info-metadata", f.get("data-dist-info-metadata")))
            or False
        )
        files.append(
            File(
                f["filename"],
                urljoin(base, f["url"]),
                dict(f.get("hashes") or {}),
                f.get("size"),
                f.get("requires-python") or None,
                f.get("yanked") or False,
                meta,
                f.get("upload-time"),
            )
        )
    return Page(data.get("name", ""), files, data.get("project-status"))


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.base: str | None = None
        self.version = "1.0"
        self.links: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "base" and self.base is None:
            self.base = a.get("href")
        elif tag == "meta" and a.get("name") == "pypi:repository-version":
            self.version = a.get("content") or "1.0"
        elif tag == "a" and a.get("href"):
            self.links.append(a)


def _hashes(text: str | None) -> dict[str, str]:
    algorithm, _, digest = (text or "").partition("=")
    return {algorithm: digest} if digest else {}


def _parse_html(text: str, base: str) -> Page:
    parser = _Links()
    parser.feed(text)
    _check_major(parser.version)
    base = urljoin(base, parser.base) if parser.base else base
    files = []
    for a in parser.links:
        url, _, fragment = urljoin(base, a["href"] or "").partition("#")
        meta = a.get("data-core-metadata", a.get("data-dist-info-metadata"))
        files.append(
            File(
                unquote(urlsplit(url).path.rsplit("/", 1)[-1]),
                url,
                _hashes(fragment),
                None,
                a.get("data-requires-python") or None,
                (a["data-yanked"] or True) if "data-yanked" in a else False,
                False if meta is None or meta == "false" else (_hashes(meta) or True),
                a.get("data-upload-time"),
            )
        )
    return Page("", files)


def files(page: bytes) -> list[dict[str, Any]]:
    """The entries of a JSON project page, each of them whole.

    Whatever reads an entry goes by its having all that `to_entry` gives it. A page that is
    not in that form raises ValueError, KeyError or TypeError here, where the page can
    still be named, and not wherever one of its entries is first read.
    """
    found = json.loads(page)["files"]
    for e in found:
        meta = e["core-metadata"]
        whole = (
            all(isinstance(e[key], str) for key in ("filename", "url"))
            and isinstance(e["hashes"]["sha256"], str)
            and {"size", "yanked"} <= e.keys()
            and (not meta or isinstance(meta["sha256"], str))
        )
        if not whole:
            raise ValueError("an entry is not in the form of a file")
    return list(found)


def address(entry: dict[str, Any]) -> str:
    """Where an entry sends a client: its file's address, with its hash.

    It is what `render` writes as the link of the HTML page beside it, so `linked` gives
    the same for that page.
    """
    return f"{entry['url']}#sha256={entry['hashes']['sha256']}"


# What a link of the HTML page says of its file besides where it is, and how to speak of
# it. Under each of these the JSON page says something too, and a client is told the one or
# the other, by the page it asks for.
SAID = {
    "data-requires-python": "the Python that {} requires",
    "data-core-metadata": "the metadata of {}",
    "data-dist-info-metadata": "the metadata of {}",
    "data-yanked": "whether {} is withdrawn",
}


def said(entry: dict[str, Any]) -> dict[str, str]:
    """What the HTML page says of an entry's file: the attributes `render` gives its link."""
    out = {}
    if entry.get("requires-python"):
        out["data-requires-python"] = entry["requires-python"]
    if entry["core-metadata"]:
        value = "=".join(next(iter(entry["core-metadata"].items())))
        out["data-core-metadata"] = out["data-dist-info-metadata"] = value
    if entry["yanked"] is not False:
        out["data-yanked"] = entry["yanked"] if isinstance(entry["yanked"], str) else ""
    return out


def linked(page: bytes) -> dict[str, dict[str, str | None]]:
    """Where an HTML project page sends a client, and what it says of each file.

    That is the address of each of its links, with those of the link's attributes that
    `said` gives, so that the two can be set against each other.
    """
    parser = _Links()
    parser.feed(page.decode("utf-8", "replace"))
    return {a["href"] or "": {key: a[key] for key in SAID if key in a} for a in parser.links}


def filename(address: str) -> str:
    """The name of the file at an address that `address` or `linked` gave."""
    return unquote(address.partition("#")[0].rsplit("/", 1)[-1])


def to_entry(f: File, url: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "filename": f.filename,
        "url": url,
        "hashes": f.hashes,
        "size": f.size,
        "yanked": f.yanked,
        "core-metadata": f.metadata,
    }
    if f.requires_python:
        entry["requires-python"] = f.requires_python
    if f.upload_time:
        entry["upload-time"] = f.upload_time
    return entry


def render(
    name: str, entries: list[dict[str, Any]], versions: list[str], status: dict[str, Any] | None
) -> tuple[bytes, bytes]:
    """JSON and HTML pages.

    Equal input gives equal bytes, so an unchanged project adds nothing to a snapshot.
    """
    entries = sorted(entries, key=lambda e: e["filename"])
    data: dict[str, Any] = {
        "meta": {"api-version": API_VERSION},
        "name": name,
        "versions": versions,
        "files": entries,
    }
    if status:
        data["project-status"] = status
    rows = []
    for e in entries:
        attrs = "".join(f' {key}="{html.escape(value)}"' for key, value in said(e).items())
        link = address(e)
        rows.append(f'<a href="{html.escape(link)}"{attrs}>{html.escape(e["filename"])}</a><br/>')
    head = f'<meta name="pypi:repository-version" content="{API_VERSION}">'
    if status and status.get("status"):
        head += f'<meta name="pypi:project-status" content="{html.escape(status["status"])}">'
    text = (
        f"<!DOCTYPE html>\n<html><head>{head}<title>Links for {name}</title></head><body>\n"
        f"<h1>Links for {name}</h1>\n" + "\n".join(rows) + "\n</body></html>\n"
    )
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode(), text.encode()


def render_root(names: list[str]) -> tuple[bytes, bytes]:
    data = {"meta": {"api-version": API_VERSION}, "projects": [{"name": n} for n in names]}
    rows = "\n".join(f'<a href="{n}/">{n}</a><br/>' for n in names)
    return json.dumps(
        data, separators=(",", ":")
    ).encode(), f"<!DOCTYPE html>\n<html><body>\n{rows}\n</body></html>\n".encode()
