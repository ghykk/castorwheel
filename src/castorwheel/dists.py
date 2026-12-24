# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Read what a wheel or source archive declares, without running any of its code."""

import struct
import tarfile
import tomllib
import zipfile
import zlib
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path

from packaging.metadata import parse_email

LIMIT = 8 << 20  # no honest metadata file is larger


class DistError(ValueError):
    pass


@dataclass
class Info:
    requires: list[str] = field(default_factory=list)
    extras: list[str] = field(default_factory=list)
    requires_python: str | None = None
    build: list[str] = field(default_factory=list)  # source archives only
    complete: bool = (
        True  # False when the archive only knows its dependencies after running its build script
    )


def parse_metadata(data: bytes) -> Info:
    raw, _ = parse_email(data)
    return Info(
        raw.get("requires_dist", []), raw.get("provides_extra", []), raw.get("requires_python")
    )


# ------------------------------------------------------------------ wheels


def _is_metadata(name: str) -> bool:
    return name.count("/") == 1 and name.endswith(".dist-info/METADATA")


def wheel_metadata(path: Path) -> bytes:
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if _is_metadata(info.filename):
                if info.file_size > LIMIT:
                    raise DistError("METADATA is too large")
                return z.read(info)
    raise DistError("no METADATA in wheel")


def remote_wheel_metadata(size: int) -> Generator[tuple[int, int], bytes, bytes]:
    """Find METADATA in a remote wheel from a few byte ranges.

    Yields (start, stop) and expects those bytes to be sent back. Returns the file's contents.
    """
    start = max(0, size - 65_558)
    tail = yield start, size
    at = tail.rfind(b"PK\x05\x06")
    if at < 0:
        raise DistError("not a zip archive")
    length, offset = struct.unpack_from("<II", tail, at + 12)
    if offset == 0xFFFFFFFF or length == 0xFFFFFFFF:  # zip64
        locator = tail.rfind(b"PK\x06\x07", 0, at)
        if locator < 0:
            raise DistError("broken zip64 archive")
        (record,) = struct.unpack_from("<Q", tail, locator + 8)
        block = yield record, record + 56
        length, offset = struct.unpack_from("<QQ", block, 40)
    if length > 64 << 20 or offset + length > size:
        raise DistError("implausible zip directory")
    directory = (
        tail[offset - start : offset - start + length]
        if offset >= start
        else (yield offset, offset + length)
    )
    p = 0
    while p + 46 <= len(directory) and directory[p : p + 4] == b"PK\x01\x02":
        (method,) = struct.unpack_from("<H", directory, p + 10)
        packed, unpacked, n, extra, comment = struct.unpack_from("<IIHHH", directory, p + 20)
        (local,) = struct.unpack_from("<I", directory, p + 42)
        name = directory[p + 46 : p + 46 + n].decode("utf-8", "replace")
        if _is_metadata(name):
            if local == 0xFFFFFFFF:
                fields = directory[p + 46 + n : p + 46 + n + extra]
                q = 0
                while q + 4 <= len(fields):
                    kind, width = struct.unpack_from("<HH", fields, q)
                    if kind == 1:
                        (local,) = struct.unpack_from("<Q", fields, q + 4 + width - 8)
                    q += 4 + width
            if packed > LIMIT or unpacked > LIMIT:
                raise DistError("METADATA is too large")
            head = yield local, local + 30
            name_len, extra_len = struct.unpack_from("<HH", head, 26)
            body = local + 30 + name_len + extra_len
            data = yield body, body + packed
            return data if method == 0 else zlib.decompressobj(-15).decompress(data, LIMIT)
        p += 46 + n + extra + comment
    raise DistError("no METADATA in wheel")


# ------------------------------------------------------------------ source archives


def read_sdist(path: Path) -> Info:
    found: dict[str, bytes] = {}

    def want(name: str) -> str | None:
        parts = name.removeprefix("./").split("/")
        if len(parts) == 2 and parts[1] in ("PKG-INFO", "pyproject.toml", "setup.py", "setup.cfg"):
            return parts[1]
        if len(parts) >= 2 and parts[-1] == "requires.txt" and parts[-2].endswith(".egg-info"):
            return "requires.txt"
        return None

    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                for i in z.infolist():
                    if (key := want(i.filename)) and i.file_size <= LIMIT:
                        found[key] = z.read(i)
        else:
            with tarfile.open(path) as t:
                for m in t:
                    if m.isfile() and (key := want(m.name)) and m.size <= LIMIT:
                        handle = t.extractfile(m)
                        found[key] = handle.read() if handle else b""
    except (tarfile.TarError, zipfile.BadZipFile, EOFError, zlib.error, OSError) as e:
        raise DistError(f"unreadable archive: {e}") from e

    raw, _ = parse_email(found.get("PKG-INFO", b""))
    info = parse_metadata(found.get("PKG-INFO", b""))
    version = tuple(
        int(p) for p in (raw.get("metadata_version") or "0").split(".")[:2] if p.isdigit()
    )
    dynamic = {d.lower() for d in raw.get("dynamic", [])}
    static = version >= (2, 2) and "requires-dist" not in dynamic
    if not info.requires and "requires.txt" in found:
        info.requires = parse_requires_txt(found["requires.txt"].decode("utf-8", "replace"))
    info.complete = static or bool(info.requires) or "requires.txt" in found
    build = None
    if "pyproject.toml" in found:
        try:
            build = (
                tomllib.loads(found["pyproject.toml"].decode("utf-8"))
                .get("build-system", {})
                .get("requires")
            )
        except (tomllib.TOMLDecodeError, UnicodeDecodeError, AttributeError):
            build = None
    info.build = (
        [str(r) for r in build] if isinstance(build, list) else ["setuptools>=40.8.0", "wheel"]
    )
    return info


def parse_requires_txt(text: str) -> list[str]:
    """setuptools' older format: [extra:marker] headings followed by requirements."""
    out: list[str] = []
    section = ""
    for line in map(str.strip, text.splitlines()):
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
        elif line and not line.startswith("#"):
            extra, _, marker = section.partition(":")
            conditions = ([f"({marker})"] if marker else []) + (
                [f'extra == "{extra}"'] if extra else []
            )
            out.append(line + (" ; " + " and ".join(conditions) if conditions else ""))
    return out
