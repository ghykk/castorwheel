# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""HTTP: paced per host, cached on disk, retried, resumable."""

import asyncio
import hashlib
import json
import os
import ssl
import time
from collections import defaultdict
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

import aiofiles
import httpx

from castorwheel.output import LOG
from castorwheel.store import aread, awrite
from castorwheel.store import digest as file_digest

RETRY = {408, 425, 429, 500, 502, 503, 504}
FRESH = 600  # seconds a cached page is used without asking again; PyPI and PyTorch both allow 600


def retry_after(value: str, now: float) -> float | None:
    """Seconds to wait, from either form of the Retry-After header: a number or a date."""
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - now)
    except (TypeError, ValueError):
        return None


class FetchError(RuntimeError):
    pass


@dataclass
class Reply:
    status: int
    content_type: str
    url: str
    body: bytes


class Net:
    def __init__(
        self,
        cache: Path,
        rate: float = 4,
        downloads: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff: float = 1,
        contact: str = "",
    ) -> None:
        self.cache, self.gap, self.backoff = cache, 1 / rate, backoff
        self._next: dict[str, float] = defaultdict(float)
        self._small, self._large = asyncio.Semaphore(16), asyncio.Semaphore(downloads)
        self._hold: dict[str, float] = defaultdict(
            float
        )  # a host that said "slow down" is left alone until then
        self.requests = 0
        self._whole: dict[Path, str] = {}  # the hash of each download this run fetched or checked
        self.client = httpx.AsyncClient(
            http2=transport is None,
            transport=transport,
            verify=ssl.create_default_context(),
            follow_redirects=True,
            timeout=httpx.Timeout(60, pool=None),
            headers={
                "User-Agent": f"castorwheel/0.1 ({contact})" if contact else "castorwheel/0.1",
                "Accept-Encoding": "gzip",
            },
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.client.aclose()

    async def _turn(self, url: str) -> None:
        """Wait for this request's turn at its host, and for any pause the host asked for."""
        host, now = urlsplit(url).netloc, time.monotonic()
        at = max(now, self._next[host])
        self._next[host] = at + self.gap
        self.requests += 1
        await asyncio.sleep(at - now)
        while (wait := self._hold[host] - time.monotonic()) > 0:
            await asyncio.sleep(wait)
            # leaving the pause one at a time, at the usual spacing
            now = time.monotonic()
            at = max(now, self._next[host])
            self._next[host] = at + self.gap
            await asyncio.sleep(at - now)

    def _pause(self, url: str, seconds: float) -> None:
        """The host said when to come back: every request to it waits until then."""
        host, seconds = urlsplit(url).netloc, min(seconds, 300)
        if self._hold[host] <= time.monotonic():
            LOG.warning("%s asked for a pause of %.0f seconds", host, seconds)
        self._hold[host] = time.monotonic() + seconds

    async def _request(
        self, method: str, url: str, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        problem = ""
        async with self._small:
            for attempt in range(6):
                await self._turn(url)
                try:
                    r = await self.client.request(method, url, headers=headers)
                except httpx.TransportError as e:
                    problem = repr(e)
                else:
                    if r.status_code not in RETRY:
                        return r
                    problem = f"HTTP {r.status_code}"
                    if (
                        wait := retry_after(r.headers.get("retry-after", ""), time.time())
                    ) is not None:
                        self._pause(url, wait)
                        continue
                await asyncio.sleep(self.backoff * 2**attempt)
        raise FetchError(f"{url}: {problem}")

    def _slot(self, kind: str, url: str, content: str | None = None) -> Path:
        """Where the cache keeps something that was fetched from an address or read out of it.

        An index can put other content at an address it has used. `content` is the hash it
        gives for what is there now: what was kept of the old content is then not found, and
        so never taken for the new. Without one there is only the address to go by.
        """
        name = hashlib.sha256((f"{url}#sha256={content}" if content else url).encode()).hexdigest()
        return self.cache / kind / name[:2] / name

    async def page(self, url: str, accept: str) -> Reply:
        """A project page: reused while fresh, then revalidated with its ETag."""
        slot = self._slot("pages", url)
        head: dict[str, str | int | None] = {}
        body = b""
        if (cached := await aread(slot)) is not None:
            first, _, body = cached.partition(b"\n")
            head = json.loads(first)
            if time.time() - slot.stat().st_mtime < FRESH:
                return Reply(int(head["status"] or 0), str(head["type"]), str(head["url"]), body)
        headers = {"Accept": accept} | (
            {"If-None-Match": str(head["etag"])} if head.get("etag") else {}
        )
        r = await self._request("GET", url, headers)
        if r.status_code == 304:
            slot.touch()
            return Reply(int(head["status"] or 0), str(head["type"]), str(head["url"]), body)
        if r.status_code not in (200, 404, 403, 410):
            raise FetchError(f"{url}: HTTP {r.status_code}")
        head = {
            "status": r.status_code,
            "type": r.headers.get("content-type", ""),
            "url": str(r.url),
            "etag": r.headers.get("etag"),
        }
        await awrite(slot, json.dumps(head).encode() + b"\n" + r.content)
        slot.touch()
        return Reply(r.status_code, str(head["type"]), str(r.url), r.content)

    async def constant(
        self, url: str, sha256: str | None = None, content: str | None = None
    ) -> bytes | None:
        """Something that stays as it is while the index says the same of it, such as a
        metadata file.

        `sha256` is the hash the index gives for it. A copy kept from before is used only if
        it still matches: the index may have put another file at the address since. Where
        there is no such hash, `content` is the hash of the file it belongs to, and the copy
        is kept for that file alone.

        None when absent or not as advertised.
        """
        slot = self._slot("constant", url, None if sha256 else content)
        cached = await aread(slot)
        if cached is not None and (not sha256 or hashlib.sha256(cached).hexdigest() == sha256):
            return cached
        r = await self._request("GET", url)
        if r.status_code != 200 or (sha256 and hashlib.sha256(r.content).hexdigest() != sha256):
            return None
        await awrite(slot, r.content)
        return r.content

    async def size(self, url: str, content: str | None = None) -> int | None:
        """A file's size, asked for once. `content` is the hash the index gives for the file."""
        slot = self._slot("size", url, content)
        if (cached := await aread(slot)) is not None:
            return int(cached)
        r = await self._request("HEAD", url, {"Accept-Encoding": "identity"})
        if r.status_code != 200 or "content-length" not in r.headers:
            return None
        await awrite(slot, r.headers["content-length"].encode())
        return int(r.headers["content-length"])

    async def span(self, url: str, start: int, stop: int) -> bytes:
        r = await self._request(
            "GET", url, {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
        )
        if r.status_code != 206:
            raise FetchError(f"{url}: no byte ranges (HTTP {r.status_code})")
        if len(r.content) != stop - start:
            raise FetchError(f"{url}: asked for {stop - start} bytes, got {len(r.content)}")
        return r.content

    async def file(self, url: str, sha256: str | None) -> tuple[Path, str, int]:
        """A whole file in the cache: the download kept from before if there is one, or a new one.

        Returns (path, sha256, size). A download an earlier run left is hashed before it is
        used, once a run. If the index now advertises another hash, another file has been
        put at the address, and that one is fetched in its place.
        """
        kept = self._slot("incoming", url)
        if not kept.is_file():
            self._whole.pop(kept, None)
        elif kept not in self._whole:
            self._whole[kept] = await asyncio.to_thread(file_digest, kept)
        if (have := self._whole.get(kept)) and (not sha256 or sha256 == have):
            return kept, have, kept.stat().st_size
        return await self.download(url, sha256)

    async def download(self, url: str, sha256: str | None) -> tuple[Path, str, int]:
        """Fetch a file into the cache, continuing where a dropped connection stopped.

        Returns (path, sha256, size). An advertised hash must match.
        """
        dest = self._slot("incoming", url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        async with self._large:
            part.unlink(missing_ok=True)
            digest, done, failures = hashlib.sha256(), 0, 0
            async with aiofiles.open(part, "wb") as out:
                while True:
                    await self._turn(url)
                    headers = {"Accept-Encoding": "identity"} | (
                        {"Range": f"bytes={done}-"} if done else {}
                    )
                    problem, before = "", done
                    try:
                        async with self.client.stream("GET", url, headers=headers) as r:
                            if done and r.status_code == 200:  # no resuming here: start over
                                await out.seek(0)
                                await out.truncate()
                                digest, done = hashlib.sha256(), 0
                            if r.status_code in (200, 206):
                                async for chunk in r.aiter_bytes(1 << 20):
                                    await out.write(chunk)
                                    digest.update(chunk)
                                    done += len(chunk)
                                # on disk before any page can name it
                                await out.flush()
                                await asyncio.to_thread(os.fsync, out.fileno())
                                break
                            problem = f"HTTP {r.status_code}"
                            if r.status_code not in RETRY:
                                raise FetchError(f"{url}: {problem}")
                            if (
                                wait := retry_after(r.headers.get("retry-after", ""), time.time())
                            ) is not None:
                                self._pause(url, wait)
                    except httpx.TransportError as e:
                        problem = repr(e)
                    failures = 1 if done > before else failures + 1
                    if failures > 5:
                        raise FetchError(f"{url}: {problem}")
                    await asyncio.sleep(self.backoff * 2**failures)
        if sha256 and digest.hexdigest() != sha256:
            part.unlink()
            raise FetchError(f"{url}: the content does not match its advertised hash")
        part.replace(dest)
        self._whole[dest] = digest.hexdigest()
        return dest, digest.hexdigest(), done
