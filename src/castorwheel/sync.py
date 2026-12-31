# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Carry out a walk over the network, then download and publish the result.

Nothing here blocks the event loop on the disk: files are read with aiofiles, and writes that
must reach the disk before the next step run in a worker thread.
"""

import asyncio
import contextlib
import functools
import json
import struct
import threading
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from packaging.version import InvalidVersion, Version

from castorwheel import dists, pages
from castorwheel.config import Config
from castorwheel.doubts import BadRecord, Doubt, dump
from castorwheel.net import FetchError, Net
from castorwheel.output import LOG
from castorwheel.pages import File
from castorwheel.store import (
    RECORD,
    Abandoned,
    Store,
    aread,
    awrite,
    carried,
    generation,
    retired,
    switch,
    unusable,
    writing,
)
from castorwheel.walk import Key, Walk, WantInfo, WantPage, file_version

WORKERS = 32  # files being placed at once; the network limits apply on top of this


@dataclass
class Report:
    new_projects: list[str] = field(default_factory=list)
    downloaded: int = 0
    bytes: int = 0
    pages: int = 0
    written: int = 0
    failed: list[str] = field(default_factory=list)
    withdrawn: list[str] = field(default_factory=list)  # still mirrored, no longer upstream
    moved: list[str] = field(default_factory=list)  # taken off an index that no longer owns them
    switched: bool = False  # whether the index moved to a new generation
    generation: str | None = None  # the generation in use afterwards


def _version(text: str) -> Version | None:
    try:
        return Version(text)
    except (InvalidVersion, TypeError):
        return None


def _moves(project: str, index: str, owners: list[str], ready: bool) -> str:
    """One line on a project that an index serves and no longer owns."""
    now = ", ".join(owners)
    if ready:
        return f"{project}: leaves {index}, which no longer owns it, for {now}"
    return f"{project}: stays on {index} until an index that owns it now serves it ({now})"


class Mirror:
    def __init__(self, config: Config, net: Net, now: datetime | None = None) -> None:
        self.config, self.net = config, net
        self.stores = {u.name: Store(config.mirror, u.name) for u in config.upstreams}
        self._listed: dict[Key, dict[str, str]] = {}  # what a project's page already serves
        self._busy: dict[str, asyncio.Lock] = {}  # one worker per file address
        self._writer = False
        self._fixes: dict[str, dict[str, list[str]]] = {}  # `Store.fixes` of each index, once read
        # Files whose requirements no request could bring back. What they need was not
        # followed, so the walk is not known to be whole, and they cannot be published.
        self._unread: dict[tuple[Key, str], str] = {}
        self.walk = Walk(
            config.targets,
            config.upstreams,
            sdists=config.sdists,
            build_tools=config.build_tools,
            minimums=config.minimums,
            skip_extras=config.skip_extras,
            cooldown=config.cooldown,
            now=now,
        )

    # ---------------------------------------------------------------- finding out what to mirror
    async def explore(self) -> Walk:
        walk, tasks, seen = self.walk, set[asyncio.Task[None]](), 0
        try:
            while True:
                for q in walk.questions():
                    tasks.add(
                        asyncio.create_task(
                            self._page(q) if isinstance(q, WantPage) else self._info(q)
                        )
                    )
                if not tasks:
                    return walk
                done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    t.result()
                    seen += 1
                    if seen % 1000 == 0:
                        LOG.info(
                            "%d projects, %d answers read, %d waiting",
                            len(walk.projects),
                            seen,
                            len(tasks),
                        )
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _page(self, q: WantPage) -> None:
        upstream = self.walk.upstreams[q.key.upstream]
        reply = await self.net.page(f"{upstream.url}{q.key.name}/", pages.ACCEPT)
        if reply.status != 200:
            self.walk.feed_page(q.key, None)
            return
        page = pages.parse(reply.body, reply.content_type, reply.url, q.key.name)
        held: frozenset[str] = frozenset()
        begun: frozenset[Version] = frozenset()
        fixes: dict[Version, str] = {}
        if self.walk.cooldown.wait(q.key):
            # What the mirror serves has been through the cool-down, or was mirrored before
            # there was one, and a sync never takes anything back. That is said of the
            # content and not of the name: where an index puts another file under a name
            # the mirror serves, the new one is a new upload, and waits while the old stays.
            entries = await asyncio.to_thread(self.stores[q.key.upstream].entries, q.key.name)
            served = {e["filename"]: e["hashes"]["sha256"] for e in entries}
            held = frozenset(
                f.filename
                for f in page.files
                if f.filename in served and f.hashes.get("sha256") in (None, served[f.filename])
            )
            # Every version the mirror serves a file of, going by the mirror's own pages:
            # the index may have taken those files down since. And every version it took as
            # a security fix, going by its record: a prune may have removed those files.
            if q.key.upstream not in self._fixes:
                store = self.stores[q.key.upstream]
                self._fixes[q.key.upstream] = await asyncio.to_thread(store.fixes)
            begun = frozenset(
                v
                for v in (
                    *(file_version(File(n, "")) for n in served),
                    *(_version(text) for text in self._fixes[q.key.upstream].get(q.key.name, [])),
                )
                if v is not None
            )
            if self.walk.cooldown.security_fixes and upstream.advisories:
                fixes = await self._security_fixes(q.key, page, held, begun)
        self.walk.feed_page(q.key, page, held, fixes, begun)

    async def _security_fixes(
        self, key: Key, page: pages.Page, held: frozenset[str], begun: frozenset[Version]
    ) -> dict[Version, str]:
        """Ask the index about the versions `Walk.security_fixes` wants to know about.

        An answer that cannot be had lets nothing through: the version waits like any other,
        and the next sync asks again.
        """
        base = self.walk.upstreams[key.upstream].advisories
        asking = self.walk.security_fixes(key, page, held, begun)
        try:
            version = next(asking)
            while True:
                url = f"{base}{key.name}/{version}/json"
                try:
                    reply = await self.net.page(url, "application/json")
                    known = pages.parse_advisories(reply.body) if reply.status == 200 else []
                except FetchError as e:
                    LOG.warning("%s. No version of %s skips its cool-down for now", e, key)
                    known = []
                version = asking.send(known)
        except StopIteration as done:
            fixes: dict[Version, str] = done.value
            return fixes

    def _one(self, f: File) -> asyncio.Lock:
        """Held while a file's download is fetched and used.

        Two indexes can name the same address. They share one download in the cache, and the
        first to place it moves it away, so only one may work with it at a time.
        """
        return self._busy.setdefault(f.url, asyncio.Lock())

    async def _info(self, q: WantInfo) -> None:
        f = self.walk.file(q)
        try:
            if f.is_wheel:
                info = dists.parse_metadata(await self._wheel_metadata(q.key, f))
            else:
                async with self._one(f):
                    info = await asyncio.to_thread(dists.read_sdist, await self._fetch(q.key, f))
        except (FetchError, dists.DistError) as e:
            # A file that is there and says nothing usable is what it is, and is mirrored as
            # such. One that could not be fetched may well say something on the next try.
            if isinstance(e, FetchError):
                self._unread[q.key, f.filename] = str(e)
            self.walk.feed_unreadable(q.key, f.filename, str(e))
        else:
            self.walk.feed_info(q.key, f.filename, info)

    async def _local(self, key: Key, f: File) -> str | None:
        """The hash of the copy already mirrored, if there is one."""
        store, sha = self.stores[key.upstream], f.hashes.get("sha256")
        if sha is None:  # nothing to compare with, so go by name
            if key not in self._listed:
                entries = await asyncio.to_thread(store.entries, key.name)
                self._listed[key] = {e["filename"]: e["hashes"]["sha256"] for e in entries}
            sha = self._listed[key].get(f.filename)
        return sha if store.has(sha, f.filename) else None

    async def _wheel_metadata(self, key: Key, f: File) -> bytes:
        if sha := await self._local(key, f):
            saved = self.stores[key.upstream].path(sha, f.filename + ".metadata")
            if (data := await aread(saved)) is not None:
                return data
        if data := await self._metadata_file(f):
            return data
        # What an earlier run read out of the wheel is kept under the wheel's hash as well as
        # its address: an index can put another wheel there, which requires what it likes.
        slot = self.net._slot("extracted", f.url, f.hashes.get("sha256"))
        if (data := await aread(slot)) is not None:
            return data
        try:
            size = f.size or await self.net.size(f.url, f.hashes.get("sha256"))
            if size is None:
                raise FetchError(f"{f.url}: unknown size")
            reader = dists.remote_wheel_metadata(size)
            span = next(reader)
            while True:
                span = reader.send(await self.net.span(f.url, *span))
        except StopIteration as done:
            data = done.value
        except (FetchError, dists.DistError, struct.error, zlib.error) as e:
            # No byte ranges here, or ranges that do not hold what the end of a wheel holds.
            # A reply that is short or mangled reads just like a broken archive, so this
            # says nothing yet about the wheel. The whole file settles it.
            LOG.debug("%s: %s. Reading the whole file instead", f.url, e)
            async with self._one(f):
                data = await asyncio.to_thread(dists.wheel_metadata, await self._fetch(key, f))
        await awrite(slot, data)
        return data

    async def _metadata_file(self, f: File) -> bytes | None:
        """The metadata upstream serves beside a wheel, if it does and it is as advertised.

        The wheel holds the same thing, so a metadata file that cannot be fetched is no reason
        to give up on the wheel: the caller reads it from there.
        """
        if not f.metadata:
            return None
        sha = f.metadata.get("sha256") if isinstance(f.metadata, dict) else None
        try:
            return await self.net.constant(f.url + ".metadata", sha, f.hashes.get("sha256"))
        except FetchError as e:
            LOG.warning("%s. Reading the wheel itself instead", e)
            return None

    async def _fetch(self, key: Key, f: File) -> Path:
        """A verified local copy: from the mirror, from an earlier download, or from upstream."""
        store = self.stores[key.upstream]
        if sha := await self._local(key, f):
            path = store.path(sha, f.filename)
            f.hashes["sha256"], f.size = sha, path.stat().st_size
            return path
        waiting, f.hashes["sha256"], f.size = await self.net.file(f.url, f.hashes.get("sha256"))
        return waiting

    # ---------------------------------------------------------------- what a sync would do
    async def pending(self) -> dict[Key, list[File]]:
        """Files to download, by project, with sizes filled in where upstream leaves them out."""
        out: dict[Key, list[File]] = {}
        for p in self.walk.projects.values():
            for f in (f for files in p.kept.values() for f in files):
                if await self._local(p.key, f) is None:
                    out.setdefault(p.key, []).append(f)
        unsized = [f for files in out.values() for f in files if f.size is None]

        async def measure(f: File) -> None:
            f.size = await self.net.size(f.url, f.hashes.get("sha256"))

        await asyncio.gather(*(measure(f) for f in unsized))
        return out

    def moved(self) -> list[str]:
        """Projects an index still serves though the configuration now gives them to another,
        and what the next generation does with each. A forecast, for `plan`.

        A name is served by the indexes that own it and by no other, or a client with both
        indexes would be offered two different builds. So when ownership changes, the next
        generation leaves the project's pages out of the index that lost it. The files stay
        at their addresses, which lock files hold, and are no longer listed.

        That waits until an owner has the project to serve. Something still mirrored may
        need it, and an owner nobody asked anything of has nothing: taking the old pages
        away then would leave the name on no index at all.
        """
        out = []
        for name, store in self.stores.items():
            for project in store.projects():
                if not self.walk.serves(name, project):
                    owners = self.walk.route(project, name)
                    ready = any(
                        project in self.stores[o].projects()
                        or ((p := self.walk.projects.get(Key(o, project))) and p.kept)
                        for o in owners
                    )
                    out.append(_moves(project, name, owners, bool(ready)))
        return sorted(out)

    def new_projects(self) -> list[Key]:
        have = {name: set(store.projects()) for name, store in self.stores.items()}
        return sorted(
            (
                p.key
                for p in self.walk.projects.values()
                if p.kept and p.key.name not in have[p.key.upstream]
            ),
            key=str,
        )

    # ---------------------------------------------------------------- downloading and publishing
    @contextlib.contextmanager
    def writer(self) -> Iterator[None]:
        """Claim the mirror directory for writing, or raise `Busy` if another sync has it.

        `publish` claims it for itself. Claiming it earlier, around `explore` too, lets a
        second sync end before it has asked the network for anything.
        """
        if self._writer:
            yield
            return
        with writing(self.config.mirror):
            self._writer = True
            try:
                yield
            finally:
                self._writer = False

    async def publish(self, *, partial: bool = False) -> Report:
        """Fetch what is missing, then switch the whole index to the new state in one step.

        When a file cannot be fetched nothing is switched, and the mirror keeps showing its
        previous state, unless `partial` allows publishing without the missing files.

        The mirror directory is held from the first file written until the old generations
        are removed, so that no other sync writes to it in between.
        """
        with self.writer():
            return await self._publish(partial)

    async def _publish(self, partial: bool) -> Report:
        # What the mirror serves is carried into the next generation from the one in use.
        # If that cannot be read, a sync would quietly publish a mirror that forgot it.
        if fault := unusable(self.config.mirror):
            raise RuntimeError(f"{fault}. Nothing was changed: restore the mirror first")
        report = Report([str(k) for k in self.new_projects()])
        todo = [
            (p.key, f)
            for p in self.walk.projects.values()
            for files in p.kept.values()
            for f in files
        ]
        lost: set[tuple[Key, str]] = set()
        finished = 0

        async def one(key: Key, f: File) -> None:
            nonlocal finished
            try:
                await self._place(key, f, report)
            except (FetchError, dists.DistError) as e:
                lost.add((key, f.filename))
                report.failed.append(f"{key}: {f.filename}: {e}")
            finished += 1
            if finished % 500 == 0:
                LOG.info(
                    "%d of %d files in place, %.1f GB downloaded",
                    finished,
                    len(todo),
                    report.bytes / 1e9,
                )

        queue = iter(todo)

        async def worker() -> None:
            for key, f in queue:  # one shared queue, so only WORKERS files are in hand at once
                await one(key, f)

        jobs = [asyncio.create_task(worker()) for _ in range(min(WORKERS, len(todo)))]
        try:
            await asyncio.gather(*jobs)
        except BaseException:
            for j in jobs:
                j.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            raise

        # A file is published only once what it requires has been read and followed. One
        # whose requirements could not be fetched is in place by now all the same, where the
        # next run reads them from, but it counts as failed here.
        for (key, filename), why in self._unread.items():
            if (key, filename) not in lost:
                lost.add((key, filename))
                report.failed.append(
                    f"{key}: {filename}: what it requires could not be read, so its "
                    f"dependencies were not followed: {why}"
                )

        # Every file is in place. Until the switch below, readers and snapshots see the
        # previous generation, whole. A generation with files missing is never switched to.
        if lost and not partial:
            report.generation = generation(self.config.mirror)
            report.written = sum(s.written for s in self.stores.values())
            return report
        withdrawn: set[str] = set()
        moved: set[str] = set()
        before = [s.live for s in self.stores.values() if s.live.parent == self.config.mirror]
        gone = retired(self.config.mirror, self.stores)
        for name in gone:
            LOG.info("%s is no longer configured. What it serves stays as it is", name)
        stop = threading.Event()
        job = asyncio.ensure_future(
            asyncio.to_thread(
                switch,
                self.config.mirror,
                [*self.stores, *gone],
                lambda: self._generation(lost, withdrawn, gone, moved),
                self.config.keep_generations,
                stop.is_set,
            )
        )
        try:
            changed = await asyncio.shield(job)
        except asyncio.CancelledError:
            # Cancelling does not reach the worker thread, which would go on and switch. It is
            # told to stop, and waited for, so that "stopped" means nothing was switched.
            stop.set()
            try:
                changed = await job
            except Abandoned:
                raise asyncio.CancelledError from None
            # The stop came after `current` had moved: the sync is complete, and says so.
            if task := asyncio.current_task():
                task.uncancel()
        report.switched = changed is not None
        for old in before if report.switched else []:
            LOG.warning(
                "%s/simple is from an older layout and is no longer read or updated. Serve "
                "%s instead, then delete it",
                old,
                self.config.mirror / "current",
            )
        report.generation = generation(self.config.mirror)
        report.withdrawn = sorted(withdrawn)
        report.moved = sorted(moved)
        report.pages = sum(  # <upstream>/simple/<project>/index.json
            rel.endswith("/index.json") and rel.count("/") == 3 for rel in changed or []
        )
        report.written = sum(s.written for s in self.stores.values()) + len(changed or [])
        return report

    def _generation(
        self,
        lost: set[tuple[Key, str]],
        withdrawn: set[str],
        gone: Iterable[str] = (),
        moved: set[str] | None = None,
    ) -> Iterator[tuple[str, bytes]]:
        """Every file of the next generation, as (path within it, content). Blocking.

        `withdrawn` and `moved` are filled in with what was found on the way, for the report.
        """
        moved = set() if moved is None else moved
        listed: dict[str, list[str]] = {name: [] for name in self.stores}
        served: dict[Key, bytes] = {}  # each project's JSON page
        fixes = {name: store.fixes() for name, store in self.stores.items()}
        for p in self.walk.projects.values():
            kept = [
                f for files in p.kept.values() for f in files if (p.key, f.filename) not in lost
            ]
            made = self._page_for(p.key, kept, withdrawn)
            if taken := {str(v) for v in map(file_version, kept) if v in p.fixes}:
                known = fixes[p.key.upstream].get(p.key.name, [])
                fixes[p.key.upstream][p.key.name] = sorted(taken.union(known))
            if made is None:  # nothing new to say: what is served now, if anything, stays
                made = self.stores[p.key.upstream].page(p.key.name)
            if made is not None:
                listed[p.key.upstream].append(p.key.name)
                where = f"{p.key.upstream}/simple/{p.key.name}"
                served[p.key] = made[0]
                yield f"{where}/index.json", made[0]
                yield f"{where}/index.html", made[1]
        unavailable = self.walk.unavailable()
        # The mirror only grows: what an index served, and may still serve, stays.
        misplaced = []
        for name, store in self.stores.items():
            for project in store.projects():
                if project in listed[name]:
                    continue
                if not self.walk.serves(name, project):
                    misplaced.append((name, project))
                elif (old := store.page(project)) is not None:
                    listed[name].append(project)
                    served[Key(name, project)] = old[0]
                    yield f"{name}/simple/{project}/index.json", old[0]
                    yield f"{name}/simple/{project}/index.html", old[1]
        # What an index no longer owns leaves it, once an owner serves it. See `moved`.
        for name, project in misplaced:
            owners = self.walk.route(project, name)
            ready = any(project in listed[o] for o in owners)
            moved.add(_moves(project, name, owners, ready))
            if not ready and (old := self.stores[name].page(project)) is not None:
                listed[name].append(project)
                served[Key(name, project)] = old[0]
                yield f"{name}/simple/{project}/index.json", old[0]
                yield f"{name}/simple/{project}/index.html", old[1]
        uncertain = self._uncertain(served, lost)
        for name in self.stores:
            # Every index gets its list of projects, an empty one too. An index with no
            # list is then one whose pages were lost, or that no sync has published, and
            # never one that is meant to hold nothing: `prune` goes by that.
            root = pages.render_root(sorted(listed[name]))
            yield f"{name}/simple/index.json", root[0]
            yield f"{name}/simple/index.html", root[1]
            found = json.dumps(unavailable[name], indent=1, sort_keys=True).encode() + b"\n"
            yield f"{name}/unavailable.json", found
            yield f"{name}/{RECORD}", dump(uncertain[name])
            if fixes[name]:  # only ever added to: a version passes its cool-down once
                record = json.dumps(fixes[name], indent=1, sort_keys=True).encode() + b"\n"
                yield f"{name}/fixes.json", record
        for name in gone:  # an index taken out of the configuration: lock files still name it
            yield from carried(self.config.mirror, name)

    def _uncertain(
        self, served: dict[Key, bytes], lost: set[tuple[Key, str]]
    ) -> dict[str, list[Doubt]]:
        """What to write down as uncertain, by index: what this walk was unsure of, and what
        an earlier sync was, for files the walk did not read and the pages still list.

        `served` has the new pages, which are what all of it goes by.
        """

        @functools.cache
        def listed(key: Key) -> dict[Version, list[File]]:
            out: dict[Version, list[File]] = {}
            for e in json.loads(served[key])["files"] if key in served else ():
                f = File(e["filename"], e["url"], e["hashes"], e["size"])
                f.requires_python, f.yanked = e.get("requires-python"), e["yanked"]
                if (version := file_version(f)) is not None:
                    out.setdefault(version, []).append(f)
            return out

        walk = self.walk
        walk.published(listed, lost)
        for p in map(walk.projects.__getitem__, walk.unknown_extras()):
            # A file that only an earlier sync read can have the extra all the same.
            for f in (f for files in listed(p.key).values() for f in files):
                if not walk.read(p.key, f):
                    where = self.stores[p.key.upstream].path(f.hashes["sha256"], f.filename)
                    with contextlib.suppress(OSError, dists.DistError):
                        if f.is_wheel:
                            data = where.with_name(f"{f.filename}.metadata").read_bytes()
                            info = dists.parse_metadata(data)
                        else:
                            info = dists.read_sdist(where)
                        walk.offer(p, f.filename, info)
        for name, store in self.stores.items():
            try:
                before = store.uncertain()
            except BadRecord as e:
                LOG.warning("%s. What it said of files no longer upstream is lost", e)
                continue
            for project in sorted({d.project for d in before}):
                walk.recall(Key(name, project), [d for d in before if d.project == project])
        out: dict[str, list[Doubt]] = {name: [] for name in self.stores}
        for doubt in walk.doubts():
            upstream, _, project = doubt.project.partition("/")
            out[upstream].append(replace(doubt, project=project))
        return out

    async def _place(self, key: Key, f: File, report: Report) -> None:
        store = self.stores[key.upstream]
        async with self._one(f):
            path = await self._fetch(key, f)
            sha = f.hashes["sha256"]
            if not store.has(sha, f.filename):
                size = f.size or 0
                path = await asyncio.to_thread(store.adopt, path, sha, f.filename)
                report.downloaded += 1
                report.bytes += size
        if not f.is_wheel:
            f.metadata = False
            return
        data = await aread(store.path(sha, f.filename + ".metadata")) or (
            await self._metadata_file(f)
        )
        if data is None:  # upstream has none, or it is wrong: the wheel itself is the authority
            data = await asyncio.to_thread(dists.wheel_metadata, path)
        f.metadata = await asyncio.to_thread(store.put_metadata, sha, f.filename, data)

    def _page_for(
        self, key: Key, files: list[File], withdrawn: set[str]
    ) -> tuple[bytes, bytes] | None:
        """A project's next pages: what this run holds, plus everything already served."""
        store, page = self.stores[key.upstream], self.walk.projects[key].page
        if page is None:
            return None
        upstream = {f.filename: f for f in page.files}
        entries = {}
        for f in files:
            sha = f.hashes["sha256"]
            entries[f.filename] = pages.to_entry(
                replace(f, hashes={"sha256": sha}), store.url(sha, f.filename)
            )
        for old in store.entries(key.name):  # the mirror only grows
            name = old["filename"]
            if name not in entries:
                if name in upstream:
                    old["yanked"] = upstream[name].yanked
                else:
                    withdrawn.add(f"{key}: {name}")
                entries[name] = old
        if not entries:
            return None
        versions = sorted({v for n in entries if (v := file_version(File(n, "")))})
        return pages.render(
            key.name, list(entries.values()), [str(v) for v in versions], page.status
        )
