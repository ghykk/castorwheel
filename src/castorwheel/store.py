# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The mirror directory, and the file helpers the rest of the tool uses.

    <upstream>/files/<ab>/<sha256>/<filename>[.metadata]    written once, never changed
    generations/<n>/<upstream>/simple/<project>/index.json, index.html
    generations/<n>/<upstream>/simple/index.json, index.html
    generations/<n>/<upstream>/unavailable.json             what upstream could not serve
    generations/<n>/<upstream>/uncertain.json               see `Store.uncertain`
    generations/<n>/<upstream>/fixes.json                   see `Store.fixes`, if there are any
    generations/<n>/<upstream>/files -> the files above     a symbolic link
    current -> generations/<n>                              a symbolic link, and what is served

The index switches over atomically. A sync builds the pages of every upstream as one complete
new generation next to the one in use, and only then moves `current` to it, in a single rename.
A reader or a snapshot therefore sees the whole previous index or the whole new one, never a
mixture, and never a page whose files are missing. Pages that did not change are hard links to
the previous generation, so a new generation costs little, and a sync that changes nothing makes
no generation at all.

Everything on `Store` blocks, as does `switch`, so coroutines call them through
`asyncio.to_thread`, or use `awrite` and `aread`.
"""

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import quote, unquote

import aiofiles

from castorwheel import doubts, pages
from castorwheel.doubts import BadRecord, Doubt


def write(path: Path, data: bytes) -> bool:
    """Replace a file in one step, and only when its content differs."""
    try:
        if path.read_bytes() == data:
            return False
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


async def awrite(path: Path, data: bytes) -> bool:
    """`write` for a coroutine: the whole step, with its sync to disk, runs off the event loop."""
    return await asyncio.to_thread(write, path, data)


async def aread(path: Path) -> bytes | None:
    """A file's content without holding up the event loop, or None when there is no such file."""
    try:
        async with aiofiles.open(path, "rb") as f:
            return await f.read()
    except FileNotFoundError:
        return None


T = TypeVar("T")
CURRENT, GENERATIONS = "current", "generations"
PAGES = ("index.json", "index.html")
RECORD = "uncertain.json"  # see `Store.uncertain`
NEXT = f".{CURRENT}-next"  # the link that becomes `current`, from just before a switch
LOCK = ".lock"  # in the mirror directory, beside `current`, where no web server looks


class Unread(str):
    """A problem that is a page which cannot be read, said like any other problem.

    Whatever goes on to read the pages one by one, as the check of what a client can
    install does, would stop at that page with an error that names no page. This is how
    whoever shows the problems can tell that there is one of this kind among them.
    """

    __slots__ = ()


class Store:
    """One upstream's part of the mirror: its files, and its pages in the generation in use."""

    def __init__(self, mirror: Path, upstream: str, at: Path | None = None) -> None:
        self.mirror, self.upstream = mirror, upstream
        self._at = at  # read pages from here, whatever `current` points to: see `pinned`
        self.files = mirror / upstream / "files"
        self.written = 0
        self._counting = threading.Lock()  # files are placed from several threads at once

    def _count(self, files: int) -> None:
        with self._counting:
            self.written += files

    @property
    def live(self) -> Path:
        """Where this upstream's pages are read from: the generation `current` points to.

        A mirror made before generations existed has its pages beside its files. They are read
        from there until the first switch, so nothing that mirror served is forgotten.
        """
        if self._at is not None:
            return self._at
        before = self.mirror / self.upstream
        if generation(self.mirror) is None and (before / "simple").is_dir():
            return before
        return self.mirror / CURRENT / self.upstream

    def pinned(self) -> "Store":
        """This store reading the generation in use now, wherever `current` goes afterwards.

        Each look at `live` follows `current` afresh. Something that reads several pages and
        compares them would, across a switch, set a page of one generation against a page of
        the next and find a fault in a mirror that has none.
        """
        return (
            self if self._at is not None else Store(self.mirror, self.upstream, self.live.resolve())
        )

    def _settled(self, read: Callable[["Store"], tuple[T, list[str]]]) -> tuple[T, list[str]]:
        """What `read` finds, with its problems, in a generation that stayed whole meanwhile.

        A pinned generation is only a directory, and syncs that switch while it is read can
        clear it away, at once with `keep-generations = 1`. A read that found faults while
        `current` moved, or whose generation is gone, says nothing about the mirror, so it
        is made again on the generation then in use.
        """
        for _ in range(3):
            before = generation(self.mirror)
            view = self.pinned()
            result = read(view)
            if generation(self.mirror) == before or (view.live.is_dir() and not result[1]):
                break
        return result

    def path(self, sha256: str, filename: str) -> Path:
        return self.files / sha256[:2] / sha256 / filename

    def url(self, sha256: str, filename: str) -> str:
        return f"../../files/{sha256[:2]}/{sha256}/{quote(filename)}"

    def has(self, sha256: str | None, filename: str) -> bool:
        return bool(sha256) and self.path(sha256 or "", filename).is_file()

    def adopt(self, source: Path, sha256: str, filename: str) -> Path:
        """Move a finished, verified download into place, even from another file system."""
        dest = self.path(sha256, filename)
        if dest.is_file():
            source.unlink(missing_ok=True)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(source, 0o644)
        try:
            os.replace(source, dest)
        except OSError:
            tmp = dest.with_name(f".tmp-{filename}")
            with source.open("rb") as a, tmp.open("wb") as b:
                shutil.copyfileobj(a, b, 1 << 20)
                b.flush()
                os.fsync(b.fileno())
            os.replace(tmp, dest)
            source.unlink()
        self._count(1)
        return dest

    def put_metadata(self, sha256: str, filename: str, data: bytes) -> dict[str, str]:
        self._count(write(self.path(sha256, filename + ".metadata"), data))
        return {"sha256": hashlib.sha256(data).hexdigest()}

    def entries(self, project: str) -> list[dict[str, Any]]:
        try:
            return list(
                json.loads((self.live / "simple" / project / "index.json").read_bytes())["files"]
            )
        except FileNotFoundError:
            return []

    def page(self, project: str) -> tuple[bytes, bytes] | None:
        """A project's pages as they are served now, JSON then HTML."""
        where = self.live / "simple" / project
        try:
            return (where / "index.json").read_bytes(), (where / "index.html").read_bytes()
        except FileNotFoundError:
            return None

    def unavailable(self) -> dict[str, list[str]]:
        """What the last sync found upstream unable to serve: {requirement: [target, ...]}."""
        try:
            return dict(json.loads((self.live / "unavailable.json").read_bytes()))
        except FileNotFoundError:
            return {}

    def uncertain(self) -> list[Doubt]:
        """What is not certain about what the packages here need, as the last sync left it.

        Raises `BadRecord` when the file is there and cannot be read. It is only a report,
        so whoever asks says so and goes on.
        """
        here = f"{self.upstream}/{RECORD}"
        try:
            return doubts.load((self.live / RECORD).read_bytes())
        except FileNotFoundError:  # a mirror last synced before this was written down
            return []
        except OSError as e:
            raise BadRecord(f"{here}: {e.strerror}") from e
        except (ValueError, KeyError, TypeError) as e:
            raise BadRecord(f"{here} does not hold a list of uncertain dependencies") from e

    def fixes(self) -> dict[str, list[str]]:
        """The versions taken inside a cool-down as security fixes: {project: [version, ...]}.

        A version passes its cool-down once. The pages cannot say that it did for good, since
        a prune can take every file of a version off them, so it is written down here.
        """
        try:
            return dict(json.loads((self.live / "fixes.json").read_bytes()))
        except FileNotFoundError:
            return {}

    def projects(self) -> list[str]:
        return sorted(p.parent.name for p in self.live.glob("simple/*/index.json"))

    def beside(self) -> list[str]:
        """What the index keeps in its generation beside its pages, as paths within it."""
        return sorted(rel for rel in _held(self.live) if not rel.startswith("simple/"))

    def catalog(self) -> tuple[list[str], list[str]]:
        """The projects the index says it has, and what is wrong with its pages.

        The root page is the promise made to clients, so it is read first and every project
        on it must have both of its pages. Going by the pages that happen to be there would
        pass a copy that lost some on the way. A project that has a page and is not on the
        root page is held to the same, whichever of its pages it is that is there. An index
        nothing was published to has no pages at all, and that is not a fault, unless it
        holds files: see `unpublished`.

        A project's two pages must also send a client to the same files, and to the files
        that `prune` keeps for them: see `_apart`. Each page can be sound by itself and
        still be of another generation than the other, in a copy that brought only one of
        them up to date. A project whose JSON page cannot be read is named, as `Unread`,
        and left out, since nothing can be checked by that page.
        """
        if self._at is None:
            return self._settled(Store.catalog)
        if fault := unusable(self.mirror):
            return [], [fault]
        simple = self.live / "simple"
        if not simple.is_dir():
            fault = self.unpublished()
            return [], [fault] if fault else []
        here = f"{self.upstream}/simple"
        bad: list[str] = [f"{here}/{n} is missing" for n in PAGES if not (simple / n).is_file()]
        listed = None
        try:
            root = json.loads((simple / "index.json").read_bytes())
            listed = sorted(str(p["name"]) for p in root["projects"])
        except FileNotFoundError:  # said above. What is left of the pages is still checked
            pass
        except (ValueError, KeyError, TypeError):
            bad.append(f"{here}/index.json does not hold a list of projects")
        complete = self.projects() if listed is None else self._promised(listed, bad)
        readable = []
        for name in sorted(complete):
            try:
                bad += self._apart(name)
            except FileNotFoundError:
                # It was there a moment ago, so the generation is being cleared away. Said
                # as a fault and not raised, which is what has `_settled` read again.
                bad.append(f"{here}/{name}/index.json is missing")
            except (ValueError, KeyError, TypeError):
                bad.append(Unread(f"{here}/{name}/index.json does not hold a list of files"))
            else:
                readable.append(name)
        return readable, bad

    def _promised(self, listed: list[str], bad: list[str]) -> list[str]:
        """The projects that have a JSON page, of those the list of projects names and of
        those that have a page without being named. What is wrong on the way goes to `bad`.
        """
        simple, here = self.live / "simple", f"{self.upstream}/simple"
        with contextlib.suppress(OSError):
            text = (simple / "index.html").read_bytes().decode("utf-8", "replace")
            links = set(re.findall(r'<a href="([^"/]+)/"', text))
            for name in sorted(links.symmetric_difference(listed)):
                bad.append(f"{here}/index.html and index.json disagree about {name}")
        complete = []
        for name in listed:
            lost = [n for n in PAGES if not (simple / name / n).is_file()]
            bad += [f"{here}/{name}/{n} is missing, and the index lists {name}" for n in lost]
            if PAGES[0] not in lost:
                complete.append(name)
        # Either page makes a project one that a client who asks for it by name is given,
        # so a directory with only its HTML page is no less the index's to answer for.
        held = {page.parent.name for n in PAGES for page in simple.glob(f"*/{n}")}
        for name in sorted(held - set(listed)):
            bad.append(f"{here}/{name} has pages, but the index does not list {name}")
            lost = [n for n in PAGES if not (simple / name / n).is_file()]
            bad += [f"{here}/{name}/{n} is missing" for n in lost]
            if PAGES[0] not in lost:
                complete.append(name)
        return complete

    def _apart(self, project: str) -> list[str]:
        """Where a project's pages do not come to one and the same file, one line a file.

        Three things say which file an entry is: its address, which a client and `check`
        follow, and its name and hash, from which `unlisted` works out the file to keep.
        The address must be the one this store gives that name and hash, or the file a
        client is sent to is not the file that is kept.

        The two pages must then send a client to the same files. The address counts and
        the hash, not the name alone: a file put in the place of another has the other's
        name. And they must say the same of each file. `prune` reads the Python a file
        requires from the JSON page, and would remove a file as one that no target can
        install while the HTML page gives it to the very clients that can. A page that is
        not there is `catalog`'s to say.
        """
        where = self.live / "simple" / project
        here = f"{self.upstream}/simple/{project}"
        entries = pages.files((where / PAGES[0]).read_bytes())
        bad = [
            f"{here}/index.json gives {e['filename']} an address that is not where that "
            "file is kept"
            for e in entries
            if e["url"] != self.url(e["hashes"]["sha256"], e["filename"])
        ]
        try:
            linked = pages.linked((where / PAGES[1]).read_bytes())
        except FileNotFoundError:
            return bad
        named = {pages.address(e): pages.said(e) for e in entries}
        apart = {pages.filename(address) for address in named.keys() ^ linked.keys()}
        for address in named.keys() & linked.keys():
            apart |= {
                about.format(pages.filename(address))
                for key, about in pages.SAID.items()
                if (key in named[address], named[address].get(key))
                != (key in linked[address], linked[address].get(key))
            }
        return bad + [f"{here}/index.html and index.json disagree about {x}" for x in sorted(apart)]

    def unpublished(self) -> str | None:
        """What is wrong when the index holds files and its generation has no pages for it.

        With no pages there is nothing to check, which is how an index looks that nothing
        was published to, and that is sound. It is not all there is to say once the index
        holds files. This is then a copy that lost the index's pages on the way, or an
        index that no sync has published yet, and the pages cannot say which. A sync
        writes a list of projects for every index it publishes, an empty one too, so an
        index that is meant to serve nothing is never taken for either.

        Nothing is said where no generation is in use. Nothing at all is published then,
        which is one thing to say about the mirror and not one about each index.
        """
        now = generation(self.mirror)
        if now is None or (self.live / "simple").is_dir():
            return None
        held = sum(1 for path in self.files.rglob("*") if path.is_file())
        if not held:
            return None
        return (
            f"{self.upstream} holds {held} files, and generation {now} has no list of projects "
            f"for it at {self.upstream}/simple/{PAGES[0]}. Which files it lists is not known"
        )

    def check(self, *, hashes: bool = False) -> tuple[int, list[str]]:
        """Every listed project must have its pages, and every file a page names must exist,
        with the right size and metadata.

        Returns (files, problems).
        """
        if self._at is None:
            return self._settled(lambda view: view.check(hashes=hashes))
        count = 0
        projects, bad = self.catalog()
        for project in projects:
            for e in self.entries(project):
                count += 1
                path = (self.live / "simple" / project / unquote(e["url"])).resolve()
                if not path.is_file():
                    bad.append(f"{project}: {e['filename']} is missing")
                elif path.stat().st_size != e["size"]:
                    bad.append(f"{project}: {e['filename']} has the wrong size")
                elif hashes and digest(path) != e["hashes"]["sha256"]:
                    bad.append(f"{project}: {e['filename']} has the wrong hash")
                if e["core-metadata"]:
                    meta = path.with_name(path.name + ".metadata")
                    if not meta.is_file() or digest(meta) != e["core-metadata"]["sha256"]:
                        bad.append(f"{project}: {meta.name} is missing or wrong")
        return count, bad


def snapshot(mirror: Path, upstreams: Iterable[str]) -> dict[str, Store]:
    """Every index, reading the one generation in use now, wherever `current` goes afterwards.

    `Store.pinned` looks at `current` once for each index. A switch between two of those
    looks would set an index of one generation beside an index of the next, which is a
    mirror that was never published. Here `current` is read once, and every index is read
    from where that one look led.

    Without the link there is one place as well: the mirror directory itself, where a
    mirror made before generations existed has its pages beside its files. An index with no
    pages there reads as one that nothing was published to. A first switch that comes just
    afterwards therefore cannot put some indexes in the new generation and leave the rest
    beside their files.
    """
    link = mirror / CURRENT
    try:
        root = (mirror / os.readlink(link)).resolve()
    except OSError:  # no link: a directory put there by hand, or nothing at all
        root = link.resolve() if link.is_dir() else mirror.resolve()
    return {name: Store(mirror, name, root / name) for name in upstreams}


def generation(mirror: Path) -> str | None:
    """The name of the generation in use, or None before the first sync."""
    try:
        return Path(os.readlink(mirror / CURRENT)).name
    except OSError:
        return None


def unusable(mirror: Path) -> str | None:
    """What is wrong with `current` itself, if anything.

    Pages are found through `current`. When it leads nowhere, every index looks as if
    nothing had been published to it, which is a state a sound mirror can be in. So the
    link is judged first, and by itself: if there is a `current`, it must be a link to a
    generation that is there.

    No `current` at all is how a mirror starts, and how a first sync that was stopped
    leaves it. It is a fault once a generation has been switched to, since a sync would
    take the mirror for a new one and clear those generations away as leftovers. The one
    generation that says nothing is the one a stopped switch built and never switched to,
    which `.current-next` names.
    """
    link = mirror / CURRENT
    if generation(mirror) is not None:
        if link.is_dir():
            return None
        return f"{link} points to {os.readlink(link)}, which is not there"
    if link.exists():
        return f"{link} is not a symbolic link, so this copy of the mirror did not keep its links"
    if held := published(mirror):
        return (
            f"{link} is missing, though {_listing(held)} there, so this mirror has been "
            f"published before. If {held[-1]} is the one that was in use, put the link back "
            f"with `ln -s {GENERATIONS}/{held[-1]} {link}`"
        )
    return None


def published(mirror: Path) -> list[str]:
    """The generations that have been switched to, oldest first.

    A generation gets its number only when it is complete, and `current` moves to it right
    after. A stop between the two leaves one that never was in use: `.current-next` is
    made before the generation gets its number, and names it until the switch.
    """
    try:
        pending = Path(os.readlink(mirror / NEXT)).name
    except OSError:
        pending = None
    root = mirror / GENERATIONS
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.name.isdigit() and p.name != pending)


def _listing(names: list[str]) -> str:
    if len(names) == 1:
        return f"generation {names[0]} is"
    return f"generations {', '.join(names[:-1])} and {names[-1]} are"


def _put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())


def _link(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError:  # a file system without hard links: an ordinary copy does
        _put(dest, source.read_bytes())


def _move(source: Path, dest: Path) -> None:
    os.replace(source, dest)


def _settle(directory: Path) -> None:
    """Have a directory's own entries reach the disk, where the system allows asking for that."""
    with contextlib.suppress(OSError):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _same(path: Path, data: bytes) -> bool:
    try:
        return path.stat().st_size == len(data) and path.read_bytes() == data
    except FileNotFoundError:
        return False


def _held(root: Path) -> set[str]:
    """The pages of a generation, as paths relative to it. Its links to files are left out."""
    return {
        (Path(where) / name).relative_to(root).as_posix()
        for where, _, names in os.walk(root)
        for name in names
        if not (Path(where) / name).is_symlink()
    }


class Abandoned(Exception):
    """A switch was told to stop before it moved `current`. Nothing that is served changed."""


class Busy(RuntimeError):
    """Another process is using what this one needs. Nothing was changed."""


class NoList(RuntimeError):
    """An index holds files and the generation in use has no list of projects for it.

    The message says what was found. What to do about it depends on whether the index is
    still configured, which whoever asked knows: see `cli.pruning`.
    """

    def __init__(self, upstream: str, message: str) -> None:
        super().__init__(message)
        self.upstream = upstream


@contextlib.contextmanager
def locked(path: Path, busy: str) -> Iterator[bool]:
    """Hold a lock file for as long as the block runs, or raise `Busy` at once if it is held.

    The lock belongs to the open file, so it goes when the process does, however it ends.

    The block is told whether the lock is held. On a system without `fcntl`, which is
    Windows, there is none to take: the block runs all the same and is told no. What only
    adds to the mirror can go on then, relying on the person and on the check in `switch`.
    What removes from it must not.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            import fcntl
        except ImportError:
            yield False
            return
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy(busy) from None
        yield True


def writing(mirror: Path) -> contextlib.AbstractContextManager[bool]:
    """One writer for each mirror directory, whichever state directory it works from.

    A writer decides what the next generation holds from the one in use, and afterwards
    removes what it takes for leftovers. Two at once would each leave out what the other
    published, and delete it. Reading needs no lock: `plan` and `verify` take none.

    The block is told whether it is in fact the only writer: see `locked`.
    """
    return locked(
        mirror / LOCK,
        f"another sync is writing to {mirror}. Nothing was changed: run this again once it ends",
    )


def retired(mirror: Path, upstreams: Iterable[str]) -> list[str]:
    """Indexes the generation in use serves that are not among `upstreams` any more."""
    now = generation(mirror)
    if now is None:
        return []
    known = set(upstreams)
    return sorted(
        p.name for p in (mirror / GENERATIONS / now).iterdir() if p.is_dir() and p.name not in known
    )


def carried(mirror: Path, upstream: str) -> Iterator[tuple[str, bytes]]:
    """An index's pages in the generation in use, as `switch` takes them, to keep them as is."""
    root = mirror / CURRENT
    for rel in sorted(_held(root / upstream)):
        yield f"{upstream}/{rel}", (root / upstream / rel).read_bytes()


def switch(
    mirror: Path,
    upstreams: list[str],
    render: Callable[[], Iterator[tuple[str, bytes]]],
    keep: int = 2,
    abandon: Callable[[], bool] = lambda: False,
) -> list[str] | None:
    """Publish a complete set of pages as a new generation, and move `current` to it.

    `render` yields every file of the new generation as (path within it, content), and is run
    twice: once to see whether anything differs from the generation in use, once to write.
    Returns the paths that changed, or None when nothing differs and no generation was made.

    This runs in a worker thread, which cannot be cancelled from outside. `abandon` is asked
    as the work goes, and last of all just before `current` moves: once it says yes, what was
    built is removed and `Abandoned` is raised.
    """
    root = mirror / GENERATIONS
    now = generation(mirror)
    old = root / now if now else None
    with contextlib.suppress(OSError):
        # A pointer to the generation in use is from a switch that gave way to another
        # writer, which then made a generation of the same number. It says nothing now.
        if Path(os.readlink(mirror / NEXT)).name == now:
            (mirror / NEXT).unlink()

    def proceed(*made: Path) -> None:
        if abandon():
            for path in made:
                shutil.rmtree(path, ignore_errors=True)
            raise Abandoned

    def unmoved() -> None:
        """Everything here was worked out from generation `now`, and anything newer is taken
        for a leftover and removed. Neither holds once another writer has switched.

        Nothing is cleared away on giving way. By then the other writer may have removed
        what this one built and made a generation of the same number, the one now in use.
        Whatever is left is for the next run to judge, from the generation it finds.
        """
        if (live := generation(mirror)) != now:
            raise Busy(
                f"{mirror} went from {_called(now)} to {_called(live)} while this sync worked "
                "on it, so another sync is writing to it. Nothing was switched here: run "
                "this again once the other ends"
            )

    if old is not None:
        seen: set[str] = set()
        differs = False
        for rel, data in render():
            proceed()
            seen.add(rel)
            differs = differs or not _same(old / rel, data)
        if not differs and seen == _held(old):
            return None
    root.mkdir(parents=True, exist_ok=True)
    unmoved()
    if now is None and (fault := unusable(mirror)):
        # With no generation in use, every one that is there counts below as a leftover.
        raise RuntimeError(f"{fault}. Nothing was changed")
    for leftover in root.iterdir():  # from a run that was stopped before its switch
        unused = leftover.name.isdigit() and int(leftover.name) > int(now or 0)
        if unused or leftover.name.startswith(".tmp-"):
            shutil.rmtree(leftover)
    numbers = [int(p.name) for p in root.iterdir() if p.name.isdigit()]
    name = f"{max(numbers, default=0) + 1:06d}"
    build = root / f".tmp-{name}"
    changed = []
    for rel, data in render():
        proceed(build)
        if old is not None and _same(old / rel, data):
            _link(old / rel, build / rel)
        else:
            _put(build / rel, data)
            changed.append(rel)
    for upstream in upstreams:
        (build / upstream).mkdir(parents=True, exist_ok=True)
        (mirror / upstream / "files").mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.join("..", "..", "..", upstream, "files"), build / upstream / "files")
    for where, _, _ in os.walk(build):
        _settle(Path(where))
    # The pointer comes first, and names the generation from before it has its number
    # until `current` takes the pointer's place. A generation with a number and no such
    # pointer has therefore been switched to, which `published` goes by.
    pointer = mirror / NEXT
    pointer.unlink(missing_ok=True)
    os.symlink(os.path.join(GENERATIONS, name), pointer)
    _settle(mirror)
    _move(build, root / name)
    _settle(root)
    try:
        proceed(root / name)
    except Abandoned:
        pointer.unlink(missing_ok=True)
        raise
    unmoved()
    _move(pointer, mirror / CURRENT)  # the switch: everything before this is invisible
    _settle(mirror)
    for stale in sorted(p for p in root.iterdir() if p.name.isdigit())[: -max(keep, 1)]:
        _retire(stale)
    return changed


def _retire(generation: Path) -> None:
    """Remove a generation that is not in use, in one step for whoever still reads it.

    Removing a directory takes time. Partway, an index's pages are gone and the generation
    still stands, and that is how a generation looks in which the index serves nothing: a
    check reading it would pass without having seen a file. So the directory first leaves
    its name, which is one step. A reader then finds no generation at all, which it can
    tell, and what is removed afterwards has no name that anyone holds.
    """
    gone = generation.with_name(f".tmp-gone-{generation.name}")  # `switch` clears a leftover
    if gone.exists():
        shutil.rmtree(gone)
    generation.rename(gone)
    shutil.rmtree(gone)


def _called(name: str | None) -> str:
    return f"generation {name}" if name else "no generation"


def unlisted(mirror: Path) -> dict[str, list[Path]]:
    """Files in the mirror that no page of the generation in use names, by index.

    A sync never removes a file, because a lock file may hold its address. So files gather
    that no index lists any more: those of a package taken off an index that no longer owns
    it, those a sync that did not switch left in place for the next one, and those a prune
    took off their pages and was stopped before removing. Each is given with the metadata
    file beside it. Nothing is said about a mirror that has published
    nothing yet, where every file would count.
    """
    if fault := unusable(mirror):  # no page can be read, and every file would count
        raise RuntimeError(f"{fault}. What the mirror lists is not known, so nothing was pruned")
    if generation(mirror) is None:
        raise RuntimeError(f"{mirror} has no generation in use yet, so nothing in it is listed")
    out = {}
    for files in sorted(mirror.glob("*/files")):
        upstream = files.parent.name
        if files.is_symlink() or not files.is_dir() or upstream in (CURRENT, GENERATIONS):
            continue
        store = Store(mirror, upstream).pinned()
        # An index with no list of projects lists nothing, and that is no ground for taking
        # every file it holds: see `Store.unpublished`. It is asked first, since what to do
        # about it is not what to do about pages that are damaged.
        if fault := store.unpublished():
            raise NoList(upstream, f"{fault}, so nothing was pruned")
        # Pages that are damaged say nothing about what they listed. With a project's JSON
        # page lost, its files would pass for unlisted and be removed for good. So would a
        # file that only the HTML page still links, were the JSON page alone gone by.
        if faults := store.catalog()[1]:
            raise RuntimeError(
                f"{faults[0]}. The pages of {upstream} are damaged, so what they list is not "
                "known and nothing can be pruned. See `castorwheel verify`"
            )
        named = {
            store.path(e["hashes"]["sha256"], e["filename"])
            for project in store.projects()
            for e in store.entries(project)
        }
        out[upstream] = [
            path
            for path in sorted(files.rglob("*"))
            if path.is_file() and path.with_name(path.name.removesuffix(".metadata")) not in named
        ]
    return out


def forget(mirror: Path) -> None:
    """Remove every generation but the one in use.

    For when files are about to be removed: an earlier generation lists them, and would be
    a mirror with holes in it if anyone went back to it.
    """
    now = generation(mirror)
    if now is None:
        return
    root = mirror / GENERATIONS
    for other in sorted(p for p in root.iterdir() if p.name.isdigit() and p.name != now):
        _retire(other)
    (mirror / NEXT).unlink(missing_ok=True)  # it named one of them, if it is there at all


def discard(paths: Iterable[Path]) -> None:
    """Remove files from an index's `files` directory, and the directories that empties."""
    for path in paths:
        path.unlink()
        for parent in path.parents[:2]:  # <sha256>, then its two-letter directory
            with contextlib.suppress(OSError):
                parent.rmdir()


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
