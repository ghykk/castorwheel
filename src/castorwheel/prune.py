# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Taking out of the mirror what the configuration no longer asks for.

A sync only ever adds. It keeps listing what it listed before, so that a client which
resolved yesterday resolves the same today, and it keeps every file, so that a lock file
holding a file's address still installs. The mirror therefore grows for good unless
something else removes from it, and this is that something.

What goes is decided from the configuration and the mirror's own pages alone, with no
request to any index:

- A file that no configured target can install. This is what is left when a Python version
  reaches its end of life and is taken out of the targets, or a platform is: the wheels built
  for it, and whole releases that require it. No target that is still configured could ever
  be given such a file, so taking it away cannot change what any of them resolves to.
- A file that no page lists: see `store.unlisted`.

A file that is listed is first taken off its page, in a new generation that is switched to
as a sync switches. Only then are files removed, so that no page a client can be given ever
names a file that is gone.
"""

import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from packaging.version import Version

from castorwheel import pages
from castorwheel.doubts import BadRecord, dump
from castorwheel.pages import File
from castorwheel.store import CURRENT, PAGES, RECORD, Store, discard, forget, switch, unlisted
from castorwheel.targets import Target
from castorwheel.walk import file_version, fits


@dataclass
class Found:
    """What a prune would remove, by index."""

    # (project, the entry on its page) for each listed file that no target can install
    stranded: dict[str, list[tuple[str, dict[str, Any]]]] = field(default_factory=dict)
    unlisted: dict[str, list[Path]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return any(self.stranded.values()) or any(self.unlisted.values())


def installable(entry: dict[str, Any], targets: list[Target]) -> bool:
    """Whether some configured target could install the file a page entry names.

    This decides what is removed, so wherever it cannot be sure it says yes. A name or a
    bound that cannot be read is no ground for removing a file. `Requires-Python` is asked
    of every patch release, as a sync asks it: a file that 3.13.2 alone can install is
    still one that a target can install.
    """
    bound = entry.get("requires-python") or None
    try:
        return bool(fits(File(entry["filename"], "", requires_python=bound), targets))
    except ValueError:
        return True


def find(mirror: Path, targets: list[Target]) -> Found:
    """What could be removed. Nothing is changed.

    Raises RuntimeError for a mirror whose pages cannot be relied on: see `store.unlisted`,
    which is asked first for that reason.
    """
    if not targets:  # every file would count, and a configuration cannot say this
        raise RuntimeError("no targets are configured, so nothing can be judged by them")
    found = Found(unlisted=unlisted(mirror))
    for name, store in _indexes(mirror).items():
        found.stranded[name] = [
            (project, e)
            for project in store.projects()
            for e in store.entries(project)
            if not installable(e, targets)
        ]
    return found


def remove(
    mirror: Path,
    targets: list[Target],
    stop: Callable[[], bool] = lambda: False,
    said: Callable[[Found, str | None], None] = lambda found, generation: None,
) -> tuple[int, int]:
    """Remove what `find` finds. Returns how many files went, and their bytes.

    The caller holds the writer lock. `said` is told what was found, and the generation that
    was switched to if pages had to change, before any file goes. `stop` is asked between
    steps: once it says yes nothing further is removed. Stopping at any point leaves a
    mirror that `verify` passes, and the next run removes the rest.
    """
    found = find(mirror, targets)
    stores = _indexes(mirror)
    made = None
    if any(found.stranded.values()):
        # One generation is kept: those from before list files that are about to go.
        switch(mirror, list(stores), lambda: _trimmed(stores, targets), 1, stop)
        made = (mirror / CURRENT).resolve().name
    said(found, made)
    if not found or stop():
        return 0, 0
    forget(mirror)
    # Asked again, of the generation now in use: what it took off its pages is unlisted now.
    going = [path for paths in unlisted(mirror).values() for path in paths]
    count = freed = 0
    for path in going:
        if stop():
            break
        freed += path.stat().st_size
        discard([path])
        count += 1
    return count, freed


def _indexes(mirror: Path) -> dict[str, Store]:
    """Every index in the generation in use, configured still or not, read from it alone.

    One that nothing was published to is among them. It has no pages, and still has its
    record of what its upstream could not serve, which `verify` goes by.
    """
    live = (mirror / CURRENT).resolve()
    return {p.name: Store(mirror, p.name, p) for p in sorted(live.iterdir()) if p.is_dir()}


def _trimmed(stores: dict[str, Store], targets: list[Target]) -> Iterator[tuple[str, bytes]]:
    """The generation in use without the files no target can install, as `switch` takes it.

    A page that loses nothing is given as it is, byte for byte, and one that loses some of its
    files is written anew with the rest. A project that loses them all leaves the index. An
    index that loses every project keeps its list of projects, now empty: without one, the
    files that are about to go could not be told from files whose pages were lost.
    """
    for name, store in stores.items():
        listed: dict[str, set[Version]] = {}  # with the versions that stay
        for project in store.projects():
            as_served = store.page(project)
            if as_served is None:
                continue
            data = json.loads(as_served[0])
            kept = [e for e in data["files"] if installable(e, targets)]
            if not kept:
                continue
            versions = {v for e in kept if (v := file_version(File(e["filename"], "")))}
            listed[project] = versions
            made = as_served
            if len(kept) < len(data["files"]):
                made = pages.render(
                    project, kept, [str(v) for v in sorted(versions)], data.get("project-status")
                )
            for page, content in zip(PAGES, made, strict=True):
                yield f"{name}/simple/{project}/{page}", content
        simple = store.live / "simple"
        if (simple / PAGES[0]).is_file():
            root = (
                ((simple / PAGES[0]).read_bytes(), (simple / PAGES[1]).read_bytes())
                if list(listed) == store.projects()
                else pages.render_root(list(listed))
            )
            for page, content in zip(PAGES, root, strict=True):
                yield f"{name}/simple/{page}", content
        for rel in store.beside():
            body = (store.live / rel).read_bytes()
            yield f"{name}/{rel}", _uncertain(store, listed, body) if rel == RECORD else body


def _uncertain(store: Store, listed: Mapping[str, set[Version]], body: bytes) -> bytes:
    """An index's `uncertain.json` without the versions that leave its pages.

    One that cannot be read stays as it is, for `verify` to name.
    """
    try:
        doubts = store.uncertain()
    except BadRecord:
        return body
    out = []
    for doubt in doubts:
        left = tuple(v for v in doubt.versions if Version(v) in listed.get(doubt.project, ()))
        if left or (not doubt.versions and doubt.project in listed):
            out.append(replace(doubt, versions=left))
    return dump(out)
