# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Check a finished mirror from a client's point of view, using uv against the directory itself.

Every configured requirement is checked on every target, exactly as written. A requirement the
mirror cannot satisfy for a target is a failure, named by requirement and target. The one
exception is a requirement the upstream index itself could not serve at the last sync, such as
a Linux-only package on Windows: that is reported as skipped.

uv is given the indexes a client would have: the default one, and the indexes that own names,
which come first so that an owned name is taken from its owner. Where several indexes own the
same names, as CUDA builds do, a client has one of them, so each is checked on its own.

uv can only be asked about the systems it has a name for, and the newest of those has glibc
2.40. A target with a newer glibc is asked for as 2.40, and uv would then refuse a wheel built
for 2.41 that the target installs. For such a target uv reads a copy of the pages, made for the
length of the check, in which exactly those wheels carry the tag of 2.40: see `_views`.
"""

import asyncio
import contextlib
import functools
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from castorwheel.config import Config
from castorwheel.dists import parse_metadata
from castorwheel.pages import File, render
from castorwheel.store import PAGES, Store
from castorwheel.targets import UV_GLIBC, Platform, Target
from castorwheel.walk import builds, file_version, fits, limit_on, wanted_on

NOTHING = "nothing in the mirror satisfies it for this target"
UPSTREAM = "the upstream index had nothing for this target at the last sync"
TOGETHER = "apply together on this target, and nothing in the mirror meets them all"


@dataclass
class Case:
    upstream: str
    requirement: str
    target: Target
    problem: str | None = None
    skipped: str | None = None


def _mirrored(store: Store, name: str) -> dict[Version, list[tuple[File, str]]]:
    """Files of a project the mirror serves, by version, each with its hash."""
    out: dict[Version, list[tuple[File, str]]] = {}
    for e in store.entries(name):
        f = File(
            e["filename"],
            e["url"],
            e["hashes"],
            e["size"],
            e.get("requires-python"),
            e["yanked"],
            e["core-metadata"],
        )
        if (version := file_version(f)) and not f.yanked:
            out.setdefault(version, []).append((f, e["hashes"]["sha256"]))
    return out


def _extras(store: Store, files: list[tuple[File, str]], skip: frozenset[str]) -> list[str]:
    """The extras these wheels declare, together: wheels of one release can differ."""
    declared: set[str] = set()
    for f, sha in files:
        if f.is_wheel:
            data = store.path(sha, f.filename + ".metadata").read_bytes()
            declared |= set(parse_metadata(data).extras)
    return sorted(e for e in declared if canonicalize_name(e) not in skip)


def _unmarked(requirement: str) -> str:
    """A requirement without its marker, for uv.

    `cases` has already decided that the requirement applies to the target. uv would decide
    again for the first patch release of that Python alone, and resolve nothing for a marker
    such as `python_full_version >= "3.12.1"`.
    """
    r = Requirement(requirement)
    r.marker = None
    return str(r)


def _together(
    upstream: str,
    packages: Iterable[str],
    store: Store,
    unavailable: dict[str, list[str]],
    targets: list[Target],
) -> list[Case]:
    """Requirements for one package that apply on the same target, checked as one.

    Each can be met by a different version and so pass by itself, while a client that has
    to meet them all finds nothing. Planning treats them as one limit, by `limit_on`, and so
    does this.
    """
    named: dict[str, dict[str, Requirement]] = {}
    for text in packages:
        r = Requirement(text)
        named.setdefault(canonicalize_name(r.name), {})[text] = r
    out = []
    for name, written in named.items():
        mirrored = _mirrored(store, name)
        for t in targets:
            applying = [r for r in written.values() if wanted_on(r, t)]
            limit = limit_on(written.values(), t)
            if len(applying) < 2 or limit is None:
                continue
            extras = sorted({canonicalize_name(e) for r in applying for e in r.extras})
            both = f"{name}{'[' + ','.join(extras) + ']' if extras else ''}{limit}"
            met = any(
                limit.contains(version, prereleases=True) and any(fits(f, [t]) for f, _ in files)
                for version, files in mirrored.items()
            )
            if met:
                out.append(Case(upstream, both, t))
            elif any(str(t) in unavailable.get(text, []) for text in written):
                out.append(Case(upstream, both, t, skipped=UPSTREAM))
            else:
                said = " and ".join(f"`{r}`" for r in applying)
                out.append(Case(upstream, both, t, problem=f"{said} {TOGETHER}"))
    return out


def cases(config: Config, versions: bool = False) -> list[Case]:
    """What to check: each configured requirement on each target, then each extra.

    The requirement itself is handed to uv as written, so uv picks the version a client would.
    Extras are checked on the newest version the target can install. With `versions`, every
    mirrored version the requirement accepts is checked too, on each target that can install it.
    """
    out = []
    for u in config.upstreams:
        store = Store(config.mirror, u.name).pinned()
        unavailable = store.unavailable()
        for text in u.packages:
            r = Requirement(text)
            name = canonicalize_name(r.name)
            accepted = {
                version: files
                for version, files in _mirrored(store, name).items()
                if r.specifier.contains(version, prereleases=True)
            }
            for t in config.targets:
                if not wanted_on(r, t):
                    continue
                usable = sorted(
                    version
                    for version, files in accepted.items()
                    if any(fits(f, [t]) for f, _ in files)
                )
                if not usable and str(t) in unavailable.get(text, []):
                    out.append(Case(u.name, text, t, skipped=UPSTREAM))
                    continue
                if not usable:
                    out.append(Case(u.name, text, t, problem=NOTHING))
                    continue
                out.append(Case(u.name, text, t))
                finals = [v for v in usable if not v.is_prerelease] or usable
                for version in usable if versions else finals[-1:]:
                    installable = [x for x in accepted[version] if fits(x[0], [t])]
                    extras = _extras(store, installable, config.skip_extras)
                    pins = [f"{name}=={version}"] if versions else []
                    pins += [f"{name}[{x}]=={version}" for x in extras]
                    out += [Case(u.name, pin, t) for pin in pins]
        out += _together(u.name, u.packages, store, unavailable, config.targets)
    return out


_NEWER = re.compile(rb"manylinux_(\d+)_(\d+)_")


def _view(
    store: Store,
    root: Path,
    pages: dict[str, dict[str, Any]],
    renames: dict[str, dict[str, str | None]],
) -> str:
    """Write one index as uv is to see it, and give its address.

    A project with nothing renamed is a link to its pages in the mirror. The others get pages
    of their own, which name each renamed wheel through a link to the file in the mirror, and
    leave out each wheel that has no name here.
    """
    (root / "simple").mkdir(parents=True)
    (root / "files").symlink_to(store.files.resolve(), target_is_directory=True)
    for project in store.projects():
        if project not in renames:
            there = store.live / "simple" / project
            (root / "simple" / project).symlink_to(there, target_is_directory=True)
            continue
        entries = []
        for e in pages[project]["files"]:
            alias = renames[project].get(e["filename"], e["filename"])
            if alias is None:
                continue
            if alias != e["filename"]:
                sha = e["hashes"]["sha256"]
                held = root / "renamed" / sha
                held.mkdir(parents=True, exist_ok=True)
                for suffix in ("", ".metadata"):
                    real = store.path(sha, e["filename"] + suffix).resolve()
                    if real.is_file():
                        (held / (alias + suffix)).symlink_to(real)
                e = e | {"filename": alias, "url": f"../../renamed/{sha}/{quote(alias)}"}
            entries.append(e)
        data = pages[project]
        made = render(data["name"], entries, data["versions"], data.get("project-status"))
        (root / "simple" / project).mkdir()
        for name, body in zip(PAGES, made, strict=True):
            (root / "simple" / project / name).write_bytes(body)
    return (root / "simple").as_uri()


def _renames(platform: Platform, files: list[dict[str, Any]]) -> dict[str, str | None]:
    """The files of one page that uv is to see under another name, or not at all (None).

    Two wheels of a release can come to the same name: one built for glibc 2.41 and one for
    2.42, on a system with 2.43. A client installs one of them and reads its requirements
    alone: the one the platform likes best, and one that is not withdrawn before one that
    is. That one gets the name, and the other is left out.
    """

    def choice(f: dict[str, Any]) -> tuple[bool, int]:
        return f["yanked"] is not False, platform.liking(f["filename"])

    best: dict[str, dict[str, Any]] = {}
    for f in files:
        new = platform.uv_filename(f["filename"])
        if new not in best or choice(f) < choice(best[new]):
            best[new] = f
    out: dict[str, str | None] = {}
    for f in files:
        old, new = f["filename"], platform.uv_filename(f["filename"])
        if best[new] is not f:
            out[old] = None
        elif new != old:
            out[old] = new
    return out


def _views(
    config: Config, scratch: Path, platforms: Iterable[Platform]
) -> dict[tuple[str, str], str]:
    """Where uv reads an index for a platform whose glibc it cannot name: {(platform, index): URL}.

    Only an index that holds a wheel `Platform.uv_filename` renames for the platform is here.
    Every other index is read from the mirror itself, for every platform.
    """
    platforms = sorted(platforms, key=lambda p: p.name)
    out = {}
    for u in config.upstreams:
        store = Store(config.mirror, u.name).pinned()
        pages = {}
        for project in store.projects():
            raw = (store.live / "simple" / project / PAGES[0]).read_bytes()
            if any((int(a), int(b)) > UV_GLIBC for a, b in _NEWER.findall(raw)):
                pages[project] = json.loads(raw)
        made: dict[frozenset[tuple[str, str | None]], str] = {}  # platforms often share a view
        for p in platforms:
            renames = {}
            for project, data in pages.items():
                if changed := _renames(p, data["files"]):
                    renames[project] = changed
            if not renames:
                continue
            same = frozenset(pair for changed in renames.values() for pair in changed.items())
            if same not in made:
                made[same] = _view(store, scratch / u.name / str(len(made)), pages, renames)
            out[p.name, u.name] = made[same]
    return out


async def resolve(config: Config, *, versions: bool = False, jobs: int = 4) -> list[Case]:
    """Run every case through uv, with the mirror directory as its only index."""
    todo = cases(config, versions)
    pending = [c for c in todo if c.problem is None and c.skipped is None]
    if not pending:
        return todo
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("`verify --resolve` needs uv on the PATH")
    default = next(u.name for u in config.upstreams if not u.owns)
    url = {
        u.name: (Store(config.mirror, u.name).live / "simple").resolve().as_uri()
        for u in config.upstreams
    }
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_")}
    env["UV_CACHE_DIR"] = str((config.state / "uv").resolve())
    gate = asyncio.Semaphore(jobs)
    beyond = {
        c.target.platform for c in pending if (c.target.platform.glibc or UV_GLIBC) > UV_GLIBC
    }
    renamed: dict[tuple[str, str], str] = {}

    async def attempt(case: Case, owners: tuple[str, ...]) -> str | None:
        """What uv says is wrong with this case, given these indexes beside the default one."""
        platform = case.target.platform.name
        indexes = ["--default-index", renamed.get((platform, default), url[default])]
        for name in owners:
            indexes += ["--index", renamed.get((platform, name), url[name])]
        async with gate:
            process = await asyncio.create_subprocess_exec(
                uv,
                "pip",
                "compile",
                "-",
                "-q",
                "--no-config",
                "--no-header",
                "--no-python-downloads",
                "--python-version",
                case.target.python,
                "--python-platform",
                case.target.platform.uv_name,
                *indexes,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, err = await process.communicate(_unmarked(case.requirement).encode())
        return " ".join(err.decode("utf-8", "replace").split()) if process.returncode else None

    @functools.cache
    def combinations(asking: str) -> list[tuple[str, ...]]:
        return builds(config.upstreams, asking)  # the same for every case of an index

    async def run(case: Case) -> None:
        # A package on the default index that needs nothing owned resolves from that index
        # alone, and then does so whichever build a client has. Only when it does not is it
        # tried with each build in turn. Owned names are served by their owners alone.
        if case.upstream == default and await attempt(case, ()) is None:
            return
        failed: dict[str, list[str]] = {}
        for owners in combinations(case.upstream):
            if problem := await attempt(case, owners):
                beside = [name for name in owners if name != case.upstream]
                failed.setdefault(problem, []).append(" and ".join(beside))
        case.problem = (
            "; ".join(
                f"with {', '.join(which)}: {problem}" if any(which) else problem
                for problem, which in failed.items()
            )
            or None
        )

    with contextlib.ExitStack() as stack:
        if beyond:
            config.state.mkdir(parents=True, exist_ok=True)
            scratch = stack.enter_context(
                tempfile.TemporaryDirectory(dir=config.state, prefix="verify-")
            )
            # absolute, as a file address has to be: before Python 3.12 the name it gives is
            # relative when the state directory is
            there = Path(scratch).resolve()
            renamed.update(await asyncio.to_thread(_views, config, there, beyond))
        await asyncio.gather(*(run(c) for c in pending))
    return todo
