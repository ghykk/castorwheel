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

The whole check reads one generation of the mirror, found by one look at `current`. A sync or
a prune that switches meanwhile changes nothing about what is read: see `steady`.
"""

import asyncio
import contextlib
import functools
import json
import os
import re
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import quote

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from castorwheel.config import Config
from castorwheel.dists import parse_metadata
from castorwheel.doubts import BadRecord, Doubt
from castorwheel.pages import File, render
from castorwheel.store import PAGES, Store, generation, snapshot
from castorwheel.systems import possible, settled, systems
from castorwheel.targets import UV_GLIBC, Target
from castorwheel.walk import (
    accepts,
    builds,
    combined,
    file_version,
    fits,
    pinned,
    releases,
    together,
)

NOTHING = "nothing in the mirror satisfies it for this target"
UPSTREAM = "the upstream index had nothing for this target at the last sync"
TOGETHER = "apply together on this target, and nothing in the mirror meets them all"
RELEASE = (
    "This may be no fault of the mirror: uv takes the release of the system to be empty, "
    "and what this needs depends on it"
)
TRIES = 3  # checks made before giving up on a mirror that switches during every one


@dataclass
class Case:
    upstream: str
    requirement: str
    target: Target
    problem: str | None = None
    skipped: str | None = None
    lines: tuple[str, ...] = ()  # what uv is given, where that is not the requirement alone
    # The patch release of the target's Python that uv is asked about: the first one the
    # requirement applies to, or the first of those that can install what is mirrored for
    # it, by `_release`. 0 unless a marker or a Requires-Python keeps it from the first.
    patch: int = 0

    @property
    def python(self) -> str:
        """The Python uv is asked about. A version without a patch number is its first release."""
        return f"{self.target.python}.{self.patch}" if self.patch else self.target.python

    @property
    def where(self) -> str:
        """The target, with the patch release where the check is made on a later one."""
        return f"python {self.python} on {self.target.platform.name}"


def _named(requirement: Requirement) -> Version | None:
    """The one version this requirement names, for which a client reads a withdrawn file.

    Planning goes by the same rule, to tell what a withdrawn file serves: see `pinned`.
    """
    return pinned(requirement.specifier)


def _held(what: str, version: Version, named: Version | None) -> tuple[str, ...]:
    """What uv is given for a pin that this check makes of a configured requirement.

    The pin holds uv to one version, to check an extra there or that version itself. It is
    reported with `==`, and goes to uv with `===`: to uv `==1.0` takes 1.0+cu1 as well and,
    that being the higher, would check the local build in the place of 1.0. `===1.0` is
    that one version.

    Alone, it would also name the version, and uv would read withdrawn wheels of it that the
    configured requirement gives no client: the check then fails on what a withdrawn wheel
    needs although every client is served another wheel. So unless the configured
    requirement names this version itself, the pin goes with a second limit that the
    version meets. uv then no longer takes it as naming a version.
    """
    exact = f"{what}==={version}"
    return (exact if version == named else f"{exact},>={version.public}",)


def _applies(r: Requirement, target: Target, patch: int) -> bool:
    """Whether a requirement applies on one patch release of the target's Python, to a
    client on some release of its operating system."""
    return r.marker is None or possible(r.marker).evaluate(
        {**target.environment(patch), "extra": ""}
    )


def _exactly(
    written: list[Requirement], applying: list[Requirement], target: Target, patch: int
) -> bool:
    """Whether these, of the requirements written for a package, are the ones that apply
    on one patch release: whether it has clients that `together` gave this set for."""
    environment = {**target.environment(patch), "extra": ""}
    return any(
        applying
        == [r for r in written if not r.marker or settled(r.marker, answers).evaluate(environment)]
        for answers in systems(r.marker for r in written)
    )


def _release(
    applies: Callable[[int], bool], target: Target, files: list[tuple[File, str]], first: int
) -> int | None:
    """The patch release of the target's Python to check one version on, for what is
    being checked there: a requirement, or several that are held together.

    That is `first`, the first release they apply to, when the target can install one of
    the version's files there. A version for 3.13.1 to 3.13.3 is otherwise checked on the
    first release that can install it and that `applies` holds for: asked about 3.13.0, uv
    would find nothing of it, though the target has the version, as planning sees it, on
    the releases that can install it. None when no release is both, and the version is
    then none for this check on this target.
    """
    able: frozenset[int] = frozenset()
    for f, _ in files:
        if fits(f, [target]):
            able |= releases(f.requires_python or "", target.python)
    if first in able:
        return first
    return next((patch for patch in sorted(able) if applies(patch)), None)


def _checked(first: int, on: Iterable[int]) -> int:
    """The release to check on, given the one for each version that would do: the first
    release that is asked about when a version is for it, and else the earliest of them."""
    on = set(on)
    return first if first in on or not on else min(on)


def _mirrored(
    store: Store, name: str, named: Iterable[Version | None] = ()
) -> dict[Version, list[tuple[File, str]]]:
    """Files of a project the mirror serves, by version, each with its hash.

    A withdrawn file is among them only if its version is one of `named`, those that the
    requirements being checked name: a client passes over every other.
    """
    named = set(named)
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
        if (version := file_version(f)) and (not f.yanked or version in named):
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

    `cases` has already decided that the requirement applies to the target, and on which
    patch release of its Python uv is to be asked: `Case.patch`. Requirements checked as
    one apply together on that release, and other lines of the configuration that a
    marker keeps to other releases are not among them. So nothing is left for the marker
    to decide.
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
    to meet them all finds nothing. Planning treats them as one limit, by `limits_on`, and
    so does this. Which of them one client meets at once is for `together` to say: markers
    that tell the patch releases of a Python apart can give a target several such sets, and
    each is a case, or none at all, where no release is asked for two requirements.

    uv is given them one to a line, as a client would be, and not the limit they come to:
    `radio==1.0` beside `radio>=0.5` lets uv read a withdrawn wheel of 1.0, and
    `radio==1.0,>=0.5` does not.
    """
    named: dict[str, dict[str, Requirement]] = {}
    for text in packages:
        r = Requirement(text)
        named.setdefault(canonicalize_name(r.name), {})[text] = r
    out = []
    for name, written in named.items():
        as_written = {id(r): text for text, r in written.items()}
        for t in targets:
            for first, applying in together(written.values(), t):
                if len(applying) < 2:
                    continue
                same = functools.partial(_exactly, list(written.values()), applying, t)
                limit = combined(applying)
                extras = sorted({canonicalize_name(e) for r in applying for e in r.extras})
                both = f"{name}{'[' + ','.join(extras) + ']' if extras else ''}{limit}"
                mirrored = _mirrored(store, name, map(_named, applying))
                on = [
                    at
                    for version, files in mirrored.items()
                    if accepts(limit, version)
                    and (at := _release(same, t, files, first)) is not None
                ]
                met = bool(on)
                case = Case(upstream, both, t, patch=_checked(first, on))
                # What upstream could not serve excuses the requirements it was asked for,
                # and not one that a marker keeps to other patch releases of this Python.
                if met:
                    case.lines = tuple(str(r) for r in applying)
                elif any(str(t) in unavailable.get(as_written[id(r)], []) for r in applying):
                    case.skipped = UPSTREAM
                else:
                    said = " and ".join(f"`{r}`" for r in applying)
                    case.problem = f"{said} {TOGETHER}"
                out.append(case)
    return out


def cases(
    config: Config, versions: bool = False, stores: dict[str, Store] | None = None
) -> list[Case]:
    """What to check: each configured requirement on each target, then each extra.

    The requirement itself is handed to uv as written, so uv picks the version a client would.
    uv is asked about the first patch release of the target's Python that the requirement
    applies to, so that what its dependencies ask for there, and the Python they require,
    are judged as a client on that release meets them. Where no mirrored version is for
    that release, it is the first one that a version is for, by `_release` and `_checked`:
    the target has what some release of its Python can install, as it does for planning.
    Extras are checked on the newest version the target can install. With `versions`, every
    mirrored version the requirement accepts is checked too, on each target that can install it.
    Such a check of one version is made on a patch release that can install that version,
    by `_release`.
    A withdrawn file counts as mirrored only for a requirement that names its very version,
    by `_named`: uv is then asked, and holds the wheel to its dependencies like any other.
    The pins made here for extras and versions follow the requirement they are made of in
    that, by `_held`.
    The indexes are read as `stores` has them, or else as one generation has them now.
    """
    stores = stores or snapshot(config.mirror, [u.name for u in config.upstreams])
    out = []
    for u in config.upstreams:
        store = stores[u.name]
        unavailable = store.unavailable()
        for text in u.packages:
            r = Requirement(text)
            name = canonicalize_name(r.name)
            accepted = {
                version: files
                for version, files in _mirrored(store, name, [_named(r)]).items()
                if accepts(r.specifier, version)
            }
            for t in config.targets:
                applying = together([r], t)
                if not applying:
                    continue
                patch = applying[0][0]
                on = {
                    version: at
                    for version, files in accepted.items()
                    if (at := _release(functools.partial(_applies, r, t), t, files, patch))
                    is not None
                }
                usable = sorted(on)
                if not usable and str(t) in unavailable.get(text, []):
                    out.append(Case(u.name, text, t, skipped=UPSTREAM, patch=patch))
                    continue
                if not usable:
                    out.append(Case(u.name, text, t, problem=NOTHING, patch=patch))
                    continue
                out.append(Case(u.name, text, t, patch=_checked(patch, on.values())))
                finals = [v for v in usable if not v.is_prerelease] or usable
                for version in usable if versions else finals[-1:]:
                    installable = [x for x in accepted[version] if fits(x[0], [t])]
                    extras = _extras(store, installable, config.skip_extras)
                    asked: list[str] = [name] if versions else []
                    asked += [f"{name}[{x}]" for x in extras]
                    out += [
                        Case(
                            u.name,
                            f"{of}=={version}",
                            t,
                            lines=_held(of, version, _named(r)),
                            patch=on[version],
                        )
                        for of in asked
                    ]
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


def _renames(target: Target, files: list[dict[str, Any]]) -> dict[str, str | None]:
    """The files of one page that uv is to see under another name, or not at all (None).

    The view has to bring uv to the answer it would give if it could be asked about the
    target itself. A new name alone does not: named as one for glibc 2.40, a wheel for 2.41
    is no better to uv than a wheel that is for 2.40, or for 2.39 and 2.40 both, and uv
    then goes by the build number, which it looks at last. Two wheels for 2.41 and 2.42
    even come to one name.

    So where a release has a wheel to rename, uv is shown the one wheel it would read on
    the target, of all those whose tags the target installs: the wheel whose best tag comes
    first in `Target.order`, then the higher build number, and of wheels alike in both the
    one the page lists first. The others are left out. A release with no wheel to rename
    stays as it is, since uv orders those wheels as it would for the target. So does every
    wheel with no tag for the target: uv refuses it here as well.

    A withdrawn wheel is read like any other where a requirement names its version with
    `==`, and passed over everywhere else. Which of the two it is depends on the
    requirement, so where the wheel uv would read is withdrawn, uv is shown a second one:
    the wheel it would read of those that are not. That one must lose to the first
    wherever both count, so if the first has the tag of 2.40 the second is named as for
    2.39: see `Platform.uv_filename`.

    Requires-Python has no part in the choice, because it has none in uv's. uv picks the
    wheel by its tags and then holds the release to what that wheel asks for, so a release
    whose preferred wheel wants a newer Python is one uv cannot use on this target, whatever
    its other wheels say. pip would pass over that wheel and install another. The check
    says what uv says, on a target uv can name and on one it cannot alike.
    """
    Wheel = tuple[tuple[int, tuple[Any, ...]], str, bool]  # preference, filename, withdrawn
    releases: dict[Version, list[Wheel]] = {}
    for f in files:
        try:
            _, version, build, tags = parse_wheel_filename(f["filename"])
        except ValueError:  # not a wheel, or not one a client can read
            continue
        places = [target.order[tag] for tag in tags if tag in target.order]
        if places:
            wanted = (-min(places), tuple(build))
            releases.setdefault(version, []).append(
                (wanted, f["filename"], f["yanked"] is not False)
            )
    rename = target.platform.uv_filename
    out: dict[str, str | None] = {}
    for wheels in releases.values():
        if all(rename(name) == name for _, name, _ in wheels):
            continue
        # of equals, `max` gives the first on the page
        _, best, withdrawn = max(wheels, key=lambda wheel: wheel[0])
        shown = {best: rename(best)}
        standing = [wheel for wheel in wheels if not wheel[2]]
        if withdrawn and standing:
            _, second, _ = max(standing, key=lambda wheel: wheel[0])
            shown[second] = rename(second, below=shown[best] != best)
        for _, name, _ in wheels:
            if name not in shown:
                out[name] = None
            elif shown[name] != name:
                out[name] = shown[name]
    return out


def _views(
    stores: dict[str, Store], scratch: Path, targets: Iterable[Target]
) -> dict[tuple[Target, str], str]:
    """Where uv reads an index for a target whose glibc it cannot name: {(target, index): URL}.

    Only an index in which `_renames` changes something for the target is here. Every other
    index is read from the mirror itself. Which wheel of a release a client installs depends
    on its Python as well as its platform, so each target has its view, and targets that
    come to the same one share it.
    """
    targets = sorted(targets, key=str)
    out = {}
    for name, store in stores.items():
        pages = {}
        for project in store.projects():
            raw = (store.live / "simple" / project / PAGES[0]).read_bytes()
            if any((int(a), int(b)) > UV_GLIBC for a, b in _NEWER.findall(raw)):
                pages[project] = json.loads(raw)
        made: dict[frozenset[tuple[str, str | None]], str] = {}
        for t in targets:
            renames = {}
            for project, data in pages.items():
                if changed := _renames(t, data["files"]):
                    renames[project] = changed
            if not renames:
                continue
            same = frozenset(pair for changed in renames.values() for pair in changed.items())
            if same not in made:
                made[same] = _view(store, scratch / name / str(len(made)), pages, renames)
            out[t, name] = made[same]
    return out


def unasked(stores: dict[str, Store]) -> tuple[list[Doubt], list[str]]:
    """The dependencies that hang on the release of the system, which uv cannot be asked about.

    Asked about another platform, uv takes `platform_release` and `platform_version` to be
    empty. A dependency that some release needs then goes unchecked, and one that no real
    release needs can be asked for and fail. The mirror holds the first kind all the same.

    Returned with what is wrong with the records of them, for each index whose record cannot
    be read. That is no fault in what the mirror serves.
    """
    out, bad = [], []
    for name, store in stores.items():
        try:
            found = store.uncertain()
        except BadRecord as e:
            bad.append(str(e))
            continue
        out += [replace(d, project=f"{name}/{d.project}") for d in found if d.kind == "system"]
    return out, bad


T = TypeVar("T")


async def steady(
    config: Config, once: Callable[[dict[str, Store]], Awaitable[tuple[T, bool]]]
) -> T:
    """What `once` finds in one generation of the mirror, which stayed whole meanwhile.

    `once` is given every index reading the same generation, from one look at `current`,
    and says what it found and whether any of it is a fault. Indexes of two generations
    together are a mirror nobody published, and so are the files of one generation beside
    the dependencies of the next: each can pass where the mirror fails, or fail where it
    passes.

    A generation is only a directory. The switch that replaces it can clear it away, at
    once with `keep-generations = 1`, and a prune removes files that it lists. A check
    that was overtaken like that and found faults, or could not read to the end, says
    nothing about the mirror. It is made again, all of it, on the generation then in use,
    and only the check that stands is reported.
    """
    for _ in range(TRIES):
        before = generation(config.mirror)
        stores = snapshot(config.mirror, [u.name for u in config.upstreams])
        try:
            found, faulty = await once(stores)
        except (OSError, ValueError):
            if generation(config.mirror) == before:
                raise
            continue
        whole = all(store.live.parent.is_dir() for store in stores.values())
        if generation(config.mirror) == before or (whole and not faulty):
            return found
    raise RuntimeError(
        f"{config.mirror} switched to another generation during each of {TRIES} checks, so "
        "none of them says what a client finds there. Run this again when no sync or prune "
        "is running"
    )


async def resolve(
    config: Config,
    stores: dict[str, Store] | None = None,
    *,
    versions: bool = False,
    jobs: int = 4,
) -> list[Case]:
    """Run every case through uv, with the mirror directory as its only index.

    The cases, the indexes uv is given and the views made for it are all read as `stores`
    has them. Without `stores` the check is made by `steady`, on one generation.
    """
    if stores is None:

        async def once(stores: dict[str, Store]) -> tuple[list[Case], bool]:
            found = await resolve(config, stores, versions=versions, jobs=jobs)
            return found, any(c.problem for c in found)

        return await steady(config, once)
    todo = cases(config, versions, stores)
    pending = [c for c in todo if c.problem is None and c.skipped is None]
    if not pending:
        return todo
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("`verify --resolve` needs uv on the PATH")
    default = next(u.name for u in config.upstreams if not u.owns)
    url = {name: (store.live / "simple").as_uri() for name, store in stores.items()}
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_")}
    env["UV_CACHE_DIR"] = str((config.state / "uv").resolve())
    gate = asyncio.Semaphore(jobs)
    open_ = {doubt.project.partition("/")[2] for doubt in unasked(stores)[0]}
    beyond = {c.target for c in pending if (c.target.platform.glibc or UV_GLIBC) > UV_GLIBC}
    renamed: dict[tuple[Target, str], str] = {}

    async def attempt(case: Case, owners: tuple[str, ...]) -> str | None:
        """What uv says is wrong with this case, given these indexes beside the default one."""
        indexes = ["--default-index", renamed.get((case.target, default), url[default])]
        for name in owners:
            indexes += ["--index", renamed.get((case.target, name), url[name])]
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
                case.python,
                "--python-platform",
                case.target.platform.uv_name,
                *indexes,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            asked = "\n".join(_unmarked(line) for line in case.lines or (case.requirement,))
            _, err = await process.communicate(asked.encode())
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
        # uv names the packages on the way to what it did not find.
        if case.problem and open_ & set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", case.problem)):
            case.problem += f". {RELEASE}"

    with contextlib.ExitStack() as stack:
        if beyond:
            config.state.mkdir(parents=True, exist_ok=True)
            scratch = stack.enter_context(
                tempfile.TemporaryDirectory(dir=config.state, prefix="verify-")
            )
            # absolute, as a file address has to be: before Python 3.12 the name it gives is
            # relative when the state directory is
            there = Path(scratch).resolve()
            renamed.update(await asyncio.to_thread(_views, stores, there, beyond))
        await asyncio.gather(*(run(c) for c in pending))
    return todo
