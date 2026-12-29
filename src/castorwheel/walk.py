# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Decide what to mirror. No I/O: feed answers in, take questions out.

The rule is one lowest version per package for the whole mirror. Every requirement met along the
way, from any package on any index, that states a lower limit is turned into the oldest version
it accepts. The package is mirrored from the lowest of those upwards, and the requirements of
each version kept are followed in turn. There is no solver, so the result never depends on one
set of versions happening to work together.

A requirement without a lower limit ("numpy", "numpy<3") says nothing about how old is old
enough. It is set aside until everything else is settled, and usually what is kept by then
satisfies it. A package that only ever gets such requirements is first tried with its newest
release, to learn what that asks of others, and is then mirrored in full.

"Oldest" prefers versions some target can install without compiling. Otherwise a limit written
long ago would bring in source releases that no current Python can build.

A minimum in the configuration is a hard stop: nothing else can pull older versions back in.

A requirement named in the configuration limits the package only on the targets its marker
applies to. `lib<2; python_version < "3.13"` beside `lib>=2; python_version >= "3.13"` asks
for old versions on one Python and new ones on the other, and the files of both are kept. Two
requirements that apply to the same target must both hold there. A marker can also tell
the patch releases of one Python apart, with python_full_version. Requirements are then held
together on the releases they share, and each is met by itself on the rest.

With a cool-down, a file counts only once it has been on its index for the time set, as if
the page were read that much earlier. Three things pass sooner: a file the mirror already
serves, a version that fixes a published vulnerability in the version before it, and a
package or an index given a shorter time of its own.
"""

import re
from collections import deque
from collections.abc import Collection, Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import (
    InvalidSdistFilename,
    InvalidWheelFilename,
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version

from castorwheel.dists import Info
from castorwheel.pages import Advisory, File, Page
from castorwheel.targets import LAST, PATCH, Target

# A version that passes its cool-down as a security fix does so with the files of its release:
# those uploaded within this long of its first one. Of 493 releases of 20 much used packages,
# 440 were complete inside it. What comes later is mostly a wheel for a newer Python, added
# weeks on. Without this bound, whoever can upload to a package could add a file to any
# version an advisory once named, and have it taken at once.
RELEASE = timedelta(hours=6)

EXTRA = re.compile(r"""extra\s*==\s*["']([^"']+)["']|["']([^"']+)["']\s*==\s*extra""")
QUOTED = re.compile(r"""'[^']*'|"[^"]*\"""")


def _extras_named(marker: str) -> frozenset[str] | None:
    """The extras a marker asks about by name, or None when it does not say which.

    `extra == "fast"` can only be decided by the extra `fast`, so no other needs trying,
    and most markers are of that kind. Asked any other way, as in `"fast" in extra`, the
    marker does not show which extras it holds for, and each one in play has to be tried.
    """
    left = QUOTED.sub("", EXTRA.sub("", marker))
    if re.search(r"\bextra\b", left):
        return None
    return frozenset(canonicalize_name(a or b) for a, b in EXTRA.findall(marker))


@dataclass(frozen=True)
class Upstream:
    name: str
    url: str
    packages: tuple[str, ...] = ()
    owns: frozenset[str] = frozenset()  # names served from here and nowhere else
    # Where this index answers "which vulnerabilities does this version have", in the form of
    # PyPI's JSON API: <advisories><project>/<version>/json. Empty when nothing is to be asked.
    advisories: str = ""


@dataclass(frozen=True)
class Key:
    upstream: str
    name: str

    def __str__(self) -> str:
        return f"{self.upstream}/{self.name}"


@dataclass
class Cooldown:
    """How many days a file must have been on its index before it is mirrored.

    The most particular setting wins: the package's own, then its index's, then the general
    one. Nought means no wait.
    """

    days: float = 0.0
    upstreams: dict[str, float] = field(default_factory=dict)
    packages: dict[str, float] = field(default_factory=dict)
    security_fixes: bool = True  # a version that fixes a published vulnerability does not wait

    def wait(self, key: Key) -> timedelta:
        days = self.packages.get(key.name, self.upstreams.get(key.upstream, self.days))
        return timedelta(days=days)


def _released(page: Page) -> dict[Version, datetime | None]:
    """When each version on a page got its first file. None where no file of it has a time."""
    out: dict[Version, datetime | None] = {}
    for f in page.files:
        if (version := file_version(f)) is not None:
            at, first = uploaded(f), out.get(version)
            out[version] = at if first is None or (at is not None and at < first) else first
    return out


def _begun(page: Page, held: Collection[str]) -> set[Version]:
    """The versions of a page that the mirror already serves a file of."""
    if not held:
        return set()
    return {v for f in page.files if f.filename in held and (v := file_version(f)) is not None}


def _of_release(f: File, released: datetime | None) -> bool:
    """Whether a file came with its version's release, and was not added to it afterwards."""
    at = uploaded(f)
    return at is not None and released is not None and at - released <= RELEASE


def uploaded(f: File) -> datetime | None:
    """When the index says the file arrived. None when it does not say, or not readably.

    Always in UTC, whatever zone the index wrote it in: every time worked out from this one
    is shown to a person as UTC, down to the day a wait ends on.
    """
    if not isinstance(f.upload_time, str):  # a page can put anything there, such as a number
        return None
    try:
        at = datetime.fromisoformat(f.upload_time)
    except ValueError:
        return None
    return at.astimezone(UTC) if at.tzinfo else at.replace(tzinfo=UTC)


@dataclass(frozen=True)
class WantPage:
    key: Key


@dataclass(frozen=True)
class WantInfo:
    key: Key
    filename: str


@dataclass
class Project:
    key: Key
    hard: SpecifierSet  # the configured minimum: for every target
    # What is configured, where it applies: a version must meet one of a target's limits.
    # Each limit has the versions it names, by `limits_on`. A target in `open` has patch
    # releases as well that nothing is configured for, and those take any version.
    limits: dict[Target, dict[SpecifierSet, frozenset[Version]]] = field(default_factory=dict)
    open: set[Target] = field(default_factory=set)
    extras: set[str] = field(default_factory=set)
    all_extras: bool = False
    named: bool = False
    why: str = ""
    page: Page | None = None
    missing: bool = False
    available: dict[Version, list[File]] = field(default_factory=dict)
    kept: dict[Version, list[File]] = field(default_factory=dict)
    specs: dict[SpecifierSet, str] = field(default_factory=dict)
    # The targets on which some requirement that was followed here asks for each of them.
    where: dict[SpecifierSet, frozenset[Target]] = field(default_factory=dict)
    floor: Version | None = None
    floor_why: str = ""
    provisional: bool = False  # the floor is only the newest release, nobody has stated a limit yet
    declared: set[str] = field(default_factory=set)
    requirements: dict[str, str] = field(
        default_factory=dict
    )  # requirement text -> file it came from
    # What `Walk._serves` found for each version, kept as it is the same for every requirement.
    serves: dict[Version, frozenset[Target]] = field(default_factory=dict)
    # Files left alone for now because they are inside the cool-down, by version, and the
    # versions let through it because they fix a vulnerability, with what they fix.
    cooling: dict[Version, list[File]] = field(default_factory=dict)
    fixes: dict[Version, str] = field(default_factory=dict)
    # When a version that has nothing through yet gets its first usable file. None when no
    # file of it has an upload time.
    opens: dict[Version, datetime | None] = field(default_factory=dict)


@lru_cache(None)
def _specifier(text: str) -> SpecifierSet | None:
    try:
        return SpecifierSet(text)
    except InvalidSpecifier:
        return None


def file_version(f: File) -> Version | None:
    try:
        return (
            parse_wheel_filename(f.filename)[1]
            if f.is_wheel
            else parse_sdist_filename(f.filename)[1]
        )
    except (InvalidWheelFilename, InvalidSdistFilename, InvalidVersion):
        return None


def wanted_on(r: Requirement, target: Target) -> bool:
    """Whether a requirement's marker, if it has one, applies to this target.

    The one rule for a configured requirement: planning limits a package by it on these
    targets only, and verification checks it on these targets only. It applies when it
    does on any patch release of the target's Python: see `Target.patches`.
    """
    return bool(together([r], target))


def clients(
    requirements: Iterable[Requirement], target: Target
) -> list[tuple[int, list[Requirement]]]:
    """The kinds of client a target has, told apart by which of these requirements, all
    for one package, apply to them: (the first patch release of that kind, the requirements).

    Clients on a target differ in the patch release of their Python, and a marker that
    compares python_full_version applies to some of them only. Each set of requirements
    that some patch release has applying is given once, in the order of the releases. One
    of the sets can be the empty one, for the releases to which none applies.
    """
    requirements = list(requirements)
    patches = {p for r in requirements if r.marker for p in target.patches(str(r.marker))}
    found: dict[tuple[int, ...], tuple[int, list[Requirement]]] = {}
    for patch in sorted(patches or {0}):
        environment = {**target.environment(patch), "extra": ""}
        applying = tuple(
            i
            for i, r in enumerate(requirements)
            if r.marker is None or r.marker.evaluate(environment)
        )
        if applying not in found:
            found[applying] = patch, [requirements[i] for i in applying]
    return list(found.values())


def together(
    requirements: Iterable[Requirement], target: Target
) -> list[tuple[int, list[Requirement]]]:
    """The requirements for one package that one client on a target has to meet at once,
    for each kind of client that has any to meet: `clients`, without those that have none.

    `lib==1` for releases before 3.13.2 and `lib==2` from then on are never asked of the
    same client, so holding them together would report a conflict that no client meets.
    The patch release given with each set is one on which exactly that set applies, and so
    one that a check of the set can be made on.
    """
    return [(patch, applying) for patch, applying in clients(requirements, target) if applying]


def held(r: Requirement, target: Target) -> frozenset[int]:
    """The patch releases of the target's Python on which a requirement applies.

    All of them or none, unless its marker goes by the full version of the Python.
    """
    marker = r.marker
    if marker is None:
        return EVERY

    def applies(patch: int) -> bool:
        return marker.evaluate({**target.environment(patch), "extra": ""})

    if not {"python_full_version", "implementation_version"} & set(re.findall(r"\w+", str(marker))):
        return EVERY if applies(0) else frozenset()  # every release is the same to it
    return frozenset(patch for patch in EVERY if applies(patch))


def combined(requirements: Iterable[Requirement]) -> SpecifierSet:
    """What several requirements for one package ask of it when all of them must hold."""
    limit = SpecifierSet()
    for r in requirements:
        limit &= r.specifier
    return limit


def pinned(spec: SpecifierSet) -> Version | None:
    """The one version a requirement names, for which a client reads a withdrawn file.

    PEP 592 lets a client do so for a requirement that pins one version, with `==` and no
    wildcard, or with `===`. uv does when that is the whole of the requirement: for
    `radio==1.0`, and not for `radio==1.0,>=0.5`, `radio==1.*` or `radio>=1.0,<=1.0`. It
    reads withdrawn files of that very version only: `radio==1.0` accepts 1.0+cu1 where
    that stands, and not where it is withdrawn.
    """
    specifiers = list(spec)
    if len(specifiers) != 1:
        return None
    (only,) = specifiers
    if only.operator not in ("==", "===") or only.version.endswith(".*"):
        return None
    try:
        return Version(only.version)
    except InvalidVersion:  # `===` can name what is not a version
        return None


def builds(upstreams: Iterable[Upstream], asking: str) -> list[tuple[str, ...]]:
    """The owning indexes a client of `asking` has beside the default one, in each way it can.

    This is `Walk.route` seen from the client. Two indexes that own some of the same names
    are alternatives, such as two CUDA builds: a client has one of them, and a requirement
    met on one build is sent to that build alone. Indexes that share no names are used
    together. The answer is every set of indexes, no two of which share a name, that no
    further index could join. Each holds `asking` when that is itself an owning index.
    """
    owners = sorted((u for u in upstreams if u.owns), key=lambda u: u.name)

    def together(a: Upstream, b: Upstream) -> bool:
        return not a.owns & b.owns

    def grow(
        chosen: list[Upstream], open_: list[Upstream], closed: list[Upstream]
    ) -> Iterator[tuple[str, ...]]:
        # `open_` can still join `chosen`. `closed` could too, but every set with one of
        # them has been given already, so a set they could join is not a new one.
        if not open_ and not closed:
            yield tuple(sorted(u.name for u in chosen))
            return
        # Every set that no index could join holds the pivot or one it cannot stand beside.
        # Starting from those alone leaves out the many orders in which indexes that share
        # nothing could be added, which would otherwise double the work with each index.
        pivot = max([*open_, *closed], key=lambda p: sum(together(p, o) for o in open_))
        for u in [o for o in open_ if o is pivot or not together(o, pivot)]:
            open_ = [o for o in open_ if o is not u]
            yield from grow(
                [*chosen, u],
                [o for o in open_ if together(o, u)],
                [c for c in closed if together(c, u)],
            )
            closed = [*closed, u]

    first = [u for u in owners if u.name == asking]
    rest = [u for u in owners if all(together(u, f) for f in first)]
    return sorted(grow(first, rest, []))


def limits_on(
    requirements: Iterable[Requirement], target: Target
) -> dict[SpecifierSet, frozenset[Version]]:
    """What the configured requirements for one package ask of it on one target.

    Those that apply to the same client must all hold for it, and `together` says which
    those are. Each such set comes to one limit here, and a version is open to the target
    when it meets any of them. Empty when no requirement applies. Planning keeps to these
    limits and verification checks the same sets, so the two cannot come to differ.

    With each limit come the versions that its requirements name, by `pinned`: a client
    with that limit reads a withdrawn file of those versions, and of no other.
    """
    limits: dict[SpecifierSet, frozenset[Version]] = {}
    for _, applying in together(requirements, target):
        names = frozenset(v for r in applying if (v := pinned(r.specifier)) is not None)
        limit = combined(applying)
        limits[limit] = limits.get(limit, frozenset()) | names
    return limits


def accepts(spec: SpecifierSet, version: Version) -> bool:
    """Whether some client takes this version for this specifier.

    Clients differ on `===`. pip compares what follows it with the version as text, as PEP
    440 has it, so `===1.0.0` is not 1.0. uv compares the two as versions, so there it is.
    The mirror serves both, so a version that either would take is one the specifier
    accepts. Planning and verification both ask here, and so cannot come to differ.
    """
    if spec.contains(version, prereleases=True):
        return True
    return any(s.operator == "===" for s in spec) and all(
        s.contains(version, prereleases=True) or (s.operator == "===" and _same(s.version, version))
        for s in spec
    )


def _same(text: str, version: Version) -> bool:
    try:
        return Version(text) == version
    except InvalidVersion:  # `===` can be followed by what is not a version
        return False


def has_lower_limit(spec: SpecifierSet) -> bool:
    return any(s.operator in (">=", ">", "==", "~=", "===") for s in spec)


EVERY = frozenset(range(LAST + 1))  # the patch releases of one Python version


@lru_cache(None)
def releases(bound: str, python: str) -> frozenset[int]:
    """The patch releases of this Python version, such as 3.13, that meet a `Requires-Python`.

    Every patch release is asked. A bound that cannot be read excludes nothing.
    """
    spec = _specifier(bound)
    if spec is None:
        return EVERY
    return frozenset(p for p in EVERY if spec.contains(f"{python}.{p}", prereleases=True))


def admits(bound: str, python: str) -> bool:
    """Whether some release of this Python version meets a `Requires-Python`.

    A file for 3.13.1 to 3.13.3 alone is one that a client on 3.13 can install, though
    neither the first release nor a late one can.
    """
    return bool(releases(bound, python))


def fits(f: File, targets: list[Target]) -> frozenset[Target]:
    """The targets that could install this file, on some patch release of their Python."""
    able = [t for t in targets if not f.requires_python or admits(f.requires_python, t.python)]
    if not f.is_wheel:
        return frozenset(able)
    tags = parse_wheel_filename(f.filename)[3]
    return frozenset(t for t in able if not t.tags.isdisjoint(tags))


def select(page: Page, targets: list[Target], sdists: str) -> dict[Version, list[File]]:
    """Files worth having, by version.

    `sdists` is "always", "never" or "missing": keep a source archive only when some target
    that could use the version has no wheel for it. That is asked of each patch release of
    the target's Python, by `_left`: a wheel that only some of them can install is no wheel
    for the others.

    A withdrawn wheel is no wheel in that sense. A client reads it only for a requirement
    that names its very version, so for every other requirement the target is left with
    the source archive, and that is kept. The withdrawn wheel is kept too, for the
    requirement that does name the version. A source archive that is itself withdrawn
    serves that requirement alone, and so is only needed where there is no wheel at all.
    """
    groups: dict[Version, list[tuple[File, frozenset[Target]]]] = {}
    for f in page.files:
        version = file_version(f)
        if version is not None and (match := fits(f, targets)):
            groups.setdefault(version, []).append((f, match))
    out = {}
    for version, files in groups.items():
        wheels = [(f, m) for f, m in files if f.is_wheel]
        standing = [(f, m) for f, m in wheels if not f.yanked]
        keep = [
            f
            for f, m in files
            if f.is_wheel
            or sdists == "always"
            or (sdists == "missing" and _left(f, m, wheels if f.yanked else standing))
        ]
        if keep:
            out[version] = sorted(keep, key=lambda f: f.filename)
    return dict(sorted(out.items()))


def _left(
    archive: File, match: frozenset[Target], wheels: list[tuple[File, frozenset[Target]]]
) -> bool:
    """Whether some client that could use this source archive has none of these wheels.

    A client is a target on one patch release of its Python. A wheel for 3.13.1 to 3.13.3
    leaves 3.13.0 and 3.13.4 to the archive, where the archive is for those as well.
    """
    for t in match:
        left = releases(archive.requires_python or "", t.python)
        for f, fitting in wheels:
            if t in fitting:
                left -= releases(f.requires_python or "", t.python)
        if left:
            return True
    return False


class Walk:
    def __init__(
        self,
        targets: list[Target],
        upstreams: list[Upstream],
        *,
        sdists: str = "missing",
        build_tools: bool = True,
        minimums: dict[str, str] | None = None,
        skip_extras: frozenset[str] = frozenset(),
        cooldown: Cooldown | None = None,
        now: datetime | None = None,
    ) -> None:
        self.cooldown = cooldown or Cooldown()
        self.now = now or datetime.now(UTC)  # one moment for the whole walk
        self.targets, self.sdists, self.build_tools, self.skip_extras = (
            targets,
            sdists,
            build_tools,
            skip_extras,
        )
        self.upstreams = {u.name: u for u in upstreams}
        plain = [u.name for u in upstreams if not u.owns]
        if len(plain) != 1:
            raise ValueError(
                "exactly one upstream must have no `owns` list: "
                "it serves every name the others do not"
            )
        self.default = plain[0]
        self.owners: dict[str, list[str]] = {}
        for u in upstreams:
            for name in u.owns:
                self.owners.setdefault(name, []).append(u.name)
        self.minimums: dict[str, SpecifierSet] = {
            canonicalize_name(n): SpecifierSet(f">={v}") for n, v in (minimums or {}).items()
        }
        self.projects: dict[Key, Project] = {}
        self.unmet: dict[tuple[Key, str], str] = {}
        # (project, requirement, who asks and why it waits) where a configured requirement
        # is only waiting for the cool-down, on all of its targets or on some: see `_stall`.
        self.stalled: list[tuple[Key, str, str]] = []
        self.incomplete: list[tuple[Key, str]] = []
        self.unreadable: list[tuple[Key, str, str]] = []
        self.invalid: dict[str, str] = {}
        self.idle: list[tuple[str, str]] = []  # (upstream, requirement) that no target wants
        self._queue: deque[WantPage | WantInfo] = deque()
        self._unanswered = 0
        self._open_ended: list[tuple[Project, SpecifierSet]] = []
        self._files: dict[tuple[Key, str], File] = {}
        # Each requirement as read, once, with `_extras_named` of its marker. Then whether
        # it applies, for each set of the extras in play that can decide that.
        self._read: dict[str, tuple[Requirement | None, frozenset[str] | None]] = {}
        self._relevant_memo: dict[tuple[str, frozenset[str]], frozenset[Target]] = {}
        self._everywhere = frozenset(targets)
        # The marker environments of each target, on its first and on a late patch release.
        # Targets that are the same to a marker share theirs, so that each is asked once.
        shared: dict[tuple[tuple[str, str], ...], dict[str, str]] = {}
        self._envs = {
            t: [
                shared.setdefault(tuple(sorted(env.items())), env)
                for env in map(t.environment, (0, LAST))
            ]
            for t in targets
        }

        named: dict[Key, list[Requirement]] = {}
        for u in upstreams:  # every configured limit is known before anything is followed
            for text in u.packages:
                r = Requirement(text)
                name = canonicalize_name(r.name)
                if self.route(name, u.name) != [u.name]:
                    raise ValueError(
                        f"{name} is listed under {u.name} "
                        f"but served by {', '.join(self.route(name, u.name))}"
                    )
                if not any(wanted_on(r, t) for t in targets):
                    self.idle.append((u.name, text))  # Windows-only, say, with Linux alone
                    continue
                named.setdefault(Key(u.name, name), []).append(r)
        for key, requirements in named.items():
            p = self._project(key, "named in the configuration")
            p.all_extras = p.named = True
            for t in targets:
                if limits := limits_on(requirements, t):
                    p.limits[t] = limits
                    if any(not applying for _, applying in clients(requirements, t)):
                        p.open.add(t)

    # -------------------------------------------------------------- the caller's side
    def questions(self) -> Iterator[WantPage | WantInfo]:
        """What needs to be known next.

        Ends when nothing more can be asked until an answer is fed in, or at all.
        """
        while self._queue or (not self._unanswered and self._settle()):
            self._unanswered += 1
            yield self._queue.popleft()

    def file(self, q: WantInfo) -> File:
        return self._files[q.key, q.filename]

    def feed_page(
        self,
        key: Key,
        page: Page | None,
        held: Collection[str] = (),
        fixes: Mapping[Version, str] | None = None,
        begun: Collection[Version] = (),
    ) -> None:
        """`held` names the files the mirror already serves, and `fixes` the versions that
        `security_fixes` found. Neither waits for the cool-down. `begun` is as there."""
        self._unanswered -= 1
        p = self.projects[key]
        if page is None:
            p.missing = True
            return
        p.page = page
        p.fixes = dict(fixes or {})
        # The page as it would be with the newest files not there yet. Choosing among what
        # is left, and not leaving files out of a choice made among all, lets a source
        # archive stand in for a wheel that is still too new.
        everything, released = page, _released(page)
        begun = {*begun, *_begun(page, held)}
        waits = {
            f.filename
            for f in page.files
            if self._too_new(key, f, held)
            and not (
                (version := file_version(f)) in p.fixes
                and version not in begun
                and _of_release(f, released[version])
            )
        }
        if waits:
            for version, files in self._open(p, page).items():
                if new := [f for f in files if f.filename in waits]:
                    p.cooling[version] = new
            ready = [f for f in page.files if f.filename not in waits]
            page = Page(page.name, ready, page.status)
        for version, files in self._open(p, page).items():
            p.available[version] = files
        # Everything the targets could use were nothing waiting, to tell when a wait ends.
        unopened = p.cooling.keys() - p.available.keys()
        usable = self._open(p, everything, every=True) if waits and (unopened or p.limits) else {}
        for version in unopened:
            p.opens[version] = self._opens(key, usable.get(version, []), held)
        if p.named and p.available:
            # From the oldest version the configuration asks for. A version that is only
            # there for a target, or for the patch releases, that no line applies to is not
            # where to start: it is left to whatever requirement comes for it, which lowers
            # the start like any other. Otherwise one line with a marker would bring a
            # package's whole history. That holds all the more when nothing meets the
            # line, or what does is still waiting: then there is no start yet, and nothing
            # is kept until something asks.
            asked_for = (
                v
                for v in p.available
                if any(accepts(limit, v) for limits in p.limits.values() for limit in limits)
            )
            if (start := next(asked_for, None)) is not None:
                self._keep_from(p, start, "the configuration")
        # What the configuration asks for and no version meets is said, and the rest goes on.
        # That is a PyTorch build that has no torchaudio yet, or two requirements that apply
        # to the same target and contradict each other.
        asked: dict[str, tuple[list[Target], set[Version]]] = {}
        for t, limits in p.limits.items():
            for limit, names in limits.items():
                wanting, named = asked.setdefault(str(limit & p.hard), ([], set()))
                wanting.append(t)
                named.update(names)
        for text, (wanting, named) in asked.items():
            limit = SpecifierSet(text)
            # A withdrawn file serves the requirement that names its version, and no other.
            served = {
                t
                for v, files in p.available.items()
                if accepts(limit, v)
                for f in files
                if not f.yanked or v in named
                for t in fits(f, wanting)
            }
            behind = [t for t in wanting if t not in served]
            waiting = self._stall(p, limit, named, behind, usable, waits, held) if waits else False
            if not waiting and not any(accepts(limit, v) for v in p.available):
                self.unmet[key, text] = self._configured(wanting)
        for spec in list(p.specs):
            self._consider(p, spec)

    def _configured(self, targets: list[Target]) -> str:
        """Who asks, for a requirement of the configuration that applies on these targets."""
        everywhere = len(targets) == len(self.targets)
        return "the configuration" + ("" if everywhere else f" for {', '.join(map(str, targets))}")

    def _stall(
        self,
        p: Project,
        limit: SpecifierSet,
        named: Collection[Version],
        behind: list[Target],
        usable: dict[Version, list[File]],
        waits: Collection[str],
        held: Collection[str],
    ) -> bool:
        """Note the targets a configured requirement is not met on yet because every file
        they could install is inside the cool-down. Says whether there are any.

        Each target is looked at by itself. A release rarely arrives whole: the wheel for
        the newest Python can come weeks after the rest, and the version is then mirrored
        for the targets that have a file while a client on another finds nothing. Even a
        release that is waiting as a whole is through on a different day for each target
        when its wheels were uploaded days apart. So each target is said with the first of
        the waiting versions to get a file it can install, and the day that is. A source
        archive counts, as it stands in from the day it is through. A withdrawn file
        counts only where the requirement names its version, as it does for `served`.

        A target for which nothing is waiting either is not said here. No wait brings it
        anything, which is for `unavailable` to say.
        """
        late: dict[tuple[Version, datetime | None], list[Target]] = {}
        for t in behind:
            opens = {}
            for version, files in usable.items():
                mine = [
                    f
                    for f in files
                    if f.filename in waits and (not f.yanked or version in named) and fits(f, [t])
                ]
                if mine and accepts(limit, version):
                    opens[version] = self._opens(p.key, mine, held)
            if opens:
                first = min(opens, key=lambda v: (opens[v] is None, opens[v], v))
                late.setdefault((first, opens[first]), []).append(t)
        for (version, due), targets in late.items():
            why = f"{self._configured(targets)}. {version} would do, and is inside its cool-down"
            why += f" until {due:%Y-%m-%d}" if due else ", with no upload time to go by"
            self.stalled.append((p.key, str(limit), why))
        return bool(late)

    def feed_info(self, key: Key, filename: str, info: Info) -> None:
        self._unanswered -= 1
        p = self.projects[key]
        f = self._files[key, filename]
        if f.is_wheel and not f.requires_python and info.requires_python:
            f.requires_python = info.requires_python  # PyTorch's pages leave it out
            self._learned(p, f)
        new = {canonicalize_name(e) for e in info.extras} - p.declared - self.skip_extras
        p.declared |= new
        if not info.complete:
            self.incomplete.append((key, filename))
        fresh = [r for r in info.requires if r not in p.requirements]
        for text in fresh:
            p.requirements[text] = filename
        # a newly declared extra can switch on requirements already seen
        for text in list(p.requirements) if new and p.all_extras else fresh:
            self._follow(p, text)
        if self.build_tools:
            for text in info.build:
                r, on = self._relevant(text, frozenset())
                if r is not None and on:
                    self._reach(key, r, f"{filename} (to build)", on)

    def feed_unreadable(self, key: Key, filename: str, reason: str) -> None:
        self._unanswered -= 1
        self.unreadable.append((key, filename, reason))

    def security_fixes(
        self, key: Key, page: Page, held: Collection[str] = (), begun: Collection[Version] = ()
    ) -> Generator[Version, list[Advisory], dict[Version, str]]:
        """The versions inside the cool-down that fix a published vulnerability.

        Yields a version and expects the advisories against it to be sent back. Returns
        the versions that need not wait, each with what it fixes.

        A version passes when the newest version before it that is not waiting has a
        vulnerability which this very version is named as the fix for. Nothing else about
        it is taken on trust: a release that only follows a fix waits like any other, and
        so does one whose advisory has not been published yet. Versions are taken oldest
        first, so one that passes is then what the next is measured against.

        What passes is the release as it was made: the files uploaded within `RELEASE` of
        the version's first. A file added to the version later waits like any new file, or
        an advisory from years ago would vouch for whatever is uploaded under its version
        today. So a version is only asked about while a file of its release is waiting.

        It also passes once only. When the mirror serves any file of a version, what it
        took then is the release as far as this mirror goes, and whatever is added to the
        version afterwards waits, even inside those first hours. `begun` names the versions
        the mirror serves a file of, whether or not the page still lists that file: were
        it left to the page, taking every file of a version down would make the version
        look new, and the next file put under it would pass as its release.

        Pre-releases stay out of it on both sides. An advisory against 6.1a1 that ends
        with 6.1 would otherwise let the whole new 6.1 through, when the fix that people
        on 6.0 are waiting for is the next 6.0 release.
        """
        p, released = self.projects[key], _released(page)
        begun = {*begun, *_begun(page, held)}
        # Every usable file counts here, before a source archive is weighed against the
        # wheels: one that came with the release passes while a wheel added later waits.
        waiting = sorted(
            version
            for version, files in self._open(p, page, every=True).items()
            if not version.is_prerelease
            and version not in begun
            and any(
                self._too_new(key, f, held) and _of_release(f, released[version]) for f in files
            )
        )
        settled = {
            version
            for f in page.files
            if (version := file_version(f)) is not None
            and not version.is_prerelease
            and not self._too_new(key, f, held)
        }
        answers: dict[Version, list[Advisory]] = {}
        fixes: dict[Version, str] = {}
        for version in waiting:
            before = max((v for v in settled if v < version), default=None)
            if before is None:  # a first release has nothing before it to fix
                continue
            if before not in answers:
                answers[before] = yield before
            names = sorted({a.name for a in answers[before] if version in a.fixed_in})
            if names:
                fixes[version] = f"{', '.join(names)} in {before}"
                settled.add(version)
        return fixes

    # -------------------------------------------------------------- rules
    def _too_new(self, key: Key, f: File, held: Collection[str]) -> bool:
        """Whether a file is still inside its cool-down.

        A file whose index gives no upload time cannot be shown to be old enough, so it
        waits, as it does for uv's `exclude-newer`. What the mirror serves already has
        been let through once and stays.
        """
        wait = self.cooldown.wait(key)
        if not wait or f.filename in held:
            return False
        at = uploaded(f)
        return at is None or at > self.now - wait

    def due(self, key: Key, files: list[File]) -> datetime | None:
        """When the last of these files is through its cool-down. None when one has no date."""
        times = [uploaded(f) for f in files]
        if not times or None in times:
            return None
        return max(t for t in times if t is not None) + self.cooldown.wait(key)

    def _opens(self, key: Key, usable: list[File], held: Collection[str]) -> datetime | None:
        """When a version first has a file the cool-down lets by, given all its usable files.

        That can be well before all of it is through: a source archive uploaded days
        before the wheels stands in for them from the day it passes.
        """
        wait = self.cooldown.wait(key)
        times = [
            at + wait
            for f in usable
            if self._too_new(key, f, held) and (at := uploaded(f)) is not None
        ]
        return min(times, default=None)

    def _open(self, p: Project, page: Page, every: bool = False) -> dict[Version, list[File]]:
        """The files of a page that the targets can use and the configuration leaves open.

        With `every`, a source archive is among them even where wheels make it unneeded,
        unless source archives are never mirrored.
        """
        sdists = "always" if every and self.sdists != "never" else self.sdists
        out = {}
        for version, files in select(page, self.targets, sdists).items():
            if accepts(p.hard, version) and (allowed := self._allowed(p, version, files)):
                out[version] = allowed
        return out

    def _allowed(self, p: Project, version: Version, files: list[File]) -> list[File]:
        """The files of a version that the configuration leaves open to some target.

        A target the configuration says nothing about for this package is open to any
        version, and so is one with patch releases that it says nothing about.
        """
        free = self._free(p, version)
        if len(free) == len(self.targets):
            return files
        return [f for f in files if fits(f, free)] if free else []

    def _free(self, p: Project, version: Version) -> list[Target]:
        """The targets that the configuration leaves this version open to."""
        return [
            t
            for t in self.targets
            if t not in p.limits
            or t in p.open
            or any(accepts(limit, version) for limit in p.limits[t])
        ]

    def route(self, name: str, asking: str) -> list[str]:
        owners = self.owners.get(name)
        if owners is None:
            return [self.default]
        return [asking] if asking in owners else owners

    def serves(self, upstream: str, name: str) -> bool:
        """Whether this index is one a name may be served from: `route`, asked the other way."""
        owners = self.owners.get(name)
        return upstream == self.default if owners is None else upstream in owners

    def _project(self, key: Key, why: str) -> Project:
        if key not in self.projects:
            self.projects[key] = Project(key, self.minimums.get(key.name, SpecifierSet()), why=why)
            self._queue.append(WantPage(key))
        return self.projects[key]

    def _reach(self, source: Key, r: Requirement, why: str, on: frozenset[Target]) -> None:
        """Follow a requirement to the package it names. `on` is the targets it applies to."""
        name = canonicalize_name(r.name)
        for upstream in self.route(name, source.upstream):
            p = self._project(Key(upstream, name), why)
            extras = {canonicalize_name(e) for e in r.extras}
            if not extras <= p.extras:
                p.extras |= extras
                for text in list(p.requirements):
                    self._follow(p, text)
            self._require(p, r.specifier, why, on)

    def _require(self, p: Project, spec: SpecifierSet, why: str, on: frozenset[Target]) -> None:
        before = p.where.get(spec, frozenset())
        p.where[spec] = before | on
        if spec not in p.specs:
            p.specs[spec] = why
            if p.page is not None:
                self._consider(p, spec)
        elif not on <= before and p.page is not None and self._left_open(p):
            self._consider(p, spec)  # asked on a target more, which may be one left open

    def _consider(self, p: Project, spec: SpecifierSet) -> None:
        if has_lower_limit(spec):
            self._lower(p, spec)
        else:
            self._open_ended.append((p, spec))

    def _settle(self) -> bool:
        """Everything with a lower limit is dealt with, so turn to the open-ended requirements."""
        waiting = sorted(self._open_ended, key=lambda w: (str(w[0].key), str(w[1])))
        for p, _ in waiting:
            if not p.kept and p.available:
                usable = [
                    v
                    for v, fs in p.available.items()
                    if not v.is_prerelease and any(f.is_wheel for f in fs)
                ]
                self._keep_from(p, (usable or list(p.available))[-1], p.why)
                p.provisional = True
        if self._queue:
            return True
        self._open_ended = []
        for p, spec in waiting:
            if p.provisional or not any(accepts(spec, v) for v in p.kept):
                self._lower(p, spec)
            elif (low := self._short(p, spec)) is not None:
                self._keep_from(p, low, p.specs[spec])
        return bool(self._queue)

    def _short(self, p: Project, spec: SpecifierSet) -> Version | None:
        """Where to keep the package from, when what is kept meets a requirement and still
        leaves a target without a file. None when it leaves none.

        A requirement that has no lower limit settles for the versions others need, and one
        that has a limit starts at the oldest wheel it accepts. A version is no use to a
        target that cannot install any file of it, though, and who asks may be on just
        that target: the package is kept from 2 for Python 3.12, 2 has a wheel for 3.12
        alone, and what asks for it now is only installed on 3.13. So each target is to
        find a file among the versions the requirement accepts, where there is one to be
        found, and the package is kept from as far back as that takes and no further.

        Which targets the requirement comes from is not known, so this is every target. A
        file counts for a target the configuration leaves its version open to, when some
        patch release of the target's Python can install it. A withdrawn file does not
        count: only a requirement that names its version reads it, and that one has the
        version kept as it is. Nor does a pre-release, for a requirement that would not
        take one while there is a final release to choose.

        On a target that the configuration leaves open for a package it names, all of
        that is not enough, and the requirement brings every version it accepts there:
        see `_left_open`.
        """
        accepted = [v for v in p.available if accepts(spec, v)]
        # Where the configuration leaves a target open: the oldest version there is for it.
        anywhere = self._left_open(p) & p.where.get(spec, frozenset())
        first = next((v for v in accepted if self._serves(p, v) & anywhere), None)
        if first is not None and first not in p.kept:
            return first  # and with it everything after, which is all that the rest could ask
        if not spec.prereleases:
            accepted = [v for v in accepted if not v.is_prerelease] or accepted
        served = frozenset[Target]().union(*(self._serves(p, v) for v in accepted if v in p.kept))
        low = None
        for version in reversed(accepted):  # newest first, and what is not kept is all older
            if len(served) == len(self.targets):
                break
            if version not in p.kept and (more := self._serves(p, version) - served):
                served, low = served | more, version
        return low

    def _serves(self, p: Project, version: Version) -> frozenset[Target]:
        """The targets that find a file of this version, for a requirement that does not
        name the version: see `_short`."""
        if version not in p.serves:
            free = self._free(p, version)
            p.serves[version] = frozenset(
                t for f in p.available[version] if not f.yanked for t in fits(f, free)
            )
        return p.serves[version]

    def _learned(self, p: Project, f: File) -> None:
        """A wheel's Requires-Python has only now become known, from the wheel itself.

        Until then it was taken for a file that every release of a Python can install.
        Where that was counted for a requirement and is not so, each requirement for the
        package is looked at again, as `_short` may now find a target left without a
        file. So what is kept does not depend on what was read first.
        """
        version = file_version(f)
        before = p.serves.pop(version, None) if version is not None else None
        if version is not None and before is not None and before != self._serves(p, version):
            for spec in list(p.specs):
                self._consider(p, spec)

    def _left_open(self, p: Project) -> frozenset[Target]:
        """The targets that the configuration leaves open for a package it names, on all
        patch releases of their Python or on some.

        Such a package was once mirrored from its first release, so whatever asked for it
        on such a target had every version to choose from. It now starts where the
        configuration does, and an older version comes back only for a requirement that is
        asked there. That requirement brings every version it accepts that the target can
        install, and not just enough for the target to have a file, because which of them
        a client takes is not for this requirement alone to say. It can come with `lib<3`
        from one package and `lib!=2` from another, or with a package that the newer
        versions of `lib` cannot be installed beside, and the version it ends up with is
        then older than any that one requirement would have kept. To tell which, the walk
        would have to resolve as the client does. So it keeps what the client had before.

        Everywhere else the versions come from requirements that state a limit, as they
        always did, and nothing is lost by going no further than a target needs.
        """
        if not p.named:
            return frozenset()
        return frozenset(t for t in self.targets if t not in p.limits or t in p.open)

    def _lower(self, p: Project, spec: SpecifierSet) -> None:
        """Bring the package's lowest version down to the oldest one this requirement accepts.

        That is the oldest with a wheel, where there is one. A release before it, which
        would have to be compiled, is passed over unless it has the only file for a target:
        `_short` says so, as it does for a requirement that has no lower limit.
        """
        accepted = [v for v in p.available if accepts(spec, v)]
        if not accepted:
            self.unmet[p.key, str(spec)] = p.specs[spec]
            return
        self._keep_from(
            p,
            next((v for v in accepted if any(f.is_wheel for f in p.available[v])), accepted[0]),
            p.specs[spec],
        )
        if (low := self._short(p, spec)) is not None:
            self._keep_from(p, low, p.specs[spec])

    def _keep_from(self, p: Project, low: Version, why: str) -> None:
        p.provisional = False
        if p.floor is not None and p.floor <= low:
            return
        p.floor, p.floor_why = low, why
        for version, files in p.available.items():
            if version < low or version in p.kept:
                continue
            p.kept[version] = files
            for f in files:
                self._files[p.key, f.filename] = f
                self._queue.append(WantInfo(p.key, f.filename))

    def _follow(self, p: Project, text: str) -> None:
        extras = frozenset(p.declared | p.extras if p.all_extras else p.extras)
        r, on = self._relevant(text, extras)
        if r is not None and on:
            self._reach(p.key, r, p.requirements[text], on)

    def _relevant(
        self, text: str, extras: frozenset[str]
    ) -> tuple[Requirement | None, frozenset[Target]]:
        """The requirement, and the targets it applies on with none or one of these extras.

        It applies on a target when it does on any patch release of its Python that the
        marker could tell from the others: see `Target.patches`. No requirement when the
        text cannot be read as one.
        """
        if text not in self._read:
            try:
                read = Requirement(text)
                self._read[text] = (
                    read,
                    _extras_named(str(read.marker)) if read.marker else frozenset(),
                )
            except InvalidRequirement as e:
                self.invalid[text] = str(e).splitlines()[0]
                self._read[text] = None, frozenset()
        r, named = self._read[text]
        if r is None or r.marker is None:
            return r, self._everywhere
        # Only the extras that can change the answer are part of what is remembered, so
        # that an extra asked for later is tried, and one that cannot matter is not.
        memo = (text, extras if named is None else extras & named)
        if memo not in self._relevant_memo:
            marker, said = r.marker, dict[int, bool]()  # each environment is asked once

            def applies(env: dict[str, str]) -> bool:
                if id(env) not in said:
                    said[id(env)] = any(
                        marker.evaluate({**env, "extra": x}) for x in ("", *memo[1])
                    )
                return said[id(env)]

            envs = self._envs
            if PATCH.search(str(marker)):
                envs = {
                    t: [t.environment(patch) for patch in t.patches(str(marker))]
                    for t in self.targets
                }
            self._relevant_memo[memo] = frozenset(t for t in envs if any(map(applies, envs[t])))
        return r, self._relevant_memo[memo]

    # -------------------------------------------------------------- results
    def unavailable(self) -> dict[str, dict[str, list[str]]]:
        """Configured requirements the upstream itself cannot serve, by upstream and target.

        {upstream: {requirement as written: [target, ...]}}. A target is listed when no version
        the requirement accepts has a file that target could install. This goes by everything
        the upstream page offers: a version shut out by a configured limit is not upstream's
        doing, and must not be excused as such.

        The file has to be one for a patch release of the Python that the requirement
        applies to. A wheel for 3.13.4 onwards is nothing for a requirement on 3.13.2, and
        verification does not count it either: see `verify._release`.
        """
        out: dict[str, dict[str, list[str]]] = {name: {} for name in self.upstreams}
        for u in self.upstreams.values():
            for text in u.packages:
                r = Requirement(text)
                p = self.projects.get(Key(u.name, canonicalize_name(r.name)))
                on = {t: held(r, t) for t in self.targets if wanted_on(r, t)}
                served: set[Target] = set()
                offered = select(p.page, self.targets, self.sdists) if p and p.page else {}
                for version, files in offered.items():
                    if accepts(r.specifier, version):
                        for f in files:
                            served |= {
                                t
                                for t in fits(f, list(on))
                                if releases(f.requires_python or "", t.python) & on[t]
                            }
                lacking = [str(t) for t in on if t not in served]
                if lacking:
                    out[u.name][text] = lacking
        return out

    def gaps(self) -> list[tuple[Key, str, str]]:
        """Requirements of mirrored versions that nothing in the mirror satisfies.

        Where a version that is only waiting for its cool-down would do, that is said, as
        such a gap closes by itself. For a configured requirement it is said target by
        target, as each can be through on a day of its own: see `_stall`.
        """
        out = []
        for (key, spec), text in self.unmet.items():
            p, why = self.projects[key], text
            wanted = _specifier(spec)
            later = [v for v in sorted(p.cooling) if wanted is not None and accepts(wanted, v)]
            if later:
                # the first of them to have a file through, and when that is
                first = min(later, key=lambda v: (p.opens.get(v) is None, p.opens.get(v), v))
                due = p.opens.get(first)
                why += f". {first} would do, and is inside its cool-down" + (
                    f" until {due:%Y-%m-%d}" if due else ", with no upload time to go by"
                )
            out.append((key, spec, why))
        missing = [(p.key, "", p.why) for p in self.projects.values() if p.missing]
        return out + self.stalled + missing
