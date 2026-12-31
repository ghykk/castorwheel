# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Lock real projects with uv from upstream and from a mirror, and measure how far the locks agree.

    uv run python parity/parity.py --out parity-results

For each project in projects.toml this plans and publishes a mirror of what the project
requires, has uv lock the project from upstream and from that mirror, and compares the two
locks. Differences are reported and are never an error.

Both sides see the same upstream. Every index page is fetched once a run and kept: the planner
reads that copy, and so does the uv that locks from upstream. A release that comes out while
this runs is on both sides or on neither, so it cannot look like a fault of the mirror.

The mirror is made by castorwheel's own planning and publishing, with real pages and real
metadata. Only the wheels and source archives are left out, as locking hardly reads them: the
few times uv asks for one, it is sent to where upstream keeps it.
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import tomllib
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from castorwheel import pages
from castorwheel.config import Config
from castorwheel.net import Net, Reply
from castorwheel.pages import File
from castorwheel.sync import Mirror, Report
from castorwheel.targets import build
from castorwheel.walk import Key, Upstream, accepts, file_version, uploaded

HERE = Path(__file__).parent
JSON = "application/vnd.pypi.simple.v1+json"
PYPI = "https://pypi.org/simple/"
# Versions from before the window that a package keeps, so that one with no recent release is there.
OLDER = 3
MARKERS = {
    "win_amd64": "sys_platform == 'win32' and platform_machine == 'AMD64'",
    "x86_64": "sys_platform == 'linux' and platform_machine == 'x86_64'",
    "aarch64": "sys_platform == 'linux' and platform_machine == 'aarch64'",
}


# ------------------------------------------------------------------ the projects
@dataclass(frozen=True)
class Index:
    """An index a project uses beside PyPI, and the packages it takes from there."""

    name: str
    url: str
    owns: tuple[str, ...]


@dataclass(frozen=True)
class Project:
    name: str
    release: str  # the released version its requirements were taken from
    why: str
    python: str
    platforms: tuple[str, ...]
    requires: tuple[str, ...]
    indexes: tuple[Index, ...] = ()


def projects(path: Path) -> list[Project]:
    data = tomllib.loads(path.read_text("utf-8"))
    out = []
    for name, p in data["project"].items():
        indexes = tuple(
            Index(n, i["url"], tuple(map(canonicalize_name, i["owns"])))
            for n, i in p.get("index", {}).items()
        )
        out.append(
            Project(
                name,
                p["release"],
                p["why"],
                p.get("python", data["python"]),
                tuple(p.get("platforms", data["platforms"])),
                tuple(p["requires"]),
                indexes,
            )
        )
    return out


# ------------------------------------------------------------------ one view of upstream
def recent(files: list[File], since: datetime, pins: Collection[SpecifierSet] = ()) -> list[File]:
    """The files of the versions released since then, of the last few from before, and of those
    that a project pins.

    Following every release a package ever had, and what each of those needed, takes hours.
    Both sides are shown the same shortened history, so what is compared stays comparable.
    """
    first: dict[Version, datetime | None] = {}
    for f in files:
        if (version := file_version(f)) is not None:
            at, known = uploaded(f), first.get(version)
            first[version] = at if known is None or (at is not None and at < known) else known
    old = sorted(v for v, at in first.items() if at is not None and at < since)
    dropped = {v for v in old[:-OLDER] if not any(accepts(pin, v) for pin in pins)}
    return [f for f in files if (v := file_version(f)) is not None and v not in dropped]


def entry(f: File) -> dict[str, Any]:
    """A file as an index page gives it. What upstream did not say is left out, not made up."""
    said = {
        "size": f.size,
        "requires-python": f.requires_python,
        "upload-time": f.upload_time,
    }
    return {
        "filename": f.filename,
        "url": f.url,
        "hashes": f.hashes,
        "yanked": f.yanked,
        "core-metadata": f.metadata,
        **{key: value for key, value in said.items() if value is not None},
    }


class Snapshot(Net):
    """The network, with every index page fetched once and then the same for the whole run."""

    since: datetime | None = None
    pins: Mapping[str, Collection[SpecifierSet]] = {}  # what to have however old it is

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pages: dict[str, asyncio.Task[Reply]] = {}

    async def page(self, url: str, accept: str) -> Reply:
        if url not in self._pages:
            self._pages[url] = asyncio.create_task(self._fixed(url, accept))
        return await asyncio.shield(self._pages[url])

    async def _fixed(self, url: str, accept: str) -> Reply:
        reply = await super().page(url, accept)
        if reply.status != 200:
            return reply
        name = url.rstrip("/").rsplit("/", 1)[-1]
        page = pages.parse(reply.body, reply.content_type, reply.url, name)
        files = page.files
        if self.since:
            files = recent(files, self.since, self.pins.get(page.name, ()))
        versions = {v for f in files if (v := file_version(f)) is not None}
        data: dict[str, Any] = {
            "meta": {"api-version": pages.API_VERSION},
            "name": page.name,
            "versions": [str(v) for v in sorted(versions)],
            "files": [entry(f) for f in files],
        }
        if page.status:
            data["project-status"] = page.status
        return Reply(200, JSON, reply.url, json.dumps(data).encode())


# ------------------------------------------------------------------ a mirror without the files
class Hollow(Mirror):
    """A mirror made as a sync makes it, except that no wheel or source archive is stored."""

    def __init__(self, config: Config, net: Net) -> None:
        super().__init__(config, net)
        self.origin: dict[str, str] = {}  # path below the mirror's root -> address upstream
        # Of a package it is told to carry, a mirror takes every extra. Here only those the
        # project asks for: the rest can bring in half of PyPI, and with it, by chance, what
        # was missed for the project itself.
        for u in config.upstreams:
            for text in u.packages:
                r = Requirement(text)
                if p := self.walk.projects.get(Key(u.name, canonicalize_name(r.name))):
                    p.all_extras = False
                    p.extras |= {canonicalize_name(e) for e in r.extras}

    async def _place(self, key: Key, f: File, report: Report) -> None:
        if not (sha := f.hashes.get("sha256")):  # its address in the mirror is its hash
            await super()._place(key, f, report)
            return
        # A sync knows the size from the file it fetched. PyTorch's pages do not say it.
        f.size = f.size or await self.net.size(f.url, sha)
        if f.is_wheel:
            data = await self._wheel_metadata(key, f)  # planning has read it, so from the cache
            f.metadata = await asyncio.to_thread(
                self.stores[key.upstream].put_metadata, sha, f.filename, data
            )
        else:
            f.metadata = False
        self.origin[f"{key.upstream}/files/{sha[:2]}/{sha}/{f.filename}"] = f.url


def pins(listed: list[Project]) -> dict[str, set[SpecifierSet]]:
    """What projects ask for by exact version, such as `out==0.80`.

    The specifier and not its version: `==1.0` also takes 1.0+cpu, and `==1.0+cpu` that alone.
    """
    found: dict[str, set[SpecifierSet]] = defaultdict(set)
    for r in (Requirement(text) for p in listed for text in p.requires):
        if any(s.operator in ("==", "===") and not s.version.endswith(".*") for s in r.specifier):
            found[canonicalize_name(r.name)].add(r.specifier)
    return found


def configuration(project: Project, where: Path, cache: Path) -> Config:
    """The configuration someone would write to mirror this project: its requirements, as is."""
    owner = {name: i.name for i in project.indexes for name in i.owns}
    lines: dict[str, list[str]] = defaultdict(list)
    for text in project.requires:
        lines[owner.get(canonicalize_name(Requirement(text).name), "pypi")].append(text)
    return Config(
        where / "mirror",
        cache,
        build([project.python], list(project.platforms)),
        [
            Upstream("pypi", PYPI, tuple(lines["pypi"])),
            *(
                Upstream(i.name, i.url, tuple(lines[i.name]), frozenset(i.owns))
                for i in project.indexes
            ),
        ],
    )


# ------------------------------------------------------------------ serving both to uv
class Server:
    """Both sides over HTTP: /upstream/<project>/<index>/simple/ and /mirror/<project>/..."""

    def __init__(self, net: Snapshot, loop: asyncio.AbstractEventLoop) -> None:
        self.net, self.loop = net, loop
        self.indexes: dict[str, dict[str, str]] = {}  # project -> index -> address upstream
        self.mirrors: dict[str, Hollow] = {}
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                try:
                    status, headers, body = server.answer(unquote(self.path.partition("?")[0]))
                except Exception as e:  # uv tries again, and says so if that does not help
                    status, headers, body = 502, {}, f"{type(e).__name__}: {e}".encode()
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            do_HEAD = do_GET

            def log_message(self, *args: object) -> None:
                pass

        class Quiet(ThreadingHTTPServer):
            def handle_error(self, request: object, client_address: object) -> None:
                """uv drops connections it no longer needs, which is no fault of anything."""

        self._http = Quiet(("127.0.0.1", 0), Handler)
        self._http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    def answer(self, path: str) -> tuple[int, dict[str, str], bytes]:
        missing: tuple[int, dict[str, str], bytes] = 404, {}, b""
        side, _, rest = path.strip("/").partition("/")
        project, _, rest = rest.partition("/")
        if side == "upstream" and (m := re.fullmatch(r"([^/]+)/simple/([^/]+)", rest)):
            if not (base := self.indexes.get(project, {}).get(m[1])):
                return missing
            asked: Future[Reply] = asyncio.run_coroutine_threadsafe(
                self.net.page(f"{base}{canonicalize_name(m[2])}/", pages.ACCEPT), self.loop
            )
            reply = asked.result()
            return (200, {"Content-Type": JSON}, reply.body) if reply.status == 200 else missing
        if side == "mirror" and (mirror := self.mirrors.get(project)):
            root = mirror.config.mirror / "current"
            if re.fullmatch(r"[^/]+/simple/[^/]+", rest):
                page = root / rest / "index.json"
                return (
                    (200, {"Content-Type": JSON}, page.read_bytes()) if page.is_file() else missing
                )
            if ".." not in rest.split("/") and (root / rest).is_file():
                return 200, {"Content-Type": "application/octet-stream"}, (root / rest).read_bytes()
            if origin := mirror.origin.get(rest):
                return 302, {"Location": origin}, b""
        return missing


# ------------------------------------------------------------------ locking
def client(project: Project, base: str) -> str:
    """The project's pyproject.toml. Only the address of the indexes tells the two sides apart."""
    archs = dict.fromkeys(t.platform.arch for t in build([project.python], list(project.platforms)))
    environments = [f"{MARKERS[a]} and implementation_name == 'cpython'" for a in archs]
    lines = [
        "[project]",
        f'name = "parity-{canonicalize_name(project.name)}"',
        'version = "0"',
        f'requires-python = "=={project.python}.*"',
        f"dependencies = {json.dumps(project.requires)}",
        "[tool.uv]",
        f"environments = {json.dumps(environments)}",
        "[[tool.uv.index]]",
        'name = "pypi"',
        f'url = "{base}/pypi/simple/"',
        "default = true",
    ]
    for i in project.indexes:
        url = f"{base}/{quote(i.name)}/simple/"
        lines += ["[[tool.uv.index]]", f'name = "{i.name}"', f'url = "{url}"', "explicit = true"]
    if project.indexes:
        lines += ["[tool.uv.sources]"]
        lines += [
            f'"{name}" = {{ index = "{i.name}" }}' for i in project.indexes for name in i.owns
        ]
    return "\n".join(lines) + "\n"


class LockError(RuntimeError):
    """uv made no lock. `verdict` says whether that is down to what the index holds."""

    def __init__(self, said: str, base: str) -> None:
        said = said.replace(base, "").strip()
        super().__init__(said[-3000:])
        self.verdict = verdict(said)


# With the address of the index taken out, what is left of one below it starts with a slash.
WRONG = re.compile(r"unexpected JSON from `/|\((?:404 Not Found|410 Gone)\) for url \(/")


def verdict(said: str) -> bool:
    """Whether uv gave up over what the index holds, going by what it said.

    That is so when it found no solution, and when the index answered with a page that is no
    page, or without a file that its own page lists. A request that failed says nothing of the
    kind: not a timeout, nor a 503, nor anything that went wrong upstream behind a redirect.
    What is not recognised is not held against the index either. uv's exit status does not
    tell these apart: it is 1 for some of both.
    """
    if WRONG.search(said):
        return True
    return "No solution found" in said and "Failed to fetch" not in said


def lock(project: Project, base: str, where: Path) -> dict[str, Any]:
    """Have uv lock the project from the indexes at this address, with nothing cached."""
    where.mkdir(parents=True)
    (where / "pyproject.toml").write_text(client(project, base))
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("UV_", "VIRTUAL_ENV"))}
    local = ",".join(filter(None, [os.environ.get("NO_PROXY", ""), "127.0.0.1"]))
    environment |= {"UV_CACHE_DIR": str(where / "cache"), "NO_PROXY": local, "no_proxy": local}
    # Settings of whoever runs this stay out. --no-config would drop the project's indexes too.
    environment["XDG_CONFIG_HOME"] = str(where / "config")  # none there
    done = subprocess.run(
        ["uv", "lock", "--python", project.python],
        cwd=where,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise LockError(done.stderr, base)
    locked = tomllib.loads((where / "uv.lock").read_text("utf-8"))
    # Two locks from anywhere else would agree, and say nothing.
    for p in locked["package"]:
        source = p["source"]
        if "virtual" not in source and not source.get("registry", "").startswith(f"{base}/"):
            raise RuntimeError(f"uv took {p['name']} from {source}, and not from {base}")
    return locked


# ------------------------------------------------------------------ comparing
def graph(locked: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What a lock chose, as {package: {version: its dependencies, with their markers}}.

    The files and addresses are left out. Those differ by design: a mirror has an address of
    its own, and carries the files for its targets alone.
    """
    out: dict[str, dict[str, Any]] = {}

    def bare(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: bare(v) for k, v in value.items() if k != "source"}
        return [bare(v) for v in value] if isinstance(value, list) else value

    for p in locked["package"]:
        if "virtual" in p["source"]:  # the project itself, which is the same by construction
            continue
        kept = {
            k: v for k, v in p.items() if k not in ("name", "version", "source", "sdist", "wheels")
        }
        out.setdefault(p["name"], {})[p.get("version", "")] = bare(kept)
    return out


@dataclass
class Difference:
    package: str
    upstream: list[str]
    mirror: list[str]
    # The versions uv chose upstream that the mirror does not have. Where there are none, the
    # package differs because of another one: it is not where to start looking.
    absent: list[str] = field(default_factory=list)


@dataclass
class Result:
    project: str
    release: str
    packages: int = 0  # in the lock from upstream
    matched: int = 0  # of those, how many the lock from the mirror has just the same
    differences: list[Difference] = field(default_factory=list)
    refused: str = ""  # uv could not lock from what the mirror holds, and why
    unmeasured: str = ""  # there is nothing to compare, and why. Says nothing about the mirror

    @property
    def identical(self) -> bool:
        return not (self.differences or self.refused or self.unmeasured)


def compare(
    upstream: dict[str, dict[str, Any]], mirror: dict[str, dict[str, Any]]
) -> tuple[int, int, list[Difference]]:
    """(packages upstream, how many the mirror gives just the same, what differs).

    A package counts as the same when its version, its dependencies and their markers are. One
    that is locked in two versions, for two platforms say, counts as two.
    """
    chosen = {(n, v): deps for n, versions in upstream.items() for v, deps in versions.items()}
    matched = sum(mirror.get(n, {}).get(v) == deps for (n, v), deps in chosen.items())
    found = [
        Difference(n, sorted(upstream.get(n, {})), sorted(mirror.get(n, {})))
        for n in sorted(upstream.keys() | mirror.keys())
        if upstream.get(n) != mirror.get(n)
    ]
    return len(chosen), matched, found


async def measure(project: Project, net: Snapshot, server: Server, where: Path) -> Result:
    result = Result(project.name, project.release)
    config = configuration(project, where, net.cache.parent)
    server.indexes[project.name] = {u.name: u.url for u in config.upstreams}
    try:
        base = f"{server.url}/upstream/{project.name}"
        full = graph(await asyncio.to_thread(lock, project, base, where / "upstream"))
    except LockError as e:
        result.unmeasured = f"uv cannot lock it from upstream: {e}"
        return result
    result.packages = sum(map(len, full.values()))
    mirror = Hollow(config, net)
    await mirror.explore()
    report = await mirror.publish()
    if report.failed:
        result.unmeasured = f"{len(report.failed)} files could not be read: {report.failed[0]}"
        return result
    server.mirrors[project.name] = mirror

    def lacks(package: str, version: str) -> bool:
        entries = (e for s in mirror.stores.values() for e in s.entries(package))
        return all(str(file_version(File(e["filename"], ""))) != version for e in entries)

    try:
        base = f"{server.url}/mirror/{project.name}"
        copy = graph(await asyncio.to_thread(lock, project, base, where / "copy"))
    except LockError as e:
        if not e.verdict:
            result.unmeasured = f"uv could not finish locking from the mirror: {e}"
            return result
        result.refused = str(e)
        copy = {}
    _, result.matched, differences = compare(full, copy)
    for d in differences:
        d.absent = [v for v in d.upstream if lacks(d.package, v)]
    # Where uv gave no lock at all, every package differs. Only what is absent says anything.
    result.differences = [d for d in differences if d.absent or not result.refused]
    return result


# ------------------------------------------------------------------ the record and the report
def record(results: list[Result], at: datetime, commit: str, uv: str) -> dict[str, Any]:
    """One run as it is kept, with its score."""
    measured = [r for r in results if not r.unmeasured]
    return {
        "at": at.isoformat(timespec="seconds"),
        "castorwheel": commit,
        "uv": uv,
        "projects": len(measured),
        "identical": sum(r.identical for r in measured),
        "packages": sum(r.packages for r in measured),
        "matched": sum(r.matched for r in measured),
        "results": [
            {
                "project": r.project,
                "release": r.release,
                "outcome": outcome(r),
                "packages": r.packages,
                "matched": r.matched,
                "differences": [vars(d) for d in r.differences],
                "message": r.refused or r.unmeasured,
            }
            for r in results
        ],
    }


def outcome(r: Result) -> str:
    if r.unmeasured:
        return "not measured"
    if r.refused:
        return "no lock from the mirror"
    return "identical" if r.identical else "differs"


def percent(part: int, whole: int) -> str:
    """Rounded down, so that 100% always means all of them."""
    return f"{part * 1000 // whole / 10:.1f}%" if whole else "n/a"


def markdown(runs: list[dict[str, Any]]) -> str:
    """The latest run in full, and the scores of the ones before it."""
    run = runs[-1]
    lost = len(run["results"]) - run["projects"]
    lines = [
        "# Lock parity with uv",
        "",
        f"**{run['identical']} of {run['projects']} projects lock identically**, and "
        f"{run['matched']} of {run['packages']} packages "
        f"({percent(run['matched'], run['packages'])})."
        + (f" **{lost} could not be measured** and are left out of the score." if lost else ""),
        "",
        f"{run['at']}, castorwheel {run['castorwheel']}, {run['uv']}. "
        "Reported only: a difference does not fail this run.",
        "",
        "| Project | Result | Packages the same |",
        "| --- | --- | --- |",
    ]
    for r in run["results"]:
        same = "" if r["outcome"] == "not measured" else f"{r['matched']} of {r['packages']}"
        lines.append(f"| {r['project']} {r['release']} | {r['outcome']} | {same} |")
    for r in run["results"]:
        if r["outcome"] == "identical":
            continue
        lines += ["", f"## {r['project']}: {r['outcome']}", ""]
        if r["outcome"] == "differs":
            lines += [
                "| Package | Upstream | Mirror | Not in the mirror |",
                "| --- | --- | --- | --- |",
            ]
            for d in r["differences"]:
                cells = [", ".join(d[key]) or "none" for key in ("upstream", "mirror")]
                lines.append(f"| {d['package']} | {' | '.join(cells)} | {', '.join(d['absent'])} |")
        elif missing := [f"`{d['package']}=={v}`" for d in r["differences"] for v in d["absent"]]:
            lines += [f"Locked from upstream and not in the mirror: {', '.join(missing)}"]
        if r["message"]:
            lines += ["", "```", r["message"].replace("```", "'''"), "```"]
    if len(runs) > 1:
        lines += [
            "",
            "## Over time",
            "",
            "| Run | Castorwheel | uv | Projects | Packages | Not measured |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for old in reversed(runs[-20:]):
            lines.append(
                f"| {old['at'][:10]} | {old['castorwheel']} | {old['uv']} | "
                f"{old['identical']} of {old['projects']} | "
                f"{old['matched']} of {old['packages']} "
                f"({percent(old['matched'], old['packages'])}) | "
                f"{len(old['results']) - old['projects'] or ''} |"
            )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ a run
def said(*command: str) -> str:
    done = subprocess.run(command, cwd=HERE, capture_output=True, text=True, check=False)
    return done.stdout.strip()


@contextmanager
def workspace(kept: Path | None) -> Iterator[Path]:
    if kept is None:
        with tempfile.TemporaryDirectory(prefix="castorwheel-parity-") as made:
            yield Path(made)
    else:
        kept.mkdir(parents=True)
        yield kept


async def run(chosen: list[Project], net: Snapshot, where: Path) -> list[Result]:
    results = []
    server = Server(net, asyncio.get_running_loop())
    try:
        for project in chosen:
            print(f"{project.name} {project.release}", end=": ", flush=True)
            try:
                result = await measure(project, net, server, where / project.name)
            except Exception as e:  # one project must not cost the rest their result
                result = Result(
                    project.name, project.release, unmeasured=f"{type(e).__name__}: {e}"
                )
            results.append(result)
            print(f"{outcome(result)}, {result.matched} of {result.packages} packages", flush=True)
    finally:
        await asyncio.to_thread(server.close)
    return results


async def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("only", nargs="*", help="measure these projects only")
    parser.add_argument("--projects", type=Path, default=HERE / "projects.toml")
    parser.add_argument("--out", type=Path, default=Path("parity-results"))
    parser.add_argument("--cache", type=Path, default=Path("state/parity"))
    parser.add_argument("--years", type=float, default=2, help="history to use, 0 for all of it")
    parser.add_argument("--rate", type=float, default=8, help="requests per second and host")
    parser.add_argument("--keep", type=Path, help="work in this new directory, and leave it")
    args = parser.parse_args()
    listed = projects(args.projects)
    if unknown := set(args.only) - {p.name for p in listed}:
        parser.error(f"not in {args.projects}: {', '.join(sorted(unknown))}")
    chosen = [p for p in listed if not args.only or p.name in args.only]
    now = datetime.now(UTC)
    with workspace(args.keep) as where:
        async with Snapshot(args.cache / "cache", args.rate) as net:
            net.since = now - timedelta(days=365.25 * args.years) if args.years else None
            net.pins = pins(chosen)
            results = await run(chosen, net, where)
    commit = said("git", "describe", "--always", "--dirty", "--exclude=*") or "unknown"
    args.out.mkdir(parents=True, exist_ok=True)
    history = args.out / "history.jsonl"
    with history.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record(results, now, commit, said("uv", "--version"))) + "\n")
    runs = [json.loads(line) for line in history.read_text("utf-8").splitlines()]
    (args.out / "report.md").write_text(markdown(runs), "utf-8")
    print(f"Report: {args.out / 'report.md'}")
    # Differences are for a person to judge. A run that measured nothing is broken, though.
    return 0 if any(not r.unmeasured for r in results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
