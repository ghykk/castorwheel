# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Turn the outcome of a command into text or JSON. Nothing here decides or fetches anything."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from castorwheel.doubts import KINDS, Doubt
from castorwheel.output import Out
from castorwheel.pages import File
from castorwheel.sync import Report
from castorwheel.verify import Case
from castorwheel.walk import Key, Walk, uploaded

UNASKED = "Not checked, as uv takes the release of the system to be empty"
UNKNOWN = "What uv could not be asked is not known, as the record of it cannot be read"
SHORT = 25  # entries of a list shown unless everything is asked for


def size(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def show_stranded(
    out: Out, upstream: str, found: list[tuple[str, dict[str, Any]]], limit: int
) -> None:
    total = sum(entry["size"] or 0 for _, entry in found)
    out.line(f"{upstream}: {len(found)} files that no target can install any more, {size(total)}")
    for project, entry in found[:limit]:
        out.line(f"  {project}: {entry['filename']}")
    if len(found) > limit:
        out.line(f"  ... and {len(found) - limit} more, listed in full by --all")


def show_unlisted(out: Out, mirror: Path, upstream: str, paths: list[Path], limit: int) -> None:
    total = sum(p.stat().st_size for p in paths)
    out.line(f"{upstream}: {len(paths)} files that no page lists, {size(total)}")
    for path in paths[:limit]:
        out.line(f"  {path.relative_to(mirror)}")
    if len(paths) > limit:
        out.line(f"  ... and {len(paths) - limit} more, listed in full by --all")


def _section(out: Out, title: str, lines: list[str], limit: int, style: str = "bold") -> None:
    if lines:
        out.line()
        out.line(f"{title} ({len(lines)}):", style)
        for line in lines[:limit]:
            out.line(f"  {line}")
        if len(lines) > limit:
            out.line(f"  ... and {len(lines) - limit} more, listed in full by --all")


def _waiting(walk: Walk) -> tuple[list[str], list[str], list[str]]:
    """What the cool-down did: versions let through as fixes, versions waiting, files undated.

    A version below where the package starts was never going to be mirrored, so its wait
    is nobody's concern and it is left out.
    """
    fixes, waiting, undated = [], [], []
    for p in sorted(walk.projects.values(), key=lambda p: str(p.key)):
        for version, what in sorted(p.fixes.items()):
            if version in p.kept:
                fixes.append(f"{p.key} {version}: fixes {what}")
        blind = 0
        for version, files in sorted(p.cooling.items()):
            if p.floor is not None and version < p.floor:
                continue
            # A file the index gives no time for has no day to name. The others of its
            # version still have theirs, and are said to wait until then.
            dated = [f for f in files if uploaded(f) is not None]
            blind += len(files) - len(dated)
            if (due := walk.due(p.key, dated)) is None:
                continue
            count = f"{len(dated)} file{'s' if len(dated) != 1 else ''}"
            waiting.append(f"{p.key} {version}: {count}, until {due:%Y-%m-%d %H:%M} UTC")
        if blind:
            undated.append(f"{p.key}: {blind} file{'s' if blind != 1 else ''}")
    return fixes, waiting, undated


def notes(walk: Walk) -> dict[str, list[str]]:
    """Things a person should look at, by heading."""
    fixes, waiting, undated = _waiting(walk)
    doubts: dict[str, list[str]] = {heading: [] for heading in KINDS.values()}
    for doubt in walk.doubts():
        doubts[KINDS[doubt.kind]].append(str(doubt))
    return {
        "Requirements nothing in the mirror can satisfy": [
            f"{k}{spec}, needed by {why}" for k, spec, why in walk.gaps()
        ],
        **doubts,
        "Configured requirements whose marker applies to no target, so nothing is mirrored": [
            f"{upstream}: {text}" for upstream, text in walk.idle
        ],
        "Taken inside the cool-down, because they fix a published vulnerability": fixes,
        "Waiting for the cool-down": waiting,
        "Waiting because the index gives no upload time. To take them, set cooldown-days = 0 "
        "for the index": undated,
    }


def _tally(out: Out, doubts: list[Doubt], where: str = "") -> None:
    """One line that says how much is uncertain, for whoever does not read the lists."""
    if doubts:
        count = Counter(d.kind for d in doubts)
        kinds = ", ".join(f"{count[kind]} {kind}" for kind in KINDS if count[kind])
        out.line(f"Uncertain dependencies: {kinds}{where}")


def _bytes(files: list[File]) -> int:
    return sum(f.size or 0 for f in files)


MOVED = "Given to another index. Files stay at their addresses whatever the index lists"


def plan_data(
    walk: Walk, pending: dict[Key, list[File]], new: list[Key], moved: list[str]
) -> dict[str, Any]:
    """The plan as plain data, for `plan --json`."""
    projects = {}
    for p in sorted(walk.projects.values(), key=lambda p: str(p.key)):
        projects[str(p.key)] = {
            "why": p.why,
            "lowest": str(p.floor) if p.floor else None,
            "lowest-why": p.floor_why,
            "versions": len(p.kept),
            "files": sum(map(len, p.kept.values())),
            "download": _bytes(pending.get(p.key, [])),
        }
    return {
        "projects": projects,
        "new": [str(k) for k in new],
        "moved": moved,
        "download-files": sum(map(len, pending.values())),
        "download-bytes": sum(map(_bytes, pending.values())),
        "notes": notes(walk),
        "uncertain": [d.entry() for d in walk.doubts()],
    }


def show_plan(
    out: Out,
    walk: Walk,
    pending: dict[Key, list[File]],
    new: list[Key],
    moved: list[str],
    requests: int,
    limit: int,
) -> None:
    rows = []
    for k in new:
        p = walk.projects[k]
        rows.append(
            (
                _bytes(pending.get(k, [])),
                f"{k}  from {p.floor}, set by {p.floor_why} ({len(p.kept)} versions)",
            )
        )
    listed = [f"{size(n):>9}  {text}" for n, text in sorted(rows, reverse=True)]
    _section(out, "New projects", listed, limit)
    _section(out, MOVED, moved, limit)
    for title, lines in notes(walk).items():
        _section(out, title, lines, limit)
    wanted = sum(len(files) for p in walk.projects.values() for files in p.kept.values())
    out.line()
    out.line(
        f"{len(walk.projects)} projects, {wanted} files wanted. To download: "
        f"{sum(map(len, pending.values()))} files, {size(sum(map(_bytes, pending.values())))}"
    )
    per = {
        u: sum(_bytes(fs) for k, fs in pending.items() if k.upstream == u) for u in walk.upstreams
    }
    if len(per) > 1:
        out.line("By index: " + ", ".join(f"{u} {size(n)}" for u, n in per.items()))
    _tally(out, walk.doubts())
    out.line(f"{requests} requests made while planning")


def show_sync(out: Out, walk: Walk, report: Report, limit: int) -> None:
    _section(out, "New projects", report.new_projects, limit)
    _section(out, "Kept, though no longer upstream", report.withdrawn, limit)
    _section(out, MOVED, report.moved, limit)
    for title, lines in notes(walk).items():
        _section(out, title, lines, limit)
    _section(out, "FAILED", report.failed, limit, "bold red")
    out.line()
    out.line(
        f"Downloaded {report.downloaded} files, {size(report.bytes)}. "
        f"Changed {report.pages} project pages. {report.written} files written in the mirror"
    )
    published = report.switched or not report.failed
    _tally(out, walk.doubts(), ". See uncertain.json beside each index's pages" * published)
    if report.switched:
        out.line(f"Switched to generation {report.generation}")
    elif report.failed:
        out.line("Not switched", "bold red")
    else:
        out.line(f"Nothing changed: still generation {report.generation}")


def show_files(out: Out, upstream: str, count: int, bad: list[str], limit: int) -> None:
    out.line(f"{upstream}: {count} files checked, {len(bad)} problems")
    for line in bad[:limit]:
        out.line(f"  {line}")
    if len(bad) > limit:
        out.line(f"  ... and {len(bad) - limit} more, listed in full by --all")


def _grouped(cases: list[tuple[Case, str]]) -> list[str]:
    """One line per requirement and reason, naming the targets it applies to."""
    groups: dict[tuple[str, str, str], list[str]] = {}
    for c, why in cases:
        groups.setdefault((c.upstream, c.requirement, why), []).append(c.where)
    return [
        f"{upstream}: {requirement} for {', '.join(targets)}: {why}"
        for (upstream, requirement, why), targets in groups.items()
    ]


def show_resolution(
    out: Out,
    results: list[Case],
    limit: int,
    unasked: Sequence[Doubt] = (),
    unknown: Sequence[str] = (),
) -> None:
    failed = [(c, c.problem) for c in results if c.problem]
    skipped = [(c, c.skipped) for c in results if c.skipped]
    out.line(
        f"uv: {len(results) - len(skipped)} checks, {len(failed)} failed, {len(skipped)} skipped"
    )
    _section(out, "Skipped", _grouped(skipped), limit)
    _section(out, UNASKED, [str(d) for d in unasked], limit)
    _section(out, UNKNOWN, list(unknown), limit)
    _section(out, "FAILED", _grouped(failed), limit, "bold red")
