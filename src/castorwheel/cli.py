# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The command line: options in, one command run, an exit status out.

What a command does lives in `sync` and `verify`, and how its outcome reads lives in `report`.
"""

import asyncio
import contextlib
import json
import threading
import tomllib
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

import typer
from typer import rich_utils

from castorwheel import prune as prune_module
from castorwheel import report
from castorwheel.config import Config, ConfigError, load
from castorwheel.doubts import Doubt
from castorwheel.net import FetchError, Net
from castorwheel.output import LOG, SYSLOG_SOCKET, Out, setup_logging
from castorwheel.pages import PageError
from castorwheel.store import (
    CURRENT,
    Abandoned,
    NoList,
    Store,
    Unread,
    locked,
    unusable,
    writing,
)
from castorwheel.sync import Mirror
from castorwheel.verify import Case, resolve, steady, unasked

# each index's files, and the cases, or None where what a client can install was not looked into.
# Then what those cases leave open
Checked = tuple[dict[str, tuple[int, list[str]]], list[Case] | None, list[Doubt]]
EXPECTED = (
    ConfigError,
    FetchError,
    PageError,
    FileNotFoundError,
    tomllib.TOMLDecodeError,
    ValueError,
    RuntimeError,
)
STOPPED = (
    "stopped. The index switches over only at the very end, so the mirror serves what it "
    "served before. Finished downloads are kept for the next run"
)

# typer styles its help and usage errors as for a terminal whenever GITHUB_ACTIONS or PY_COLORS
# is set. This tool styles only what a person at a terminal will read, so that choice goes back
# to rich, which looks at the stream. Setting FORCE_COLOR still asks rich for styling anywhere.
rich_utils.FORCE_TERMINAL = None

app = typer.Typer(
    name="castorwheel",
    help="Mirror chosen Python packages, and everything they need, into a plain directory.",
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

All = Annotated[bool, typer.Option("--all", help="Do not shorten lists.")]


@dataclass
class Session:
    config: Path
    out: Out
    mirror: Path | None = None  # in place of the configured mirror directory


def only_run(state: Path) -> contextlib.AbstractContextManager[bool]:
    """Two runs sharing one state directory would write over each other's downloads."""
    return locked(state / "lock", f"another plan or sync is using {state}")


def open_net(config: Config) -> Net:
    return Net(config.state / "cache", config.rate, config.downloads, contact=config.contact)


def _run(
    ctx: typer.Context, work: Callable[[Config, Out], Coroutine[Any, Any, int]], *, lock: bool
) -> None:
    """Load the configuration, run one command, and leave with its exit status."""
    session: Session = ctx.obj
    try:
        config = load(session.config)
        if session.mirror is not None:
            config = replace(config, mirror=session.mirror)
        with only_run(config.state) if lock else contextlib.nullcontext():
            status = asyncio.run(work(config, session.out))
    except EXPECTED as e:
        LOG.error("%s", e)
        raise typer.Exit(1) from None
    except KeyboardInterrupt:
        LOG.error(STOPPED)
        raise typer.Exit(130) from None
    raise typer.Exit(status)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[Path, typer.Option("--config", "-c", help="The configuration file.")] = Path(
        "castorwheel.toml"
    ),
    mirror: Annotated[
        Path | None,
        typer.Option(
            "--mirror",
            help="Work on this mirror directory, whatever the configuration file says.",
        ),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log more.")] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="Log only warnings and errors.")
    ] = False,
    plain: Annotated[
        bool, typer.Option("--plain", help="No colour or styling, even on a terminal.")
    ] = False,
    syslog: Annotated[
        bool, typer.Option("--syslog", help="Send the log to the system log, not the terminal.")
    ] = False,
) -> None:
    try:
        setup_logging(
            verbose=verbose, quiet=quiet, plain=plain, syslog=SYSLOG_SOCKET if syslog else None
        )
    except RuntimeError as e:
        typer.echo(f"castorwheel: {e}", err=True)
        raise typer.Exit(1) from None
    ctx.obj = Session(config, Out(plain=plain), mirror)


@app.command()
def plan(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Print the plan as JSON.")] = False,
    everything: All = False,
) -> None:
    """Show what a sync would add, and why. The mirror is not touched."""

    async def work(config: Config, out: Out) -> int:
        async with open_net(config) as net:
            mirror = Mirror(config, net)
            LOG.info("Reading indexes and metadata")
            walk = await mirror.explore()
            pending = await mirror.pending()
            new, moved = mirror.new_projects(), mirror.moved()
            requests = net.requests
        if as_json:
            data = report.plan_data(walk, pending, new, moved)
            out.stream.write(json.dumps(data, indent=1) + "\n")
        else:
            limit = 10**9 if everything else report.SHORT
            report.show_plan(out, walk, pending, new, moved, requests, limit)
        return 0

    _run(ctx, work, lock=True)


@app.command()
def sync(
    ctx: typer.Context,
    partial: Annotated[
        bool,
        typer.Option(
            "--partial", help="Switch even if some files could not be fetched, without them."
        ),
    ] = False,
    everything: All = False,
) -> None:
    """Download what is missing, then switch the whole index over in one step."""

    async def work(config: Config, out: Out) -> int:
        # The mirror is claimed before anything is asked of the network, so that a second
        # sync into the same directory ends at once, whatever state directory it uses.
        async with open_net(config) as net:
            mirror = Mirror(config, net)
            with mirror.writer():
                LOG.info("Reading indexes and metadata")
                walk = await mirror.explore()
                LOG.info("Fetching files for %d projects", len(walk.projects))
                outcome = await mirror.publish(partial=partial)
        report.show_sync(out, walk, outcome, 10**9 if everything else report.SHORT)
        if outcome.failed:
            LOG.error("%d files could not be fetched", len(outcome.failed))
            if not outcome.switched:
                LOG.error(
                    "Nothing was switched: the mirror still serves %s. Run sync again, or use "
                    "--partial to switch without those files",
                    f"generation {outcome.generation}" if outcome.generation else "nothing",
                )
        return 1 if outcome.failed else 0

    _run(ctx, work, lock=True)


@app.command()
def verify(
    ctx: typer.Context,
    hashes: Annotated[
        bool, typer.Option("--hashes", help="Read every file and check its hash.")
    ] = False,
    with_uv: Annotated[
        bool,
        typer.Option(
            "--resolve", help="Have uv resolve every configured requirement on every target."
        ),
    ] = False,
    every_version: Annotated[
        bool,
        typer.Option("--every-version", help="With --resolve: each mirrored version as well."),
    ] = False,
    strict: Annotated[
        bool, typer.Option("--strict", help="With --resolve: count what was skipped as failed.")
    ] = False,
    everything: All = False,
) -> None:
    """Check the mirror: its files, and with --resolve what a client can install from it."""

    async def work(config: Config, out: Out) -> int:
        limit = 10**9 if everything else report.SHORT
        problems = 0
        # Say which directory this is about, and insist that it is there. A path that is
        # mistyped, or not the one meant, would otherwise pass as a mirror with nothing in it.
        if not config.mirror.is_dir():
            raise FileNotFoundError(f"{config.mirror} is not a directory, so there is no mirror")
        out.line(f"Checking {config.mirror.resolve()}")
        link = config.mirror / CURRENT
        if not link.is_symlink() and not link.exists() and not unusable(config.mirror):
            # Each index would pass below, as one that nothing was published to.
            out.line(f"{link} is missing, so nothing is published from this directory")
            problems += 1

        def checked(store: Store) -> tuple[int, list[str]]:
            count, bad = store.check(hashes=hashes)
            # An index that lost its pages is not to be mended by a sync, which is what
            # comes to mind: the problem is given with the way back that `prune` gives.
            lost = store.unpublished()
            way = _without_a_list(config, store.upstream, "Then run `castorwheel verify` again")
            return count, [f"{b}. {way}" if b == lost else b for b in bad]

        async def once(stores: dict[str, Store]) -> tuple[Checked, bool]:
            # The files and what a client can install are checked in one generation. Files
            # of one beside the dependencies of the next can pass where both of them fail.
            files = {}
            for u in config.upstreams:
                files[u.name] = await asyncio.to_thread(checked, stores[u.name])
            # What a client can install is read from the pages one by one, and would end at
            # one that cannot be read, in an error that names no page. The page is named
            # among the files' problems, which is the thing to show.
            unread = any(isinstance(b, Unread) for _, bad in files.values() for b in bad)
            results = None
            if with_uv and not unread:
                results = await resolve(config, stores, versions=every_version)
            # what would make the command fail, so with --strict a skipped case as well
            faulty = any(bad for _, bad in files.values()) or any(
                c.problem or (strict and c.skipped) for c in results or []
            )
            return (files, results, unasked(stores) if results is not None else []), faulty

        files, results, left = await steady(config, once)
        for name, (count, bad) in files.items():
            report.show_files(out, name, count, bad, limit)
            problems += len(bad)
        if results is not None:
            report.show_resolution(out, results, limit, left)
            problems += sum(1 for c in results if c.problem or (strict and c.skipped))
        elif with_uv:
            out.line(
                "What a client can install was not checked: that is read from the same "
                "pages, and one of them cannot be read"
            )
        return 1 if problems else 0

    _run(ctx, work, lock=False)


@app.command()
def prune(
    ctx: typer.Context,
    delete: Annotated[
        bool, typer.Option("--delete", help="Remove the files. Without this they are only listed.")
    ] = False,
    everything: All = False,
) -> None:
    """List what the configuration no longer asks for, and with --delete remove it.

    That is every file no configured target can install, and every file no page lists.
    """

    async def work(config: Config, out: Out) -> int:
        return await pruning(config, out, delete, 10**9 if everything else report.SHORT)

    _run(ctx, work, lock=False)


async def pruning(config: Config, out: Out, delete: bool, limit: int) -> int:
    stop = threading.Event()

    def show(found: prune_module.Found, switched: str | None = None) -> None:
        for upstream in sorted({*found.stranded, *found.unlisted}):
            report.show_stranded(out, upstream, found.stranded.get(upstream, []), limit)
            report.show_unlisted(
                out, config.mirror, upstream, found.unlisted.get(upstream, []), limit
            )
        if switched:
            out.line(f"Switched to generation {switched}, which lists none of them")

    def run() -> None:
        try:
            work()
        except NoList as e:
            raise RuntimeError(f"{e}. {_without_a_list(config, e.upstream)}") from None

    def work() -> None:
        if not delete:
            found = prune_module.find(config.mirror, config.targets)
            show(found)
            if found:
                out.line("Nothing was removed. Run this again with --delete to remove them")
            return
        # Removing is writing: a sync must not be putting files in place meanwhile, which
        # are unlisted until it switches. The lock is taken and given back here, in the
        # thread that removes. Stopping the command stops the wait for this thread and not
        # the thread, so a lock around the wait would be gone while files still went.
        with writing(config.mirror) as alone, contextlib.suppress(Abandoned):
            if not alone:
                # A sync's files are unlisted from when it places them until it switches.
                # With nothing to keep a sync out, they could go from under it, and it
                # would then publish pages that name files which are not there.
                raise RuntimeError(
                    "this system has no file lock that castorwheel can take, so nothing "
                    f"keeps a sync from writing to {config.mirror} while files are removed. "
                    "Nothing was changed. `prune` without --delete still lists what could "
                    "go. Remove the files from a system that has `fcntl` locks, such as Linux"
                )
            count, freed = prune_module.remove(config.mirror, config.targets, stop.is_set, show)
            out.line(f"Removed {count} files, {report.size(freed)}")

    try:
        await asyncio.to_thread(run)
    except asyncio.CancelledError:
        stop.set()  # the thread cannot be stopped from here: it ends at its next step
        raise
    return 0


def _without_a_list(
    config: Config,
    upstream: str,
    look: str = "Then run `castorwheel prune` without --delete and read what it lists",
) -> str:
    """What to do about an index that holds files and has no list of projects.

    A sync is not the way back for an index that served packages. It keeps the releases an
    index served by reading the pages that are there, so with the pages gone, a release
    that has since left the upstream index is not listed again, and its files then count
    as unlisted. The sync also writes the list, so `prune` would no longer refuse and
    `verify` would pass. `look` is what to run once the pages are back.
    """
    restore = "restore its pages from a complete copy of this generation"
    if upstream not in {u.name for u in config.upstreams}:
        return (
            f"{upstream} is not in the configuration, so no sync writes its pages: "
            f"{restore}. {look}"
        )
    return (
        f"If {upstream} has served packages, {restore} before any sync or prune. A sync "
        "cannot bring back a release that has since left the upstream index, and that "
        f"release's files would then be listed for removal. Only if {upstream} was never "
        "published, or you know that it served nothing, run `castorwheel sync`, which "
        f"writes its list. {look}"
    )


if __name__ == "__main__":
    app()
