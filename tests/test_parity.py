# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The lock parity check: that it finds what differs, and nothing that does not."""

import asyncio
import json
import subprocess
import sys
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from fake import Index, transport, wheel
from test_verify import needs_uv

from castorwheel.pages import ACCEPT, File

sys.path.insert(0, str(Path(__file__).parent.parent / "parity"))
import parity

PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
APP = parity.Project("app", "1", "a test", PYTHON, ("ubuntu-24.04-x86_64",), ("app",))


@pytest.fixture
def index():
    """app 2 takes lib 2, and app 1 takes any lib."""
    made = Index("pypi.test")
    made.add("app", wheel("app", "1", ["lib"]), wheel("app", "2", ["lib<3"]))
    made.add("lib", *(wheel("lib", v) for v in ("1", "2", "3")))
    return made


@pytest.fixture
def upstream(index, monkeypatch):
    """The index over real HTTP, as uv has to reach it too."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            kind, _, rest = self.path.strip("/").partition("/")
            host = "pypi.test" if kind == "simple" else "files.pypi.test"
            span = {"range": self.headers["range"]} if self.headers["range"] else {}
            reply = index.handle(httpx.Request("GET", f"https://{host}/{rest}", headers=span))
            body = reply.content.replace(b"https://files.pypi.test", f"{url}/files".encode())
            self.send_response(reply.status_code)
            self.send_header("Content-Type", reply.headers.get("content-type", ""))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        do_HEAD = do_GET

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(parity, "PYPI", f"{url}/simple/")
    yield index
    server.shutdown()
    server.server_close()


def run(tmp_path, *projects, since=None):
    async def go():
        async with parity.Snapshot(tmp_path / "state/cache", 1e6, backoff=0) as net:
            net.since, net.pins = since, parity.pins(projects)
            return await parity.run(list(projects), net, tmp_path / "work")

    return asyncio.run(go())


def with_minimums(monkeypatch, **minimums):
    """A mirror that is short of something, whatever else castorwheel gets right."""
    plain = parity.configuration
    monkeypatch.setattr(
        parity, "configuration", lambda *args: replace(plain(*args), minimums=minimums)
    )


@needs_uv
def test_a_mirror_that_has_everything_gives_the_same_lock(tmp_path, upstream):
    (result,) = run(tmp_path, APP)
    assert result.identical and (result.matched, result.packages) == (2, 2)
    # and that was locked from the mirror's own pages, with no file fetched to make them
    simple = tmp_path / "work/app/mirror/current/pypi/simple"
    assert {p.name for p in simple.iterdir() if p.is_dir()} == {"app", "lib"}
    assert not list((tmp_path / "work").rglob("*.whl"))


@needs_uv
def test_an_index_that_gives_no_sizes_is_no_difference(tmp_path, upstream):
    upstream.style = "html"  # as PyTorch's
    (result,) = run(tmp_path, APP)
    assert result.identical and result.packages == 2
    page = tmp_path / "work/app/mirror/current/pypi/simple/lib/index.json"
    assert all(f["size"] > 0 for f in json.loads(page.read_bytes())["files"])


@needs_uv
def test_a_version_the_mirror_lacks_is_found_and_named(tmp_path, upstream, monkeypatch):
    with_minimums(monkeypatch, lib="3")
    (result,) = run(tmp_path, APP)
    assert parity.outcome(result) == "differs"
    assert (result.matched, result.packages) == (0, 2)
    app, lib = result.differences
    assert (app.package, app.upstream, app.mirror, app.absent) == ("app", ["2"], ["1"], [])
    assert (lib.package, lib.upstream, lib.mirror, lib.absent) == ("lib", ["2"], ["3"], ["2"])


@needs_uv
def test_a_mirror_uv_cannot_lock_from_is_counted_against_it(tmp_path, upstream, monkeypatch):
    with_minimums(monkeypatch, lib="4")
    (result,) = run(tmp_path, APP)
    assert parity.outcome(result) == "no lock from the mirror"
    assert (result.matched, result.packages) == (0, 2) and "lib" in result.refused
    assert [(d.package, d.absent) for d in result.differences] == [("lib", ["2"])]
    kept = parity.record([result], datetime.now(UTC), "c", "uv")
    assert (kept["identical"], kept["projects"]) == (0, 1)
    # the report names what is missing, whatever is left of uv's own words
    kept["results"][0]["message"] = ""
    assert "not in the mirror: `lib==2`\n" in parity.markdown([kept])


@needs_uv
def test_what_upstream_cannot_lock_is_not_held_against_the_mirror(tmp_path, upstream):
    broken = replace(APP, name="broken", requires=("app>=9",))
    results = run(tmp_path, broken, APP)
    assert [parity.outcome(r) for r in results] == ["not measured", "identical"]
    kept = parity.record(results, datetime.now(UTC), "c", "uv")
    assert (kept["identical"], kept["projects"], kept["packages"]) == (1, 1, 2)


LIB = "/mirror/app/pypi/simple/lib/"
AWAY = "http://127.0.0.1:1/away"  # nothing listens there


@needs_uv
@pytest.mark.parametrize(
    ("asked", "answer", "outcome"),
    [
        # a request that failed says nothing about what the mirror holds
        (LIB, (503, {}, b"temporarily unavailable"), "not measured"),
        ("/mirror/app/pypi/files/", (302, {"Location": AWAY}, b""), "not measured"),
        ("/mirror/app/pypi/files/", (302, {"Location": "{pypi}gone/"}, b""), "not measured"),
        # a page that is missing, or is no page, or lists a file that is not there, does
        (LIB, (404, {}, b""), "no lock from the mirror"),
        (LIB, (200, {"Content-Type": parity.JSON}, b"{"), "no lock from the mirror"),
        ("/mirror/app/pypi/files/", (404, {}, b""), "no lock from the mirror"),
    ],
    ids=["503", "upstream away", "upstream 404", "no page", "bad page", "no file"],
)
def test_only_what_the_mirror_holds_counts_against_it(
    tmp_path, upstream, monkeypatch, asked, answer, outcome
):
    plain, (status, headers, body) = parity.Server.answer, answer
    headers = {k: v.format(pypi=parity.PYPI) for k, v in headers.items()}
    monkeypatch.setattr(
        parity.Server,
        "answer",
        lambda self, path: (status, headers, body) if path.startswith(asked) else plain(self, path),
    )
    start = subprocess.run  # uv tries again three times, for seconds, which is not looked at here
    monkeypatch.setattr(
        parity.subprocess,
        "run",
        lambda *args, env, **more: start(*args, env=env | {"UV_HTTP_RETRIES": "0"}, **more),
    )
    (result,) = run(tmp_path, APP)
    assert parity.outcome(result) == outcome
    measured = outcome != "not measured"
    kept = parity.record([result], datetime.now(UTC), "c", "uv")
    assert (kept["projects"], kept["packages"]) == ((1, 2) if measured else (0, 0))
    assert result.refused if measured else "Failed to fetch" in result.unmeasured


def test_a_long_explanation_is_judged_whole():
    said = "error: No solution found when resolving dependencies" + " and because" * 1000
    error = parity.LockError(said, "http://localhost/mirror/app")
    assert error.verdict and "No solution" not in str(error)
    # one that ended over a request is not about the index, wherever it came up
    failed = "error: No solution found\n cause: Failed to fetch: /pypi/simple/lib/"
    assert not parity.LockError(failed, "http://localhost").verdict
    assert not parity.LockError("error: something new", "http://localhost").verdict


@needs_uv
def test_a_release_that_comes_out_during_a_run_is_no_difference(tmp_path, upstream, monkeypatch):
    plain, locked = parity.lock, []

    def lock(project, base, where):
        found = plain(project, base, where)
        locked.append(base)
        upstream.add("lib", wheel("lib", "2.5"))  # app 2 would take it
        return found

    monkeypatch.setattr(parity, "lock", lock)
    (result,) = run(tmp_path, APP)
    assert result.identical and len(locked) == 2
    # while a run that starts afterwards sees it, on both sides
    for page in (tmp_path / "state/cache/pages").rglob("*"):
        if page.is_file():
            page.unlink()
    (after,) = run(tmp_path / "later", APP)
    assert after.identical
    assert "lib-2.5" in (tmp_path / "later/work/app/copy/uv.lock").read_text()


def test_a_page_is_the_same_for_the_whole_run(tmp_path, index):
    async def go():
        async with parity.Snapshot(tmp_path, 1e6, transport=transport(index)) as net:
            first = await net.page("https://pypi.test/simple/lib/", ACCEPT)
            index.add("lib", wheel("lib", "4"))
            for page in tmp_path.rglob("*"):
                if page.is_file():
                    page.unlink()
            return first, await net.page("https://pypi.test/simple/lib/", ACCEPT)

    first, second = asyncio.run(go())
    assert first is second and index.log == ["GET /simple/lib/"]


def test_history_before_the_window_is_cut_to_the_last_few_versions():
    now = datetime(2026, 12, 1, tzinfo=UTC)

    def files(**ages):
        return [
            File(f"lib-{v[1:]}.tar.gz", "", upload_time=(now - timedelta(days=d)).isoformat())
            for v, d in ages.items()
        ]

    def left(found):
        return [f.filename.removeprefix("lib-").removesuffix(".tar.gz") for f in found]

    since = now - timedelta(days=100)
    listed = files(v1=900, v2=800, v3=700, v4=600, v5=500, v6=50)
    assert left(parity.recent(listed, since)) == ["3", "4", "5", "6"]
    # a version that a project pins is there however old it is
    asked = parity.pins([replace(APP, requires=("Lib==1", "other>=2", "more==1.*"))])
    assert left(parity.recent(listed, since, asked["lib"])) == ["1", "3", "4", "5", "6"]
    assert set(asked) == {"lib"}
    # a wheel added lately does not make an old version new, and one with no date is kept
    late = File("lib-1-py3-none-any.whl", "", upload_time=now.isoformat())
    assert late not in parity.recent([*listed, late], since)
    assert left(parity.recent([*listed, File("lib-0.tar.gz", "")], since))[-1] == "0"


@pytest.mark.parametrize(
    ("pin", "kept"),
    [
        ("==1.0", {"1.0", "1.0+cpu", "1.0+cu1"}),
        ("==1.0,>=0.5", {"1.0", "1.0+cpu", "1.0+cu1"}),
        ("==1.0+cpu", {"1.0+cpu"}),
        ("===1.0", {"1.0"}),
        ("===1.0+cpu", {"1.0+cpu"}),
        ("==1.*", set()),
    ],
)
def test_a_pin_keeps_the_builds_it_accepts(pin, kept):
    old = "2020-03-01T00:00:00Z"
    names = ("1.0", "1.0+cpu", "1.0+cu1", "1.1", "2", "3", "4")
    listed = [File(f"tool-{v}-py3-none-any.whl", "", upload_time=old) for v in names]
    pins = parity.pins([replace(APP, requires=(f"tool{pin}",))])
    left = parity.recent(listed, datetime(2024, 1, 1, tzinfo=UTC), pins.get("tool", ()))
    assert {f.filename.split("-")[1] for f in left} == kept | {"2", "3", "4"}


@needs_uv
def test_a_pin_on_an_old_release_is_met_by_its_local_build(tmp_path, upstream):
    names = ("1.0+cpu", "2", "3", "4")
    upstream.add("tool", *(wheel("tool", v) for v in names))
    upstream.uploaded = {f"tool-{v}-py3-none-any.whl": "2020-03-01T00:00:00Z" for v in names}
    project = replace(APP, requires=("tool==1.0",))
    (result,) = run(tmp_path, project, since=datetime(2024, 1, 1, tzinfo=UTC))
    assert result.identical and result.packages == 1
    assert 'version = "1.0+cpu"' in (tmp_path / "work/app/copy/uv.lock").read_text()


def test_a_dependency_or_marker_that_changed_is_a_difference():
    def locked(marker, url="https://one/simple/"):
        source = {"registry": url}
        needs = [{"name": "lib", "marker": marker, "source": source}]
        return parity.graph(
            {
                "package": [
                    {"name": "app", "version": "1", "source": source, "dependencies": needs},
                    {"name": "lib", "version": "1", "source": source, "wheels": [{"url": url}]},
                    {"name": "me", "version": "0", "source": {"virtual": "."}},
                ]
            }
        )

    # an address, or which files a side has, is no part of what was chosen
    assert parity.compare(locked("a"), locked("a", "https://two/simple/")) == (2, 2, [])
    packages, matched, (only,) = parity.compare(locked("a"), locked("b"))
    assert (packages, matched, only.package) == (2, 1, "app")
    # and a package that only the mirror's lock has is one too
    extra = locked("a") | {"more": {"1": {}}}
    assert [d.package for d in parity.compare(locked("a"), extra)[2]] == ["more"]


def test_the_report_leads_with_the_score_and_keeps_the_earlier_ones():
    good = parity.Result("one", "1.0", packages=3, matched=3)
    bad = parity.Result("two", "2.0", 997, 996, [parity.Difference("lib", ["2"], ["1"], ["2"])])
    lost = parity.Result("three", "3.0", unmeasured="the index was away")
    at = datetime(2026, 12, 31, tzinfo=UTC)
    before = parity.record([good], at - timedelta(days=7), "aaa", "uv 1")
    text = parity.markdown([before, parity.record([good, bad, lost], at, "bbb", "uv 1")])
    assert "**1 of 2 projects lock identically**, and 999 of 1000 packages (99.9%)" in text
    assert "**1 could not be measured**" in text
    assert "| two 2.0 | differs | 996 of 997 |" in text and "| lib | 2 | 1 | 2 |" in text
    assert "| three 3.0 | not measured |  |" in text and "the index was away" in text
    assert "| 2026-12-24 | aaa | uv 1 | 1 of 1 | 3 of 3 (100.0%) |  |" in text
    assert "| 999 of 1000 (99.9%) | 1 |" in text
    assert parity.percent(99999, 100000) == "99.9%"  # and never 100% for less than all


def test_the_listed_projects_can_be_run(tmp_path):
    listed = parity.projects(parity.HERE / "projects.toml")
    assert len({p.name for p in listed}) == len(listed) >= 10
    for p in listed:
        config = parity.configuration(p, tmp_path, tmp_path)
        assert sum(len(u.packages) for u in config.upstreams) == len(p.requires)
        assert 'requires-python = "==3.13.*"' in parity.client(p, "http://localhost")
    assert any(p.indexes for p in listed)
    json.dumps([p.requires for p in listed])
