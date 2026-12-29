# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The cool-down: a file is left alone until it has been on its index for the time set.

What passes sooner is a file the mirror already serves, a version that fixes a published
vulnerability, and a package or an index that was given a time of its own.
"""

import asyncio
import json
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fake import Index, sdist, transport, wheel
from packaging.version import Version
from test_cli import run  # noqa: F401  (a fixture)
from test_mirror import PYTORCH, TOML, config, listed
from test_walk import LINUX, kept

from castorwheel import prune, report, targets, verify
from castorwheel import walk as walk_module
from castorwheel.config import ConfigError, load
from castorwheel.dists import Info
from castorwheel.net import Net
from castorwheel.pages import Advisory, File, Page, parse_advisories
from castorwheel.sync import Mirror
from castorwheel.walk import Cooldown, Key, Upstream, Walk, WantPage

NOW = datetime(2026, 12, 28, 12, tzinfo=UTC)
WEEK = "[cooldown]\ndays = 7\n"
ADVISORIES = '\nadvisories = "https://pypi.test/pypi"\n'  # goes into [upstream.pypi], last in TOML


def ago(days: float) -> str:
    """An upload time that many days before NOW, written the way PyPI writes it."""
    return (NOW - timedelta(days=days)).isoformat().replace("+00:00", "Z")


def named(project: str, version: str) -> str:
    return version if "-" in version else f"{project.replace('-', '_')}-{version}-py3-none-any.whl"


def page(project: str, versions: dict[str, float | None]) -> Page:
    """{version or file name: its age in days, or None where the index gives no time}."""
    return Page(
        project,
        [
            File(n, f"https://f/{n}", upload_time=None if age is None else ago(age))
            for n, age in ((named(project, v), age) for v, age in versions.items())
        ],
    )


def walked(packages, index, cooldown, held=(), **options):
    """Walk an index of {project: {version or file name: age in days}}."""
    walk = Walk(
        LINUX, [Upstream("pypi", "https://p/", tuple(packages))], cooldown=cooldown, now=NOW
    )
    while questions := list(walk.questions()):
        for q in questions:
            if isinstance(q, WantPage):
                known = index.get(q.key.name)
                walk.feed_page(q.key, page(q.key.name, known) if known else None, held, **options)
            else:
                walk.feed_info(q.key, q.filename, Info())
    return walk


# ------------------------------------------------------------------ the rule


def test_a_release_newer_than_the_cool_down_is_left_for_a_later_sync():
    walk = walked(["lib"], {"lib": {"1": 400, "2": 8, "3": 6.9}}, Cooldown(7))
    assert kept(walk, "lib") == ["1", "2"]
    p = walk.projects[Key("pypi", "lib")]
    assert [str(v) for v in p.cooling] == ["3"]
    assert walk.due(p.key, p.cooling[Version("3")]) == NOW + timedelta(days=0.1)


def test_without_a_cool_down_nothing_waits_and_no_upload_time_is_needed():
    walk = walked(["lib"], {"lib": {"1": 400, "2": 0, "3": None}}, Cooldown())
    assert kept(walk, "lib") == ["1", "2", "3"]
    assert not walk.projects[Key("pypi", "lib")].cooling


def test_a_new_file_of_an_old_release_waits_too():
    """A wheel added to a release long after it came out is as new as any other upload."""
    files = {"lib-1.tar.gz": 400, "lib-1-py3-none-any.whl": 2}
    walk = walked(["lib"], {"lib": files}, Cooldown(7))
    p = walk.projects[Key("pypi", "lib")]
    # The source archive stands in while the wheel waits, as it would have a week ago.
    assert [f.filename for f in p.kept[Version("1")]] == ["lib-1.tar.gz"]
    assert [f.filename for f in p.cooling[Version("1")]] == ["lib-1-py3-none-any.whl"]


def test_a_file_the_index_gives_no_upload_time_for_waits():
    """It cannot be shown to be old enough. uv's exclude-newer treats it the same way."""
    walk = walked(["lib"], {"lib": {"1": 400, "2": None}}, Cooldown(7))
    assert kept(walk, "lib") == ["1"]
    assert (
        walk.due(Key("pypi", "lib"), walk.projects[Key("pypi", "lib")].cooling[Version("2")])
        is None
    )
    said = report.notes(walk)
    assert said[next(h for h in said if h.startswith("Waiting because"))] == ["pypi/lib: 1 file"]


def test_what_the_mirror_already_serves_does_not_wait():
    """A sync never takes anything back, so raising the cool-down leaves what is there."""
    walk = walked(
        ["lib"], {"lib": {"1": 400, "2": 3, "3": 2}}, Cooldown(7), held=[named("lib", "2")]
    )
    assert kept(walk, "lib") == ["1", "2"]


def test_the_most_particular_cool_down_wins():
    cooldown = Cooldown(7, {"pypi": 3}, {"own-lib": 0, "slow": 30})
    index = {n: {"1": 400, "2": 5, "3": 1} for n in ("lib", "own-lib", "slow")}
    walk = walked(["lib", "own-lib", "slow"], index, cooldown)
    assert kept(walk, "lib") == ["1", "2"]  # the index's three days, not the general seven
    assert kept(walk, "own-lib") == ["1", "2", "3"]
    assert kept(walk, "slow") == ["1"]


def test_a_requirement_only_a_waiting_version_meets_is_reported_with_its_date():
    walk = walked(["lib>=3"], {"lib": {"2": 400, "3": 2}}, Cooldown(7))
    assert kept(walk, "lib") == []
    ((key, spec, why),) = walk.gaps()
    assert (str(key), spec) == ("pypi/lib", ">=3")
    assert why == "the configuration. 3 would do, and is inside its cool-down until 2027-01-02"


def test_a_gap_closes_when_the_first_usable_file_is_through_not_the_last():
    """A source archive six days old stands in tomorrow for a wheel uploaded yesterday."""
    files = {"lib-2.tar.gz": 400, "lib-3.tar.gz": 6, "lib-3-py3-none-any.whl": 1}
    walk = walked(["lib>=3"], {"lib": files}, Cooldown(7))
    ((_, _, why),) = walk.gaps()
    assert why.endswith("3 would do, and is inside its cool-down until 2026-12-29")
    # Of two versions that would do, the one that is through first is named.
    files = {"lib-2.tar.gz": 400, "lib-3-py3-none-any.whl": 1, "lib-4-py3-none-any.whl": 5}
    ((_, _, why),) = walked(["lib>=3"], {"lib": files}, Cooldown(7)).gaps()
    assert why.endswith("4 would do, and is inside its cool-down until 2026-12-30")
    walk = walked(["lib>=3"], {"lib": {"2": 400, "3": None}}, Cooldown(7))
    assert walk.gaps()[0][2].endswith(
        "3 would do, and is inside its cool-down, with no upload time to go by"
    )


def test_a_package_tried_at_its_newest_release_is_tried_at_the_newest_that_is_through():
    walk = Walk(LINUX, [Upstream("pypi", "https://p/", ("app",))], cooldown=Cooldown(7), now=NOW)
    while questions := list(walk.questions()):
        for q in questions:
            if isinstance(q, WantPage):
                ages = {"app": {"1": 400}, "lib": {"1": 400, "2": 300, "3": 1}}[q.key.name]
                walk.feed_page(q.key, page(q.key.name, ages))
            else:
                walk.feed_info(q.key, q.filename, Info(["lib"] if q.key.name == "app" else []))
    assert kept(walk, "lib") == ["1", "2"]


# ------------------------------------------------------------------ security fixes


def advisory(*fixed: str, id: str = "GHSA-aaaa", cve: str = "CVE-2026-1") -> Advisory:
    return Advisory(id, (cve,) if cve else (), frozenset(map(Version, fixed)))


def fixes(ages: dict[str, float | None], known: dict[str, list[Advisory]], held=()):
    """What `security_fixes` lets through, and the versions it asked about, in order."""
    walk = Walk(LINUX, [Upstream("pypi", "https://p/", ("lib",))], cooldown=Cooldown(7), now=NOW)
    key = Key("pypi", "lib")
    asking, asked = walk.security_fixes(key, page("lib", ages), held), []
    try:
        version = next(asking)
        while True:
            asked.append(str(version))
            version = asking.send(known.get(str(version), []))
    except StopIteration as done:
        return {str(v): why for v, why in done.value.items()}, asked


def test_a_version_named_as_the_fix_for_the_one_before_it_does_not_wait():
    found, asked = fixes({"1.0": 400, "1.1": 2}, {"1.0": [advisory("1.1")]})
    assert found == {"1.1": "CVE-2026-1 in 1.0"} and asked == ["1.0"]


def test_only_the_version_an_advisory_names_passes_and_not_what_follows_it():
    found, asked = fixes({"1.0": 400, "1.1": 3, "1.2": 1}, {"1.0": [advisory("1.1")]})
    assert found == {"1.1": "CVE-2026-1 in 1.0"}
    # 1.2 is measured against 1.1, which is now the newest version through.
    assert asked == ["1.0", "1.1"]


def test_a_fix_for_a_fix_passes_in_turn():
    known = {"1.0": [advisory("1.1")], "1.1": [advisory("1.2", id="GHSA-bbbb", cve="")]}
    found, _ = fixes({"1.0": 400, "1.1": 3, "1.2": 1}, known)
    assert found == {"1.1": "CVE-2026-1 in 1.0", "1.2": "GHSA-bbbb in 1.1"}


def test_each_maintained_line_is_measured_against_its_own_last_release():
    """One advisory, fixed on three lines the same day, as Django does."""
    ages = {"4.2.16": 60, "5.1.3": 60, "5.2.0": 60, "4.2.17": 1, "5.1.4": 1, "5.2.1": 1}
    one = [advisory("4.2.17", "5.1.4", "5.2.1")]
    found, asked = fixes(ages, {"4.2.16": one, "5.1.3": one, "5.2.0": one})
    assert sorted(found) == ["4.2.17", "5.1.4", "5.2.1"]
    assert found["5.1.4"] == "CVE-2026-1 in 5.1.3" and asked == ["4.2.16", "5.1.3", "5.2.0"]


def test_pre_releases_neither_pass_nor_are_measured_against():
    """An advisory against 2.0a1 that ends with 2.0 must not let the whole new 2.0 through."""
    ages = {"1.5": 400, "2.0a1": 30, "1.6": 1, "2.0": 1, "2.1rc1": 1}
    known = {
        "1.5": [advisory("1.6", "2.0")],
        "2.0a1": [advisory("2.0", id="GHSA-bbbb")],
        "1.6": [],
        "2.0": [advisory("2.1rc1", id="GHSA-cccc")],
    }
    found, asked = fixes(ages, known)
    assert found == {"1.6": "CVE-2026-1 in 1.5"} and asked == ["1.5", "1.6"]
    # With no fix on the line before it, the new release is the fix, and passes.
    found, _ = fixes({"1.5": 400, "2.0a1": 30, "2.0": 1}, known)
    assert found == {"2.0": "CVE-2026-1 in 1.5"}


def test_a_file_added_to_a_fix_after_its_release_waits_like_any_new_file():
    """An advisory vouches for the release it names, not for what is uploaded under it later."""
    sdist_, wheel_ = "lib-1.1.tar.gz", "lib-1.1-py3-none-any.whl"
    late = "lib-1.1-cp313-cp313-manylinux_2_17_x86_64.whl"
    known = {"1.0": [advisory("1.1")]}
    # Five hours after the first file is still the release. A day after is not.
    ages = {"1.0": 400, sdist_: 3, wheel_: 3 - 5 / 24, late: 2}
    assert fixes(ages, known) == ({"1.1": "CVE-2026-1 in 1.0"}, ["1.0"])
    walk = Walk(
        LINUX,
        [Upstream("pypi", "https://p/", ("lib",))],
        cooldown=Cooldown(7),
        now=NOW,
        sdists="always",
    )
    key = Key("pypi", "lib")
    for q in walk.questions():
        walk.feed_page(q.key, page("lib", ages), fixes={Version("1.1"): "CVE-2026-1 in 1.0"})
        break
    p = walk.projects[key]
    assert [f.filename for f in p.available[Version("1.1")]] == [wheel_, sdist_]
    assert [f.filename for f in p.cooling[Version("1.1")]] == [late]
    # The source archive passes with its release even where a wheel for every target came
    # too late to, and a source archive would not be mirrored beside such a wheel.
    ages = {"1.0": 400, sdist_: 3, wheel_: 2}
    assert fixes(ages, known) == ({"1.1": "CVE-2026-1 in 1.0"}, ["1.0"])
    walk = walked(["lib"], {"lib": ages}, Cooldown(7), fixes={Version("1.1"): "CVE-2026-1 in 1.0"})
    assert [f.filename for f in walk.projects[key].kept[Version("1.1")]] == [sdist_]
    # Once the mirror serves a file of the version, nothing more of it passes early, not
    # even a file that came within hours of the first.
    ages = {"1.0": 400, sdist_: 3, wheel_: 3 - 5 / 24}
    assert fixes(ages, known, held=[sdist_]) == ({}, [])
    walk = walked(
        ["lib"],
        {"lib": ages},
        Cooldown(7),
        held=[sdist_],
        fixes={Version("1.1"): "CVE-2026-1 in 1.0"},
    )
    assert [f.filename for f in walk.projects[key].kept[Version("1.1")]] == [sdist_]
    assert [f.filename for f in walk.projects[key].cooling[Version("1.1")]] == [wheel_]
    # Long after the release nothing is even asked: the version has no file of it waiting.
    assert fixes({"1.0": 400, sdist_: 60, wheel_: 60, late: 1}, known) == ({}, [])
    assert fixes({"1.0": 400, sdist_: 60, wheel_: 60, late: None}, known) == ({}, [])


def test_an_ordinary_release_is_asked_about_and_waits():
    found, asked = fixes({"1.0": 400, "1.1": 2}, {"1.0": [advisory("0.9")]})
    assert found == {} and asked == ["1.0"]


def test_nothing_is_asked_when_nothing_waits_or_nothing_came_before():
    assert fixes({"1.0": 400, "1.1": 8}, {}) == ({}, [])
    assert fixes({"1.0": 2}, {}) == ({}, [])
    assert fixes({"1.0": 400, "1.1": 2}, {}, held=[named("lib", "1.1")]) == ({}, [])


def test_advisories_are_read_from_pypi_and_a_withdrawn_one_counts_for_nothing():
    body = b"""{"vulnerabilities": [
      {"id": "GHSA-aaaa", "aliases": ["CVE-2026-1"], "fixed_in": ["1.1", "not a version"],
       "withdrawn": null},
      {"id": "PYSEC-1", "aliases": [], "fixed_in": ["1.2"], "withdrawn": "2026-12-01T00:00:00Z"},
      {"aliases": ["no id"], "fixed_in": ["1.3"]}, "nonsense"]}"""
    (only,) = parse_advisories(body)
    assert only == Advisory("GHSA-aaaa", ("CVE-2026-1",), frozenset({Version("1.1")}))
    assert only.name == "CVE-2026-1"
    for broken in (b"", b"<html>", b"[]", b'{"vulnerabilities": 7}', b'{"info": {}}'):
        assert parse_advisories(broken) == []
    for field in ('"fixed_in": 7', '"aliases": 7', '"fixed_in": {"1.1": 1}', '"aliases": "CVE"'):
        body = b'{"vulnerabilities": [{"id": "GHSA-aaaa", %s}]}' % field.encode()
        assert parse_advisories(body) == []


# ------------------------------------------------------------------ whole syncs


def aged(index: Index, ages: dict[str, float | None]) -> Index:
    for name, age in ages.items():
        if age is not None:
            index.uploaded[name] = ago(age)
    return index


def pypi(ages=(("1.0", 400), ("1.1", 2))) -> Index:
    index = Index("pypi.test")
    index.add("lib", *(wheel("lib", v) for v, _ in ages))
    return aged(index, {named("lib", v): age for v, age in ages})


def sync(cfg, *indexes, now=NOW):
    async def go():
        async with Net(
            cfg.state / "cache", rate=1e6, transport=transport(*indexes), backoff=0
        ) as net:
            m = Mirror(cfg, net, now=now)
            await m.explore()
            return m, await m.publish()

    return asyncio.run(go())


def stale(cfg):
    """Let the ten-minute freshness window of every cached page pass."""
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))


def test_a_sync_leaves_a_new_release_out_and_a_later_one_takes_it(tmp_path):
    cfg, index = config(tmp_path, '"lib"', WEEK), pypi()
    m, outcome = sync(cfg, index)
    assert set(listed(cfg, "lib")) == {named("lib", "1.0")} and not outcome.failed
    assert listed(cfg, "lib")[named("lib", "1.0")]["upload-time"] == ago(400)
    assert report.notes(m.walk)["Waiting for the cool-down"] == [
        "pypi/lib 1.1: 1 file, until 2027-01-02 12:00 UTC"
    ]
    assert not any("/pypi/" in line for line in index.log)  # pypi.test is not PyPI: nothing asked
    stale(cfg)
    m, outcome = sync(cfg, index, now=NOW + timedelta(days=5, minutes=1))
    assert set(listed(cfg, "lib")) == {named("lib", "1.0"), named("lib", "1.1")}
    assert outcome.downloaded == 1 and not m.walk.projects[Key("pypi", "lib")].cooling


def test_a_security_fix_is_taken_at_once_and_said_to_be_one(tmp_path):
    cfg, index = config(tmp_path, '"lib"', ADVISORIES + WEEK), pypi()
    index.advisories["lib", "1.0"] = [
        {"id": "GHSA-aaaa", "aliases": ["CVE-2026-1"], "fixed_in": ["1.1"], "withdrawn": None},
        {"id": "PYSEC-9", "aliases": ["CVE-2026-1"], "fixed_in": ["1.1"], "withdrawn": None},
    ]
    m, _ = sync(cfg, index)
    assert set(listed(cfg, "lib")) == {named("lib", "1.0"), named("lib", "1.1")}
    assert [line for line in index.log if "/pypi/" in line] == ["GET /pypi/lib/1.0/json"]
    said = report.notes(m.walk)
    assert said["Taken inside the cool-down, because they fix a published vulnerability"] == [
        "pypi/lib 1.1: fixes CVE-2026-1 in 1.0"
    ]
    assert said["Waiting for the cool-down"] == []


def test_a_fix_the_mirror_took_does_not_pass_again_when_its_files_are_taken_down(tmp_path):
    """Taking every file of a version down must not make the version new to the mirror."""
    cfg, index = config(tmp_path, '"lib"', ADVISORIES + WEEK), pypi()
    index.advisories["lib", "1.0"] = [{"id": "GHSA-aaaa", "fixed_in": ["1.1"]}]
    sync(cfg, index)
    assert named("lib", "1.1") in listed(cfg, "lib")
    del index.projects["lib"][named("lib", "1.1")]
    other = "lib-1.1-1-py3-none-any.whl"  # the version again, under a name not used before
    index.add("lib", (other, wheel("lib", "1.1", pad=64)[1]))
    index.uploaded[other] = ago(0.01)
    stale(cfg)
    index.log.clear()
    _, outcome = sync(cfg, index, now=NOW + timedelta(hours=1))
    assert set(listed(cfg, "lib")) == {named("lib", "1.0"), named("lib", "1.1")}
    assert outcome.downloaded == 0 and not any("/pypi/" in line for line in index.log)
    # A mirror that never had the version cannot know, and takes it for the release.
    (tmp_path / "fresh").mkdir()
    fresh = config(tmp_path / "fresh", '"lib"', ADVISORIES + WEEK)
    sync(fresh, index, now=NOW + timedelta(hours=1))
    assert other in listed(fresh, "lib")


def test_a_fix_the_mirror_took_does_not_pass_again_when_a_prune_removed_it(tmp_path):
    """The pages no longer name the version, and it still passed its cool-down once."""
    cfg, index = config(tmp_path, '"lib"', ADVISORIES + WEEK), pypi([("1.0", 400)])
    first = wheel("lib", "1.1", tag="cp312-none-any")
    index.add("lib", first)
    index.uploaded[first[0]] = ago(2)
    index.advisories["lib", "1.0"] = [{"id": "GHSA-aaaa", "fixed_in": ["1.1"]}]
    sync(cfg, index)
    assert first[0] in listed(cfg, "lib")
    record = cfg.mirror / "current/pypi/fixes.json"
    assert json.loads(record.read_bytes()) == {"lib": ["1.1"]}
    # Python 3.12 leaves the targets, and with it the only file of 1.1 the mirror has.
    toml = tmp_path / "castorwheel.toml"
    toml.write_text(toml.read_text().replace('python = ["3.12", "3.13"]', 'python = ["3.13"]'))
    cfg = load(toml)
    prune.remove(cfg.mirror, cfg.targets)
    assert set(listed(cfg, "lib")) == {named("lib", "1.0")}
    assert json.loads(record.read_bytes()) == {"lib": ["1.1"]}
    # The version again, as if it were released now, in a file the targets left can install.
    del index.projects["lib"][first[0]]
    index.add("lib", wheel("lib", "1.1", pad=64))
    index.uploaded[named("lib", "1.1")] = ago(0.01)
    stale(cfg)
    index.log.clear()
    m, outcome = sync(cfg, index, now=NOW + timedelta(hours=1))
    assert set(listed(cfg, "lib")) == {named("lib", "1.0")}
    assert outcome.downloaded == 0 and not any("/pypi/" in line for line in index.log)
    assert report.notes(m.walk)["Waiting for the cool-down"] == [
        "pypi/lib 1.1: 1 file, until 2027-01-04 11:45 UTC"
    ]
    # Once the cool-down is over it is taken like any other file, and the record stays.
    stale(cfg)
    sync(cfg, index, now=NOW + timedelta(days=8))
    assert named("lib", "1.1") in listed(cfg, "lib")
    assert json.loads(record.read_bytes()) == {"lib": ["1.1"]}


def test_security_fixes_can_be_made_to_wait_like_everything_else(tmp_path):
    cfg, index = config(tmp_path, '"lib"', ADVISORIES + WEEK + "security-fixes = false\n"), pypi()
    index.advisories["lib", "1.0"] = [{"id": "GHSA-aaaa", "fixed_in": ["1.1"]}]
    sync(cfg, index)
    assert set(listed(cfg, "lib")) == {named("lib", "1.0")}
    assert not any("/pypi/" in line for line in index.log)


def test_advisories_that_cannot_be_fetched_let_nothing_through_and_fail_nothing(tmp_path):
    cfg, index = config(tmp_path, '"lib"', ADVISORIES + WEEK), pypi()
    index.advisories["lib", "1.0"] = [{"id": "GHSA-aaaa", "fixed_in": ["1.1"]}]
    index.refuse["advisories"] = 99
    _, outcome = sync(cfg, index)
    assert set(listed(cfg, "lib")) == {named("lib", "1.0")} and not outcome.failed
    index.refuse.clear()
    sync(cfg, index)  # the next sync asks again
    assert set(listed(cfg, "lib")) == {named("lib", "1.0"), named("lib", "1.1")}


def test_what_was_mirrored_stays_and_is_still_followed_when_the_cool_down_is_raised(tmp_path):
    cfg, index = config(tmp_path, '"lib"'), pypi()
    sync(cfg, index)
    assert len(listed(cfg, "lib")) == 2
    cfg = config(tmp_path, '"lib"', WEEK)
    stale(cfg)
    m, outcome = sync(cfg, index)
    assert len(listed(cfg, "lib")) == 2 and not outcome.switched
    assert sorted(map(str, m.walk.projects[Key("pypi", "lib")].kept)) == ["1.0", "1.1"]


def test_a_file_put_under_a_name_the_mirror_serves_is_a_new_upload_and_waits(tmp_path):
    """Some indexes let a file be replaced. The mirror keeps serving the one it has."""
    cfg, index = config(tmp_path, '"lib"', WEEK), pypi((("1.0", 400),))
    sync(cfg, index)
    before = listed(cfg, "lib")[named("lib", "1.0")]
    index.add("lib", wheel("lib", "1.0", pad=64))  # other content, same name
    index.uploaded[named("lib", "1.0")] = ago(1)
    stale(cfg)
    index.log.clear()
    m, outcome = sync(cfg, index)
    assert listed(cfg, "lib")[named("lib", "1.0")] == before and outcome.downloaded == 0
    assert not any(line.startswith("GET /lib/") for line in index.log)
    assert [str(v) for v in m.walk.projects[Key("pypi", "lib")].cooling] == ["1.0"]


def test_an_upload_time_that_is_not_text_is_no_upload_time():
    """A page can hold anything there. Without a cool-down it must not matter at all."""
    odd = Page("lib", [File(named("lib", "1"), "https://f/1", upload_time=1798441759)])  # type: ignore[arg-type]
    for cooldown, expected in ((Cooldown(), ["1"]), (Cooldown(7), [])):
        walk = Walk(LINUX, [Upstream("pypi", "https://p/", ("lib",))], cooldown=cooldown, now=NOW)
        for q in walk.questions():
            walk.feed_page(q.key, odd)
            break
        assert [str(v) for v in walk.projects[Key("pypi", "lib")].available] == expected


def test_an_index_and_a_package_can_have_a_cool_down_of_their_own(tmp_path):
    more = PYTORCH + "cooldown-days = 0\n" + WEEK + "[cooldown.packages]\nOwn_Lib = 0\n"
    cfg = config(tmp_path, '"lib", "own-lib"', more)
    assert cfg.cooldown == Cooldown(7, {"pt": 0}, {"own-lib": 0}, True)
    index = pypi()
    index.add("own-lib", wheel("own-lib", "1.0"))  # no upload time at all
    torch = Index("pt.test", "html")
    torch.add("torch", wheel("torch", "2.0"), wheel("torch", "2.1"))
    sync(cfg, index, torch)
    assert set(listed(cfg, "lib")) == {named("lib", "1.0")}
    assert len(listed(cfg, "own-lib")) == 1 and len(listed(cfg, "torch", "pt")) == 2


def test_an_index_that_dates_its_files_in_html_is_held_to_the_cool_down(tmp_path):
    """PyTorch's pages are HTML and carry data-upload-time."""
    cfg = config(tmp_path, '"lib"', PYTORCH + WEEK)
    torch = Index("pt.test", "html")
    torch.add("torch", wheel("torch", "2.0"), wheel("torch", "2.1"))
    aged(torch, {named("torch", "2.0"): 30, named("torch", "2.1"): 1})
    sync(cfg, pypi(), torch)
    assert set(listed(cfg, "torch", "pt")) == {named("torch", "2.0")}


def test_only_pypi_is_asked_about_vulnerabilities_unless_an_address_is_given(tmp_path):
    """The question carries the package's name, which a private index may not want told."""
    assert config(tmp_path, '"lib"').upstreams[0].advisories == ""
    public = "[upstream.pypi]\nurl = 'https://pypi.org/simple'\n"
    pt = PYTORCH.replace("pt.test", "pypi.org.example")
    targets = "[targets]\npython = ['3.13']\nplatforms = ['windows-amd64']\n"
    (tmp_path / "castorwheel.toml").write_text(targets + public + pt)
    first, second = load(tmp_path / "castorwheel.toml").upstreams
    assert (first.advisories, second.advisories) == ("https://pypi.org/pypi/", "")
    (tmp_path / "castorwheel.toml").write_text(targets + public + 'advisories = ""\n')
    assert load(tmp_path / "castorwheel.toml").upstreams[0].advisories == ""


@pytest.mark.parametrize(
    "setting, said",
    [
        ('[cooldown]\ndays = "7"', "[cooldown] days must be a number of days"),
        ("[cooldown]\ndays = -1", "[cooldown] days must be a number of days"),
        ("[cooldown]\ndays = true", "[cooldown] days must be a number of days"),
        ("[cooldown]\nweeks = 1", "unknown setting in [cooldown]: weeks"),
        ('[cooldown]\nsecurity-fixes = "yes"', "security-fixes is true or false"),
        ('[cooldown]\npackages = ["lib"]', "[cooldown.packages] takes a number of days"),
        ('[cooldown.packages]\nlib = "0"', "[cooldown.packages] lib must be a number of days"),
        (
            "[upstream.other]\nurl='https://o.test/'\nowns=['o']\ncooldown-days = []",
            "[upstream.other] cooldown-days must be a number of days",
        ),
        (
            "[upstream.other]\nurl='https://o.test/'\nowns=['o']\nadvisories = 'pypi.org'",
            "[upstream.other] advisories must be an address",
        ),
    ],
)
def test_a_mistyped_cool_down_is_a_named_mistake(tmp_path, setting, said):
    with pytest.raises(ConfigError) as error:
        config(tmp_path, '"lib"', "\n" + setting + "\n")
    assert said in str(error.value)


def test_a_cool_down_written_as_one_number_is_a_named_mistake(tmp_path):
    (tmp_path / "castorwheel.toml").write_text("cooldown = 7\n" + TOML.format(packages='"lib"'))
    with pytest.raises(ConfigError, match=r"\[cooldown\] must be a table of settings"):
        load(tmp_path / "castorwheel.toml")


def test_a_source_archive_inside_the_cool_down_is_not_fetched_to_be_read(tmp_path):
    """Nothing of a waiting release is downloaded, not even to learn what it needs."""
    cfg, index = config(tmp_path, '"lib"', WEEK), Index("pypi.test")
    index.add(
        "lib", wheel("lib", "1.0"), sdist("lib", "2.0", {"PKG-INFO": "Metadata-Version: 2.2\n"})
    )
    aged(index, {named("lib", "1.0"): 400, "lib-2.0.tar.gz": 1})
    sync(cfg, index)
    assert not any("lib-2.0" in line for line in index.log)


def test_plan_and_sync_say_what_is_waiting_and_until_when(run):  # noqa: F811
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1.0"), wheel("lib", "1.1"))
    new = datetime.now(UTC) - timedelta(days=2)
    index.uploaded.update({named("lib", "1.0"): ago(400), named("lib", "1.1"): new.isoformat()})
    toml = TOML.format(packages='"lib"') + WEEK
    line = f"pypi/lib 1.1: 1 file, until {new + timedelta(days=7):%Y-%m-%d %H:%M} UTC"
    for command in ("plan", "sync"):
        result = run(command, index=index, toml=toml)
        assert result.exit_code == 0
        assert f"Waiting for the cool-down (1):\n  {line}" in result.stdout
    as_json = run("plan", "--json", index=index, toml=toml)
    assert json.loads(as_json.stdout)["notes"]["Waiting for the cool-down"] == [line]
    assert sorted(p.name for p in (run.mirror / "pypi" / "files").glob("*/*/*.whl")) == [
        named("lib", "1.0")
    ]


def test_a_dated_file_is_said_to_wait_beside_one_the_index_gives_no_time_for(tmp_path):
    """Issue 34. The wheel with a date has a day it is through, whatever the other lacks."""
    cfg = config(tmp_path, '"lib"', WEEK)
    index = pypi()
    index.add("lib", wheel("lib", "1.1", tag="cp313-cp313-win_amd64"))
    mirror, _ = sync(cfg, index)
    notes = report.notes(mirror.walk)
    undated = next(
        lines for heading, lines in notes.items() if heading.startswith("Waiting because")
    )
    assert undated == ["pypi/lib: 1 file"]
    assert notes["Waiting for the cool-down"] == [
        "pypi/lib 1.1: 1 file, until 2027-01-02 12:00 UTC"
    ]


def test_a_deadline_is_said_in_utc_whatever_zone_the_index_wrote_the_upload_in(tmp_path):
    """Issue 34. Eight in the evening at +08:00 is noon, and noon is what is called UTC."""
    cfg = config(tmp_path, '"lib"', WEEK)
    index = pypi()
    index.uploaded[named("lib", "1.1")] = "2026-12-26T20:00:00+08:00"
    mirror, _ = sync(cfg, index)
    assert report.notes(mirror.walk)["Waiting for the cool-down"] == [
        "pypi/lib 1.1: 1 file, until 2027-01-02 12:00 UTC"
    ]
    # The day a gap closes is a day in UTC too: at +08:00 this upload is on the 27th.
    walk = Walk(LINUX, [Upstream("pypi", "https://p/", ("lib>=2",))], cooldown=Cooldown(7), now=NOW)
    (q,) = walk.questions()
    late = File(named("lib", "2"), "https://f/2", upload_time="2026-12-27T07:00:00+08:00")
    walk.feed_page(q.key, Page("lib", [late]))
    assert walk.gaps()[0][2].endswith("inside its cool-down until 2027-01-02")


def test_a_waiting_file_for_other_patch_releases_than_the_requirement_is_not_waited_for():
    """Review of #37. The requirement is for 3.13.2 and the wheel for 3.13.4 onwards. No
    wait brings that client anything, which is for `unavailable` to say."""
    asked = "lib; python_full_version == '3.13.2'"
    on_313 = "python 3.13 on ubuntu-24.04-x86_64"

    def fed(*files):
        walk = Walk(
            LINUX, [Upstream("pypi", "https://p/", (asked,))], cooldown=Cooldown(7), now=NOW
        )
        (q,) = walk.questions()
        walk.feed_page(q.key, Page("lib", list(files)))
        return walk

    late = File(named("lib", "1"), "https://f/1", requires_python=">=3.13.4", upload_time=ago(2))
    walk = fed(late)
    assert walk.gaps() == [] and walk.unavailable()["pypi"] == {asked: [on_313]}
    # One that the client can install is waited for, though an older file is through
    # that it cannot install.
    for first in (late, replace(late, upload_time=ago(30))):
        walk = fed(first, File(named("lib", "2"), "https://f/2", upload_time=ago(3)))
        (gap,) = walk.gaps()
        said = f"the configuration for {on_313}. 2 would do, and is inside its cool-down"
        assert gap[2] == f"{said} until 2027-01-01"
        assert walk.unavailable()["pypi"] == {}


def two_pythons(tmp_path, ages, now=NOW):
    """`app==1.0` for Python 3.12 and 3.13 on Windows. {tag, or "" for the source archive:
    its age in days, or None for no upload time}. Gives the configuration and the gaps."""
    tmp_path.mkdir(exist_ok=True)
    cfg = config(tmp_path, '"app==1.0"', WEEK)
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], ["windows-amd64"]))
    index = Index("pypi.test")
    for tag, age in ages.items():
        made = wheel("app", "1.0", tag=tag) if tag else sdist("app", "1.0", {"PKG-INFO": ""})
        index.add("app", made)
        aged(index, {made[0]: age})
    stale(cfg)
    mirror, done = sync(cfg, index, now=now)
    assert not done.failed
    return cfg, report.notes(mirror.walk)["Requirements nothing in the mirror can satisfy"]


OLD, NEW = "cp312-cp312-win_amd64", "cp313-cp313-win_amd64"
ON_313 = "pypi/app==1.0, needed by the configuration for python 3.13 on windows-amd64. "
ON_313 += "1.0 would do, and is inside its cool-down"


def test_a_target_whose_only_wheel_is_waiting_is_a_gap_though_another_target_is_served(tmp_path):
    """Issue 33. The release is mirrored for 3.12, and 3.13 has a date of its own."""
    cfg, gaps = two_pythons(tmp_path, {OLD: 30, NEW: 2})
    assert gaps == [f"{ON_313} until 2027-01-02"]
    assert list(listed(cfg, "app")) == [f"app-1.0-{OLD}.whl"]
    assert [c.target.python for c in verify.cases(cfg) if c.problem] == ["3.13"]
    # The wait over, the next sync takes the wheel, and nothing is left to say.
    cfg, gaps = two_pythons(tmp_path, {OLD: 30, NEW: 2}, now=NOW + timedelta(days=8))
    assert gaps == [] and len(listed(cfg, "app")) == 2
    assert not any(c.problem or c.skipped for c in verify.cases(cfg))


def test_a_waiting_target_is_served_from_the_day_its_first_file_is_through(tmp_path):
    """A source archive six days old stands in tomorrow, four days before the wheel."""
    _, gaps = two_pythons(tmp_path, {OLD: 30, NEW: 2, "": 6})
    assert gaps == [f"{ON_313} until 2026-12-29"]


def test_a_waiting_target_with_no_upload_time_to_go_by_is_said_to_have_none(tmp_path):
    _, gaps = two_pythons(tmp_path, {OLD: 30, NEW: None})
    assert gaps == [f"{ON_313}, with no upload time to go by"]


def test_a_target_upstream_has_nothing_for_is_not_said_to_be_waiting(tmp_path):
    """What no wait will bring is for `unavailable` to say, and `verify` skips it."""
    cfg, gaps = two_pythons(tmp_path, {OLD: 30})
    assert gaps == []
    assert [c.target.python for c in verify.cases(cfg) if c.skipped] == ["3.13"]
    # A release that waits as a whole is still said once, for every target it is asked on.
    _, gaps = two_pythons(tmp_path / "all", {OLD: 2, NEW: 2})
    assert gaps == [
        "pypi/app==1.0, needed by the configuration. "
        "1.0 would do, and is inside its cool-down until 2027-01-02"
    ]


def test_each_target_has_its_own_day_when_the_whole_release_is_waiting(tmp_path):
    """Review of #37. Nothing is through yet, and the two wheels are through on different days."""
    _, gaps = two_pythons(tmp_path, {OLD: 5, NEW: 2})
    assert gaps == [
        "pypi/app==1.0, needed by the configuration for python 3.12 on windows-amd64. "
        "1.0 would do, and is inside its cool-down until 2026-12-30",
        f"{ON_313} until 2027-01-02",
    ]


def test_a_withdrawn_wheel_does_not_serve_a_target_whose_source_archive_is_waiting(tmp_path):
    """Review of #37. `app` is not met by a withdrawn wheel, so its target is waiting for
    the archive. `app==1.0` names the version, reads the wheel, and waits for nothing."""

    def gaps(packages, where):
        (tmp_path / where).mkdir()
        cfg = config(tmp_path / where, packages, WEEK)
        cfg = replace(cfg, targets=targets.build(["3.13"], ["windows-amd64"]))
        index = Index("pypi.test")
        gone, source = wheel("app", "1.0"), sdist("app", "1.0", {"PKG-INFO": ""})
        index.add("app", gone, source)
        index.yanked.add(gone[0])
        aged(index, {gone[0]: 30, source[0]: 2})
        mirror, _ = sync(cfg, index)
        return report.notes(mirror.walk)["Requirements nothing in the mirror can satisfy"]

    assert gaps('"app"', "any") == [
        "pypi/app, needed by the configuration. "
        "1.0 would do, and is inside its cool-down until 2027-01-02"
    ]
    assert gaps('"app==1.0"', "pinned") == []


def test_a_waiting_requirement_for_some_patch_releases_brings_no_older_version(tmp_path):
    """Review of #37. Only 4 is asked for, and it is waiting. 1 to 3 are open to the patch
    releases the marker leaves out, which is no request for them."""
    cfg = config(tmp_path, "\"app>=4; python_full_version >= '3.13.2'\"", WEEK)
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    index = Index("pypi.test")
    index.add("app", *(wheel("app", v) for v in "1234"))
    aged(index, {named("app", v): 2 if v == "4" else 30 for v in "1234"})
    mirror, done = sync(cfg, index)
    assert not done.failed and not listed(cfg, "app")
    assert report.notes(mirror.walk)["Requirements nothing in the mirror can satisfy"] == [
        "pypi/app>=4, needed by the configuration. "
        "4 would do, and is inside its cool-down until 2027-01-02"
    ]


def test_a_long_history_with_no_upload_times_is_read_in_one_pass(monkeypatch):
    """Each version's first usable file is found from its own files, not from the whole page."""
    calls = 0
    real = walk_module.file_version

    def counting(f):
        nonlocal calls
        calls += 1
        return real(f)

    monkeypatch.setattr(walk_module, "file_version", counting)
    ages = {f"{n}.0": None for n in range(1, 201)}
    walk = walked(["lib"], {"lib": ages}, Cooldown(7))
    assert len(walk.projects[Key("pypi", "lib")].cooling) == 200
    assert calls < 20 * len(ages)  # a few passes over the page, not one for each version
