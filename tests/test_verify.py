# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""verify must check what the configuration asks for, on every target, and say what it skipped."""

import asyncio
import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from fake import Index, sdist, wheel
from test_mirror import config, listed, pypi, sync
from typer.testing import CliRunner

from castorwheel import cli, targets, verify
from castorwheel.config import load
from castorwheel.store import Store, generation, snapshot
from castorwheel.verify import NOTHING, UPSTREAM, _renames, cases, resolve

needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")


def outcome(cfg, **options):
    """{(requirement, python, platform): "ok", "failed" or "skipped"}"""
    return {
        (c.requirement, c.target.python, c.target.platform.name): (
            "skipped" if c.skipped else "failed" if c.problem else "ok"
        )
        for c in asyncio.run(resolve(cfg, **options))
    }


def two_builds(tmp_path, a, b, needs="torch>=2"):
    """`trainer` on PyPI needs torch, which two builds own. Each build serves what it is given."""
    main = Index("pypi.test")
    main.add("trainer", wheel("trainer", "1", [needs]))
    indexes = [main]
    more = ""
    for name, torch in (("a", a), ("b", b)):
        more += f'[upstream.{name}]\nurl = "https://{name}.test/simple/"\n'
        more += 'packages = ["torch"]\nowns = ["torch"]\n'
        indexes.append(Index(f"{name}.test"))
        indexes[-1].add("torch", *torch)
    cfg = config(tmp_path, '"trainer"', more)
    sync(cfg, *indexes)
    return cfg


@needs_uv
def test_a_dependency_is_looked_for_on_the_index_that_owns_it(tmp_path):
    cfg = two_builds(tmp_path, [wheel("torch", "2")], [wheel("torch", "2"), wheel("torch", "3")])
    results = asyncio.run(resolve(cfg))  # trainer, and torch on each build, on four targets
    assert len(results) == 12 and not any(c.problem or c.skipped for c in results)


@needs_uv
def test_a_build_that_cannot_meet_the_dependency_is_named(tmp_path):
    cfg = two_builds(tmp_path, [wheel("torch", "2")], [wheel("torch", "1")])
    failed = [c for c in asyncio.run(resolve(cfg)) if c.problem]
    assert [(c.upstream, c.requirement) for c in failed] == [("pypi", "trainer")] * 4
    for c in failed:  # with `a` it resolves, and that build is not blamed
        assert c.problem.startswith("with b: ") and "torch" in c.problem


@needs_uv
def test_one_build_is_never_helped_out_by_another(tmp_path):
    linux = wheel("torch", "2", tag="py3-none-manylinux_2_28_x86_64")
    windows = wheel("torch", "2", tag="py3-none-win_amd64")
    cfg = two_builds(tmp_path, [linux], [windows])
    failed = {
        (c.requirement, c.target.platform.name, c.problem.partition(":")[0])
        for c in asyncio.run(resolve(cfg))
        if c.problem
    }
    assert failed == {
        ("trainer", "windows-amd64", "with a"),
        ("trainer", "ubuntu-24.04-x86_64", "with b"),
    }


@needs_uv
def test_a_failure_that_no_build_can_help_is_said_once(tmp_path):
    cfg = two_builds(tmp_path, [wheel("torch", "2")], [wheel("torch", "2")], needs="absent")
    failed = [c for c in asyncio.run(resolve(cfg)) if c.problem]
    assert len(failed) == 4 and all(c.problem.startswith("with a, b: ") for c in failed)


def test_an_empty_mirror_fails_for_every_requirement_and_target(tmp_path):
    results = asyncio.run(resolve(config(tmp_path, '"app>=1"')))
    assert len(results) == 4 and all(c.problem == NOTHING for c in results)


@needs_uv
def test_a_requirement_changed_after_the_sync_is_checked_as_it_is_now_written(tmp_path):
    cfg = config(tmp_path, '"app>=1"')
    sync(cfg, pypi())
    assert set(outcome(cfg).values()) == {"ok"}
    cfg = config(tmp_path, '"app>=99"')  # the old files are still there, and must not count
    results = asyncio.run(resolve(cfg))
    assert len(results) == 4 and all(c.problem == NOTHING for c in results)


@needs_uv
def test_each_target_is_checked_with_the_release_it_can_use(tmp_path):
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1.0", extras=["old"]), wheel("lib", "2.0", python=">=3.13"))
    cfg = config(tmp_path, '"lib"')
    sync(cfg, index)
    found = outcome(cfg)
    assert {python for _, python, _ in found} == {"3.12", "3.13"}
    assert set(found.values()) == {"ok"}
    # extras are checked on the newest release each target can install
    assert ("lib[old]==1.0", "3.12", "windows-amd64") in found
    assert not any(r.startswith("lib[old]") and python == "3.13" for r, python, _ in found)


@needs_uv
def test_what_upstream_cannot_serve_is_skipped_by_name_and_target_not_passed_over(tmp_path):
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1.0"), wheel("lib", "2.0", python=">=3.13"))
    index.add("nix", wheel("nix", "1.0", tag="py3-none-manylinux_2_28_x86_64"))
    cfg = config(tmp_path, '"lib>=2", "nix"')
    sync(cfg, index)
    found = outcome(cfg)
    assert found["lib>=2", "3.13", "windows-amd64"] == "ok"
    assert found["lib>=2", "3.12", "windows-amd64"] == "skipped"
    assert found["nix", "3.13", "ubuntu-24.04-x86_64"] == "ok"
    assert found["nix", "3.13", "windows-amd64"] == "skipped"
    reasons = {c.skipped for c in cases(cfg) if c.skipped}
    assert reasons == {UPSTREAM}


@needs_uv
def test_a_marker_on_a_configured_requirement_limits_where_it_is_checked(tmp_path):
    index = Index("pypi.test")
    index.add("nix", wheel("nix", "1.0", tag="py3-none-manylinux_2_28_x86_64"))
    cfg = config(tmp_path, "\"nix; sys_platform == 'linux'\"")
    sync(cfg, index)
    found = outcome(cfg)
    assert {platform for _, _, platform in found} == {"ubuntu-24.04-x86_64"}
    assert set(found.values()) == {"ok"}


@needs_uv
def test_a_dependency_missing_from_the_mirror_is_a_failure(tmp_path):
    cfg = config(tmp_path, '"app>=2"')
    sync(cfg, pypi())
    shutil.rmtree(cfg.mirror / "current" / "pypi" / "simple" / "lib")
    results = asyncio.run(resolve(cfg))
    assert results and all(c.problem and "lib" in c.problem for c in results)


@needs_uv
def test_a_marker_that_names_a_patch_release_does_not_empty_the_check(tmp_path):
    """uv resolves for 3.12.0, and would drop a requirement marked for 3.12.1 and later."""
    cfg = config(tmp_path, "\"app>=2; python_full_version >= '3.12.1'\"")
    sync(cfg, pypi())
    assert set(outcome(cfg).values()) == {"ok"}
    shutil.rmtree(cfg.mirror / "current" / "pypi" / "simple" / "lib")
    results = asyncio.run(resolve(cfg))
    assert {c.target.python for c in results} == {"3.12", "3.13"}
    assert all(c.problem and "lib" in c.problem for c in results)


def test_extras_are_read_from_the_wheels_the_target_would_install(tmp_path):
    index = Index("pypi.test")
    index.add(
        "lib",
        wheel("lib", "1.0", tag="py3-none-manylinux_2_17_x86_64"),
        wheel("lib", "1.0", ["colour; extra == 'win'"], extras=["win"], tag="py3-none-win_amd64"),
    )
    index.add("colour", wheel("colour", "1"))
    cfg = config(tmp_path, '"lib"')
    sync(cfg, index)
    found = {(c.requirement, c.target.platform.name) for c in cases(cfg)}
    assert ("lib[win]==1.0", "windows-amd64") in found
    assert ("lib[win]==1.0", "ubuntu-24.04-x86_64") not in found


@needs_uv
def test_every_version_checks_only_versions_the_requirement_accepts(tmp_path):
    cfg = config(tmp_path, '"lib>=2"')
    sync(cfg, pypi())
    found = outcome(cfg, versions=True)
    pins = {r for r, _, _ in found if "==" in r}
    assert pins == {"lib==2.0", "lib==3.0"} and set(found.values()) == {"ok"}


GLIBC = """
[targets]
python = ["3.13"]
platforms = ["ubuntu-24.04-x86_64", "debian-13-x86_64", "ubuntu-26.04-x86_64"]
[upstream.pypi]
url = "https://pypi.test/simple"
packages = [{packages}]
"""
SDR = """
[upstream.sdr]
url = "https://sdr.test/simple"
packages = ["radio"]
owns = ["radio"]
"""


def newer_glibc(tmp_path, packages, more=""):
    """Targets with glibc 2.39, 2.41 and 2.43. uv has a name for the first of these only."""
    (tmp_path / "castorwheel.toml").write_text(GLIBC.format(packages=packages) + more)
    return load(tmp_path / "castorwheel.toml")


def by_platform(cfg, requirement):
    return {
        platform: result
        for (asked, _, platform), result in outcome(cfg).items()
        if asked == requirement
    }


@needs_uv
def test_a_wheel_for_a_glibc_newer_than_uv_can_name_passes_where_the_target_installs_it(tmp_path):
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0", ["lib"], tag="cp313-cp313-manylinux_2_41_x86_64"))
    index.add("lib", wheel("lib", "1.0"))
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    assert by_platform(cfg, "radio") == {
        "ubuntu-24.04-x86_64": "skipped",  # glibc 2.39 has no wheel, and upstream had none
        "debian-13-x86_64": "ok",
        "ubuntu-26.04-x86_64": "ok",
    }


@needs_uv
def test_a_wheel_for_a_glibc_newer_than_the_target_has_still_fails_there(tmp_path):
    index = Index("pypi.test")
    index.add("app", wheel("app", "1.0", ["radio"]))
    index.add("radio", wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_42_x86_64"))
    cfg = newer_glibc(tmp_path, '"app"')
    sync(cfg, index)
    assert by_platform(cfg, "app") == {
        "ubuntu-24.04-x86_64": "failed",
        "debian-13-x86_64": "failed",  # glibc 2.41 cannot install a wheel built for 2.42
        "ubuntu-26.04-x86_64": "ok",
    }


@needs_uv
def test_a_target_falls_back_to_the_newest_version_its_glibc_can_install(tmp_path):
    index = Index("pypi.test")
    index.add("app", wheel("app", "1.0", ["radio>=2"]))
    index.add(
        "radio",
        wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_28_x86_64"),
        wheel("radio", "2.0", tag="cp313-cp313-manylinux_2_41_x86_64"),
        wheel("radio", "3.0", tag="cp313-cp313-manylinux_2_42_x86_64"),
    )
    cfg = newer_glibc(tmp_path, '"app"')
    sync(cfg, index)
    assert by_platform(cfg, "app") == {
        "ubuntu-24.04-x86_64": "failed",  # only radio 1.0 installs on glibc 2.39
        "debian-13-x86_64": "ok",  # radio 2.0, past 3.0 which glibc 2.41 cannot install
        "ubuntu-26.04-x86_64": "ok",
    }


@needs_uv
def test_an_owned_wheel_for_a_newer_glibc_is_found_from_the_default_index(tmp_path):
    main, sdr = Index("pypi.test"), Index("sdr.test")
    main.add("app", wheel("app", "1.0", ["radio>=2"]))
    sdr.add(
        "radio",
        wheel("radio", "2.0+1", ["lib"], tag="cp313-cp313-manylinux_2_41_x86_64"),
        wheel("radio", "2.0+1", ["lib"], tag="cp313-cp313-manylinux_2_41_aarch64"),
    )
    main.add("lib", wheel("lib", "1.0"))
    cfg = newer_glibc(tmp_path, '"app"', SDR)
    sync(cfg, main, sdr)
    assert by_platform(cfg, "app") == {
        "ubuntu-24.04-x86_64": "failed",
        "debian-13-x86_64": "ok",
        "ubuntu-26.04-x86_64": "ok",
    }
    assert by_platform(cfg, "radio")["debian-13-x86_64"] == "ok"


@needs_uv
def test_the_check_for_a_newer_glibc_leaves_the_mirror_and_the_state_as_they_were(tmp_path):
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_41_x86_64"))
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)

    def tree(root):
        return sorted(str(p.relative_to(root)) for p in root.rglob("*"))

    before = tree(cfg.mirror)
    assert by_platform(cfg, "radio")["debian-13-x86_64"] == "ok"
    assert tree(cfg.mirror) == before
    assert not list(cfg.state.glob("verify-*"))


@needs_uv
def test_of_two_wheels_for_newer_glibcs_uv_reads_the_one_the_target_would_install(tmp_path):
    """Wheels of one release can need different things, and a client reads only the one it
    prefers: the wheel for the newest glibc it has."""
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-manylinux_2_41_x86_64"),
        wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_42_x86_64"),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    found = by_platform(cfg, "radio")
    assert found["debian-13-x86_64"] == "failed"  # its wheel needs `ghost`, which nothing has
    assert found["ubuntu-26.04-x86_64"] == "ok"  # glibc 2.43 takes the wheel for 2.42


@needs_uv
def test_a_wheel_for_a_newer_glibc_is_read_before_one_for_the_newest_uv_can_name(tmp_path):
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-manylinux_2_40_x86_64"),
        wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_41_x86_64"),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    assert by_platform(cfg, "radio")["debian-13-x86_64"] == "ok"


@needs_uv
def test_a_newer_glibc_is_checked_from_a_configuration_named_by_a_relative_path(
    tmp_path, monkeypatch
):
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_41_x86_64"))
    newer_glibc(tmp_path, '"radio"')
    monkeypatch.chdir(tmp_path)
    cfg = load(Path("castorwheel.toml"))  # as `castorwheel verify` reads it by default
    assert not cfg.state.is_absolute()
    sync(cfg, index)
    assert by_platform(cfg, "radio")["debian-13-x86_64"] == "ok"


@needs_uv
def test_a_withdrawn_wheel_for_a_newer_glibc_does_not_hide_one_that_is_not(tmp_path):
    index = Index("pypi.test")
    old = wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_40_x86_64")
    new = wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-manylinux_2_41_x86_64")
    index.add("radio", old, new)
    index.yanked.add(new[0])
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    assert by_platform(cfg, "radio")["debian-13-x86_64"] == "ok"


ONE_WHEEL_FOR_TWO = "cp313-cp313-manylinux_2_{0}_x86_64.manylinux_2_{1}_x86_64"
PREFERRED = "cp313-cp313-manylinux_2_{2}_x86_64"
HIGHER_BUILD = "2-cp313-cp313-manylinux_2_{1}_x86_64"
LOWER_BUILD = "1-cp313-cp313-manylinux_2_{2}_x86_64"


@needs_uv
@pytest.mark.parametrize(
    ("platform", "glibc"),
    [
        # uv can name glibc 2.39, so this is what uv itself reads: the wheel for the newest
        # glibc the system has, whatever the other wheel's name or build number
        ("ubuntu-24.04-x86_64", (37, 38, 39)),
        # glibc 2.41 is asked for as 2.40, and has to come to the same
        ("debian-13-x86_64", (39, 40, 41)),
    ],
)
@pytest.mark.parametrize(
    ("older", "newer"), [(ONE_WHEEL_FOR_TWO, PREFERRED), (HIGHER_BUILD, LOWER_BUILD)]
)
def test_the_wheel_for_the_newest_glibc_is_read_whatever_another_wheel_has_for_it(
    tmp_path, platform, glibc, older, newer
):
    """A client goes by the platform first and by the build number last. A wheel for glibc
    2.41 that is shown to uv as one for 2.40 must not lose to a wheel that is for 2.40 and
    has a higher build number, or that is for 2.39 as well."""
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", tag=older.format(*glibc)),
        wheel("radio", "1.0", ["ghost"], tag=newer.format(*glibc)),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    assert by_platform(cfg, "radio")[platform] == "failed"  # its wheel needs `ghost`


@needs_uv
def test_each_python_reads_the_wheel_of_a_release_that_it_would_install(tmp_path):
    """Python 3.13 installs the wheel made for it before one for any Python from 3.12 on,
    whatever glibc each is for. Python 3.12 has only the second."""
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", tag="cp312-abi3-manylinux_2_41_x86_64"),
        wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-manylinux_2_28_x86_64"),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], ["debian-13-x86_64"]))
    sync(cfg, index)
    assert outcome(cfg) == {
        ("radio", "3.12", "debian-13-x86_64"): "ok",
        ("radio", "3.13", "debian-13-x86_64"): "failed",
    }


@needs_uv
def test_a_wheel_under_an_older_name_for_its_glibc_is_read_before_one_for_an_older_glibc(tmp_path):
    """manylinux2014 is glibc 2.17, which a client takes before a wheel for 2.12. The third
    wheel is for another kind of Python, and only makes the release one with a wheel to
    rename."""
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-manylinux2014_x86_64"),
        wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_12_x86_64"),
        wheel("radio", "1.0", tag="cp312-abi3-manylinux_2_41_x86_64"),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    assert set(by_platform(cfg, "radio").values()) == {"failed"}  # with or without a view


@needs_uv
@pytest.mark.parametrize(
    ("platform", "newest"), [("manylinux_2_40_x86_64", 40), ("debian-13-x86_64", 41)]
)
def test_a_release_is_held_to_the_python_its_preferred_wheel_asks_for(tmp_path, platform, newest):
    """uv picks a wheel by its tags and only then looks at Requires-Python, so a release
    whose preferred wheel wants Python 3.13 is of no use to uv on 3.12, though another of
    its wheels would do. pip would install that other one. The check says what uv says,
    and says the same whether uv can name the platform (glibc 2.40) or not (2.41)."""
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", python=">=3.13", tag=f"py3-none-manylinux_2_{newest}_x86_64"),
        wheel("radio", "1.0", python=">=3.12", tag="py3-none-manylinux_2_28_x86_64"),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], [platform]))
    sync(cfg, index)
    assert outcome(cfg) == {
        ("radio", "3.12", platform): "failed",
        ("radio", "3.13", platform): "ok",
    }


@needs_uv
@pytest.mark.parametrize(
    ("platform", "newest"), [("manylinux_2_40_x86_64", 40), ("debian-13-x86_64", 41)]
)
@pytest.mark.parametrize("build", [False, True], ids=["no build number", "a higher build number"])
def test_a_wheel_for_an_older_glibc_that_asks_for_a_newer_python_hides_nothing(
    tmp_path, platform, newest, build
):
    """The wheel for the newest glibc is the one read, and Python 3.12 can install it. The
    other wheel wants Python 3.13. Shown beside the first under the tag of glibc 2.40, it
    would have the same name, or win by its build number."""
    older = ("2-" if build else "") + f"py3-none-manylinux_2_{newest - 1}_x86_64"
    newer = ("1-" if build else "") + f"py3-none-manylinux_2_{newest}_x86_64"
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", python=">=3.13", tag=older),
        wheel("radio", "1.0", python=">=3.12", tag=newer),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], [platform]))
    sync(cfg, index)
    assert len(Store(cfg.mirror, "pypi").entries("radio")) == 2
    assert set(outcome(cfg).values()) == {"ok"}


@needs_uv
@pytest.mark.parametrize("first", [True, False])
def test_of_two_wheels_alike_to_the_target_uv_reads_the_same_one_through_a_view(
    tmp_path, monkeypatch, first
):
    """Both wheels have glibc 2.40 as their best tag and no build number. Whichever uv
    reads when asked about 2.40 itself, it must read when asked about 2.39 through a view."""
    lower, higher = "manylinux_2_39_x86_64", "manylinux_2_40_x86_64"
    tags = [lower + "." + higher, higher] if first else [higher, higher + "." + lower]
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-" + tags[0]),
        wheel("radio", "1.0", tag="cp313-cp313-" + tags[1]),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    as_it_is = outcome(cfg)
    monkeypatch.setattr(verify, "UV_GLIBC", (2, 39))
    monkeypatch.setattr(targets, "UV_GLIBC", (2, 39))
    assert outcome(cfg) == as_it_is


@needs_uv
def test_a_wheel_for_another_python_does_not_change_which_of_two_alike_is_read(tmp_path):
    """The third wheel is for a newer glibc than uv can name, so the release gets a view.
    Python 3.13 still reads the first of its own two wheels, which needs `ghost`."""
    index = Index("pypi.test")
    both = "cp313-cp313-manylinux_2_38_x86_64.manylinux_2_39_x86_64"
    index.add(
        "radio",
        wheel("radio", "1.0", ["ghost"], tag=both),
        wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_39_x86_64"),
    )
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    before = outcome(cfg)
    assert set(before.values()) == {"failed"}
    index.add("radio", wheel("radio", "1.0", tag="cp312-abi3-manylinux_2_41_x86_64"))
    sync(replace(cfg, state=tmp_path / "other-state"), index)
    assert len(Store(cfg.mirror, "pypi").entries("radio")) == 3
    assert outcome(cfg) == before


def test_only_the_wheels_one_target_chooses_between_are_renamed_or_left_out():
    def named(*tags, version="1.0"):
        return [f"radio-{version}-{tag}.whl" for tag in tags]

    for_313 = named("cp313-cp313-manylinux_2_41_x86_64", "cp313-cp313-manylinux_2_40_x86_64")
    for_312 = named("cp312-cp312-manylinux_2_41_x86_64")
    for_neither = named(
        "cp313-cp313-manylinux_2_42_x86_64",  # a newer glibc than the system has
        "cp313-cp313-manylinux_2_41_aarch64",
    )
    # a release with nothing to rename: uv orders these as the target does
    older = named(
        "cp313-cp313-manylinux_2_39_x86_64", "cp313-cp313-manylinux_2_40_x86_64", version="0.9"
    )
    names = [*for_313, *for_312, *for_neither, *older, "radio-1.0.tar.gz"]
    files = [{"filename": name, "yanked": False} for name in names]
    debian = targets.Platform.parse("debian-13-x86_64")
    assert _renames(targets.Target("3.13", debian), files) == {
        for_313[0]: "radio-1.0-cp313-cp313-manylinux_2_40_x86_64.whl",
        for_313[1]: None,
    }
    assert _renames(targets.Target("3.12", debian), files) == {
        for_312[0]: "radio-1.0-cp312-cp312-manylinux_2_40_x86_64.whl"
    }
    assert _renames(targets.Target("3.11", debian), files) == {}
    # the Python a wheel asks for has no part in it: uv reads that from the wheel it picked
    files[0]["requires-python"] = ">=3.14"
    assert set(_renames(targets.Target("3.13", debian), files)) == set(for_313)


def test_of_wheels_alike_to_the_target_the_first_on_the_page_is_the_one_shown():
    both = "radio-1.0-cp313-cp313-manylinux_2_39_x86_64.manylinux_2_40_x86_64.whl"
    one = "radio-1.0-cp313-cp313-manylinux_2_40_x86_64.whl"
    other = "radio-1.0-cp312-abi3-manylinux_2_41_x86_64.whl"  # what gives the release a view
    target = targets.Target("3.13", targets.Platform.parse("debian-13-x86_64"))
    for first, second in ((both, one), (one, both)):
        files = [{"filename": name, "yanked": False} for name in (first, second, other)]
        assert _renames(target, files) == {second: None, other: None}


def test_a_withdrawn_wheel_that_would_be_read_is_shown_beside_the_one_that_stands():
    """A requirement that names the version with `==` reads the withdrawn wheel, and any
    other reads the next one. uv decides which, so it is shown both, and the second under
    a tag that cannot be preferred to the first's."""
    names = [
        "radio-1.0-cp313-cp313-manylinux_2_41_x86_64.whl",
        "radio-1.0-cp313-cp313-manylinux_2_40_x86_64.whl",
        "radio-1.0-cp313-cp313-manylinux_2_28_x86_64.whl",
    ]
    target = targets.Target("3.13", targets.Platform.parse("debian-13-x86_64"))
    files = [{"filename": name, "yanked": False} for name in names]
    files[0]["yanked"] = "it crashes"
    assert _renames(target, files) == {
        names[0]: "radio-1.0-cp313-cp313-manylinux_2_40_x86_64.whl",
        names[1]: "radio-1.0-cp313-cp313-manylinux_2_39_x86_64.whl",
        names[2]: None,
    }
    files[1]["yanked"] = True  # the wheel for 2.28 is then the one that stands
    assert _renames(target, files) == {names[0]: names[1], names[1]: None}
    files[2]["yanked"] = True  # none stands: the one that would be read, alone
    assert _renames(target, files) == {names[0]: names[1], names[1]: None, names[2]: None}


@needs_uv
@pytest.mark.parametrize(
    ("withdrawn", "standing"),
    [
        ("cp313-cp313-manylinux_2_40_x86_64", "cp313-cp313-manylinux_2_28_x86_64"),
        ("1-cp313-cp313-manylinux_2_40_x86_64", "2-cp313-cp313-manylinux_2_40_x86_64"),
        ("2-cp313-cp313-manylinux_2_40_x86_64", "1-cp313-cp313-manylinux_2_40_x86_64"),
        (
            "cp313-cp313-manylinux_2_40_x86_64",
            "cp313-cp313-manylinux_2_39_x86_64.manylinux_2_40_x86_64",
        ),
        (
            "cp313-cp313-manylinux_2_39_x86_64.manylinux_2_40_x86_64",
            "cp313-cp313-manylinux_2_40_x86_64",
        ),
        ("2-cp313-cp313-manylinux_2_39_x86_64", "1-cp313-cp313-manylinux_2_40_x86_64"),
    ],
)
def test_a_withdrawn_wheel_counts_through_a_view_as_it_does_to_uv_itself(
    tmp_path, monkeypatch, withdrawn, standing
):
    """The withdrawn wheel needs `ghost`, which nothing has. Whether uv reads it depends on
    the two wheels and on whether the requirement names the version. Whatever uv says when
    asked about glibc 2.40 itself, it must say when asked about 2.39 through a view."""
    index = Index("pypi.test")
    gone = wheel("radio", "1.0", ["ghost"], tag=withdrawn)
    index.add("radio", gone, wheel("radio", "1.0", tag=standing))
    index.yanked.add(gone[0])
    cfg = newer_glibc(tmp_path, '"radio", "radio==1.0"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    as_it_is = outcome(cfg)
    assert as_it_is["radio", "3.13", "manylinux_2_40_x86_64"] == "ok"
    monkeypatch.setattr(verify, "UV_GLIBC", (2, 39))
    monkeypatch.setattr(targets, "UV_GLIBC", (2, 39))
    assert outcome(cfg) == as_it_is


@needs_uv
def test_a_requirement_that_names_the_version_reads_a_withdrawn_wheel_for_a_newer_glibc(
    tmp_path,
):
    index = Index("pypi.test")
    gone = wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-manylinux_2_41_x86_64")
    index.add("radio", gone, wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_28_x86_64"))
    index.yanked.add(gone[0])
    cfg = newer_glibc(tmp_path, '"radio", "radio==1.0"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["debian-13-x86_64"]))
    sync(cfg, index)
    assert outcome(cfg) == {
        ("radio", "3.13", "debian-13-x86_64"): "ok",  # the wheel for 2.28, which stands
        ("radio==1.0", "3.13", "debian-13-x86_64"): "failed",  # the withdrawn one, with `ghost`
    }


def uv_itself(cfg, tmp_path, *lines, python="3.13"):
    """Whether uv resolves these lines from the mirror, asked about glibc 2.40 on Python 3.13."""
    index = (Store(cfg.mirror, "pypi").live / "simple").resolve().as_uri()
    options = ["-q", "--offline", "--no-config", "--no-header", "--no-python-downloads"]
    target = ["--python-version", python, "--python-platform", "x86_64-manylinux_2_40"]
    asked = subprocess.run(
        ["uv", "pip", "compile", "-", *options, *target, "--default-index", index],
        input="\n".join(lines),
        text=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "UV_CACHE_DIR": str(tmp_path / "uv-itself")},
    )
    return asked.returncode == 0


def only_withdrawn(tmp_path, packages, platform="manylinux_2_40_x86_64", **made):
    """A mirror whose one wheel of `radio`, of version 1.0 and with the extra `x`, is withdrawn."""
    cfg = newer_glibc(tmp_path, packages)
    cfg = replace(cfg, targets=targets.build(["3.13"], [platform]))
    glibc = cfg.targets[0].platform.glibc
    made = {"extras": ["x"], "tag": f"cp313-cp313-manylinux_{glibc[0]}_{glibc[1]}_x86_64"} | made
    index = Index("pypi.test")
    gone = wheel("radio", "1.0", **made)
    index.add("radio", gone)
    index.yanked.add(gone[0])
    sync(cfg, index)
    assert [e["yanked"] for e in Store(cfg.mirror, "pypi").entries("radio")] == [True]
    return cfg


@needs_uv
@pytest.mark.parametrize("platform", ["manylinux_2_40_x86_64", "debian-13-x86_64"])
def test_a_requirement_that_names_the_version_passes_on_a_wheel_that_is_withdrawn(
    tmp_path, platform
):
    """Issue 20. uv resolves `radio==1.0` from this mirror, so the check has to pass, on a
    glibc uv has a name for and on one it reads through a view."""
    cfg = only_withdrawn(tmp_path, '"radio==1.0"', platform)
    assert uv_itself(cfg, tmp_path, "radio==1.0") or platform == "debian-13-x86_64"
    assert outcome(cfg) == {
        ("radio==1.0", "3.13", platform): "ok",
        ("radio[x]==1.0", "3.13", platform): "ok",
    }


@needs_uv
@pytest.mark.parametrize(
    "requirement",
    [
        "radio==1.0",
        "radio==1.0.0",
        "radio===1.0",
        "radio[x]==1.0",
        "radio==1.0 ; python_version >= '3'",
        "radio",
        "radio==1.*",
        "radio~=1.0",
        "radio>=1.0,<=1.0",
        "radio==1.0,>=0.5",
    ],
)
def test_a_withdrawn_wheel_counts_for_the_requirements_uv_reads_it_for(tmp_path, requirement):
    """Only a requirement that is one `==` or `===` and no more names the version. For every
    other, the mirror has nothing, as before."""
    cfg = only_withdrawn(tmp_path, f'"{requirement}"')
    passes = uv_itself(cfg, tmp_path, requirement)
    assert passes == (requirement in PINS)
    said = outcome(cfg)
    assert said[requirement, "3.13", "manylinux_2_40_x86_64"] == ("ok" if passes else "failed")
    if not passes:
        problem = {c.problem for c in asyncio.run(resolve(cfg))}
        assert problem == {NOTHING}  # said without asking uv, and of the extra's case too


PINS = {
    "radio==1.0",
    "radio==1.0.0",
    "radio===1.0",
    "radio[x]==1.0",
    "radio==1.0 ; python_version >= '3'",
}


@needs_uv
@pytest.mark.parametrize(
    ("packages", "together", "passes"),
    [
        ('"radio==1.0", "radio>=0.5"', "radio==1.0,>=0.5", True),
        ('"radio>=0.5", "radio[x]==1.0"', "radio[x]==1.0,>=0.5", True),
        ('"radio>=0.5", "radio<2"', "radio<2,>=0.5", False),
        ('"radio==1.*", "radio>=0.5"', "radio==1.*,>=0.5", False),
    ],
)
def test_requirements_checked_together_reach_uv_as_they_are_written(
    tmp_path, packages, together, passes
):
    """`radio==1.0` beside `radio>=0.5` names the version to uv. Their limit as one
    requirement, `radio==1.0,>=0.5`, does not, so that is not what uv is to be given."""
    cfg = only_withdrawn(tmp_path, packages)
    written = [text.strip(' "') for text in packages.split(",")]
    assert uv_itself(cfg, tmp_path, *written) == passes
    assert not uv_itself(cfg, tmp_path, together)
    said = outcome(cfg)
    assert said[together, "3.13", "manylinux_2_40_x86_64"] == ("ok" if passes else "failed")
    for text in written:
        named = text in ("radio==1.0", "radio[x]==1.0")
        assert said[text, "3.13", "manylinux_2_40_x86_64"] == ("ok" if named else "failed")


@needs_uv
@pytest.mark.parametrize("platform", ["manylinux_2_40_x86_64", "debian-13-x86_64"])
def test_a_withdrawn_wheel_is_still_held_to_what_it_needs(tmp_path, platform):
    """Naming the version lets uv read the wheel. What the wheel needs must still be there."""
    cfg = only_withdrawn(tmp_path, '"radio==1.0"', platform, requires=["ghost"], extras=[])
    assert not uv_itself(cfg, tmp_path, "radio==1.0")
    (case,) = asyncio.run(resolve(cfg))
    assert case.problem and "ghost" in case.problem


@needs_uv
def test_a_withdrawn_wheel_for_another_python_is_not_one_the_target_has(tmp_path):
    """Naming the version does not make the wheel fit. The sync found nothing for Python
    3.13 and said so, and the check still says that and no more."""
    cfg = only_withdrawn(tmp_path, '"radio==1.0"', python=">=3.14", extras=[])
    assert not uv_itself(cfg, tmp_path, "radio==1.0")
    (case,) = asyncio.run(resolve(cfg))
    assert case.skipped == UPSTREAM and not case.problem


@needs_uv
def test_a_withdrawn_local_version_counts_only_where_it_is_named_in_full(tmp_path):
    """`==1.0` accepts 1.0+cu1 where it stands. Withdrawn, uv reads it only for `==1.0+cu1`."""
    index = Index("pypi.test")
    gone = wheel("radio", "1.0+cu1", tag="cp313-cp313-manylinux_2_40_x86_64")
    index.add("radio", gone)
    cfg = newer_glibc(tmp_path, '"radio==1.0"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    assert uv_itself(cfg, tmp_path, "radio==1.0")
    assert set(outcome(cfg).values()) == {"ok"}
    index.yanked.add(gone[0])
    sync(replace(cfg, state=tmp_path / "again"), index)
    assert not uv_itself(cfg, tmp_path, "radio==1.0")
    (case,) = asyncio.run(resolve(cfg))
    assert case.problem == NOTHING
    assert uv_itself(cfg, tmp_path, "radio==1.0+cu1")
    named = replace(cfg, upstreams=[replace(cfg.upstreams[0], packages=["radio==1.0+cu1"])])
    assert set(outcome(named).values()) == {"ok"}


@needs_uv
def test_an_extra_is_not_checked_on_a_withdrawn_version_the_requirement_does_not_name(tmp_path):
    """`radio==1.0` resolves to 1.0, which stands. The withdrawn 1.0+cu1 is newer and its
    extra needs `ghost`, but no client with this requirement is given it."""
    index = Index("pypi.test")
    gone = wheel("radio", "1.0+cu1", ["ghost ; extra == 'x'"], extras=["x"])
    index.add("radio", wheel("radio", "1.0", extras=["x"]), gone)
    index.yanked.add(gone[0])
    cfg = newer_glibc(tmp_path, '"radio==1.0"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    assert uv_itself(cfg, tmp_path, "radio==1.0") and uv_itself(cfg, tmp_path, "radio[x]==1.0")
    assert not uv_itself(cfg, tmp_path, "radio[x]==1.0+cu1")
    assert outcome(cfg) == {
        ("radio==1.0", "3.13", "manylinux_2_40_x86_64"): "ok",
        ("radio[x]==1.0", "3.13", "manylinux_2_40_x86_64"): "ok",
    }


@needs_uv
def test_every_version_leaves_out_a_withdrawn_one_that_no_requirement_names(tmp_path):
    index = Index("pypi.test")
    gone = wheel("radio", "1.5")
    index.add("radio", wheel("radio", "1.0"), gone, wheel("radio", "2.0"))
    index.yanked.add(gone[0])
    cfg = config(tmp_path, '"radio>=1"')
    sync(cfg, index)
    assert {c.requirement for c in cases(cfg, versions=True)} == {
        "radio>=1",
        "radio==1.0",
        "radio==2.0",
    }


def asking(cfg, *packages):
    """The configuration with other requirements, for a mirror that is left as it is."""
    return replace(cfg, upstreams=[replace(cfg.upstreams[0], packages=list(packages))])


def beside_a_withdrawn_wheel(tmp_path, packages, platform="manylinux_2_40_x86_64", needs=None):
    """`radio` 1.0 as two wheels with the extra `x`. The one a client would rather have is
    withdrawn and needs `ghost`, which nothing has: for the extra alone, unless `needs`."""
    cfg = newer_glibc(tmp_path, packages)
    cfg = replace(cfg, targets=targets.build(["3.13"], [platform]))
    glibc = "manylinux_{}_{}_x86_64".format(*cfg.targets[0].platform.glibc)
    index = Index("pypi.test")
    gone = wheel(
        "radio", "1.0", needs or ["ghost ; extra == 'x'"], ["x"], tag=f"cp313-cp313-{glibc}"
    )
    standing = wheel("radio", "1.0", extras=["x"], tag="cp313-cp313-manylinux_2_28_x86_64")
    index.add("radio", wheel("radio", "0.9"), standing, gone)
    index.yanked.add(gone[0])
    sync(cfg, index)
    return cfg


@needs_uv
@pytest.mark.parametrize("platform", ["manylinux_2_40_x86_64", "debian-13-x86_64"])
@pytest.mark.parametrize("requirement", ["radio", "radio>=1", "radio[x]", "radio==1.*"])
def test_a_pin_made_to_check_an_extra_reads_no_wheel_the_requirement_would_not(
    tmp_path, requirement, platform
):
    """Issue 22. No client with this requirement is given the withdrawn wheel, so what its
    extra needs is no fault of the mirror. `radio[x]==1.0` typed by hand does read it."""
    cfg = beside_a_withdrawn_wheel(tmp_path, f'"{requirement}"', platform)
    if platform == "manylinux_2_40_x86_64":
        assert uv_itself(cfg, tmp_path, requirement) and uv_itself(cfg, tmp_path, "radio[x]")
        assert not uv_itself(cfg, tmp_path, "radio[x]==1.0")
    said = outcome(cfg)
    assert said[requirement, "3.13", platform] == "ok"
    assert said["radio[x]==1.0", "3.13", platform] == "ok"
    assert set(said.values()) == {"ok"}


@needs_uv
@pytest.mark.parametrize("platform", ["manylinux_2_40_x86_64", "debian-13-x86_64"])
@pytest.mark.parametrize("requirement", ["radio==1.0", "radio===1.0", "radio[x]==1.0"])
def test_a_pin_made_of_a_requirement_that_names_the_version_reads_what_it_reads(
    tmp_path, requirement, platform
):
    """Here the client is given the withdrawn wheel, so its extra is checked on that wheel."""
    cfg = beside_a_withdrawn_wheel(tmp_path, f'"{requirement}"', platform)
    said = {c.requirement: c.problem for c in asyncio.run(resolve(cfg))}
    assert "ghost" in (said["radio[x]==1.0"] or "")
    assert (said[requirement] is None) == (requirement != "radio[x]==1.0")


@needs_uv
def test_every_version_is_checked_on_the_wheel_the_requirement_gives_a_client(tmp_path):
    """The withdrawn wheel of 1.0 needs `ghost` whatever is asked of it. `radio>=0.9` never
    brings a client to it, so the check of 1.0 is made on the wheel that stands."""
    cfg = beside_a_withdrawn_wheel(tmp_path, '"radio>=0.9"', needs=["ghost"])
    assert uv_itself(cfg, tmp_path, "radio>=0.9") and not uv_itself(cfg, tmp_path, "radio==1.0")
    said = outcome(cfg, versions=True)
    assert said == dict.fromkeys(
        [
            (asked, "3.13", "manylinux_2_40_x86_64")
            for asked in ("radio>=0.9", "radio==0.9", "radio==1.0", "radio[x]==1.0")
        ],
        "ok",
    )
    named = {c.requirement: c.problem for c in asyncio.run(resolve(asking(cfg, "radio==1.0")))}
    assert "ghost" in (named["radio==1.0"] or "")


@needs_uv
@pytest.mark.parametrize("version", ["1.0+cu1", "1.0rc1", "1!1.0", "1.0.post1", "1.0.dev1"])
def test_a_pin_that_names_no_version_to_uv_still_holds_it_to_that_version(tmp_path, version):
    """The second limit takes nothing away from the pin, whatever kind of version it is:
    the extra `x` resolves. And it adds nothing: the extra `y` needs `ghost` in this version
    alone, and uv is not let off with the older one."""
    needs = ["lib ; extra == 'x'", "ghost ; extra == 'y'"]
    index = Index("pypi.test")
    index.add(
        "radio",
        wheel("radio", "0.9", extras=["x", "y"]),
        wheel("radio", version, needs, extras=["x", "y"]),
    )
    index.add("lib", wheel("lib", "1.0"))
    cfg = newer_glibc(tmp_path, '"radio>=0.9"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    made = {c.requirement: c.lines for c in cases(cfg, versions=True)}
    assert uv_itself(cfg, tmp_path, *made[f"radio[x]=={version}"])
    assert not uv_itself(cfg, tmp_path, *made[f"radio[y]=={version}"])
    assert uv_itself(cfg, tmp_path, "radio[y]>=0.9")  # the older version would do
    said = outcome(cfg, versions=True)
    assert said[f"radio=={version}", "3.13", "manylinux_2_40_x86_64"] == "ok"
    assert said[f"radio[x]=={version}", "3.13", "manylinux_2_40_x86_64"] == "ok"
    assert said[f"radio[y]=={version}", "3.13", "manylinux_2_40_x86_64"] == "failed"


def beside_a_local_build(tmp_path, packages, pythons, extra, withdrawn=False):
    """`radio` 1.0 cannot be installed: it needs `lib==1`, and `plug`, which needs `lib==2`,
    for its extra `x` or else always. 1.0+cu1 needs nothing. Everything needed is mirrored."""
    cfg = newer_glibc(tmp_path, packages)
    cfg = replace(cfg, targets=targets.build(pythons, ["manylinux_2_40_x86_64"]))
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1"), wheel("lib", "2"))
    index.add("plug", wheel("plug", "1", ["lib==2"]))
    extras = ["x"] if extra else []
    public = wheel("radio", "1.0", ["lib==1", "plug ; extra == 'x'" if extra else "plug"], extras)
    index.add("radio", public, wheel("radio", "1.0+cu1", extras=extras))
    if withdrawn:
        index.yanked.add(public[0])
    mirror, report = sync(cfg, index)
    assert not report.failed and not mirror.walk.gaps()
    return cfg


@needs_uv
@pytest.mark.parametrize("withdrawn", [False, True])
def test_a_pin_made_to_check_an_extra_is_not_met_by_a_local_build_of_the_version(
    tmp_path, withdrawn
):
    """Review of pull request 24. To uv `radio[x]==1.0` takes 1.0+cu1 too, and prefers it.
    The requirement here is for 1.0 alone, whose extra cannot be installed."""
    packages = "\"radio===1.0.0 ; python_version == '3.13'\", "
    packages += "\"radio==1.0+cu1 ; python_version == '3.12'\""
    cfg = beside_a_local_build(tmp_path, packages, ["3.12", "3.13"], True, withdrawn)
    assert uv_itself(cfg, tmp_path, "radio===1.0.0")
    assert not uv_itself(cfg, tmp_path, "radio[x]===1.0.0")
    assert uv_itself(cfg, tmp_path, "radio[x]==1.0")  # the local build
    said = {(c.requirement, c.target.python): c.problem for c in asyncio.run(resolve(cfg))}
    assert said["radio[x]==1.0+cu1", "3.12"] is None
    assert said["radio===1.0.0 ; python_version == '3.13'", "3.13"] is None
    assert "lib" in (said["radio[x]==1.0", "3.13"] or "")


@needs_uv
def test_every_version_checks_a_version_and_its_local_build_each_by_itself(tmp_path):
    cfg = beside_a_local_build(tmp_path, '"radio>=1"', ["3.13"], False)
    assert uv_itself(cfg, tmp_path, "radio>=1")
    assert uv_itself(cfg, tmp_path, "radio==1.0,>=1.0")  # the local build
    assert not uv_itself(cfg, tmp_path, "radio===1.0,>=1.0")
    said = {c.requirement: c.problem for c in asyncio.run(resolve(cfg, versions=True))}
    assert said["radio>=1"] is None and said["radio==1.0+cu1"] is None
    assert "lib" in (said["radio==1.0"] or "")


def test_a_pin_the_check_makes_goes_to_uv_as_one_version_and_is_reported_as_written(tmp_path):
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0", extras=["x"]), wheel("radio", "2.0", extras=["x"]))
    cfg = config(tmp_path, '"radio>=1", "radio==2.0 ; sys_platform == \'linux\'"')
    sync(cfg, index)
    made = {(c.requirement, c.lines) for c in cases(cfg, versions=True)}
    assert ("radio==1.0", ("radio===1.0,>=1.0",)) in made
    assert ("radio[x]==1.0", ("radio[x]===1.0,>=1.0",)) in made
    assert ("radio==2.0", ("radio===2.0,>=2.0",)) in made  # made of `radio>=1`
    assert ("radio==2.0", ("radio===2.0",)) in made  # made of the requirement that names 2.0
    assert ("radio[x]==2.0", ("radio[x]===2.0",)) in made
    assert ("radio>=1", ()) in made  # a configured requirement goes as it is written


SPELLED = {  # what uv 0.14.0 says of `===` on these versions, which the check has to say too
    "radio": ("1.0", ["1", "1.0", "1.0.0", "1.0.0.0", "1.00", "v1.0"], ["1.0.post0", "1.0+x"]),
    "local": ("1.0+cu1", ["1.0+cu1", "1.0.0+cu1", "1.0+CU1"], ["1.0", "1.0+cu.1"]),
    "pre": ("1.0rc1", ["1.0rc1", "1.0.0rc1", "1.0c1", "1.0-rc.1"], ["1.0"]),
    "post": ("1.0.post1", ["1.0.post1", "1.0-1", "1.0.0.post1"], ["1.0", "1.0.post0"]),
}


@needs_uv
@pytest.mark.parametrize("withdrawn", [False, True])
@pytest.mark.parametrize("project", SPELLED)
def test_arbitrary_equality_is_read_as_uv_reads_it(tmp_path, project, withdrawn):
    """Issue 23. To uv, what follows `===` is a version, however it is spelled. pip compares
    it as text and takes fewer. The mirror is for both, so the check asks uv."""
    version, same, other = SPELLED[project]
    index = Index("pypi.test")
    only = wheel(project, version)
    index.add(project, only)
    if withdrawn:
        index.yanked.add(only[0])
    cfg = newer_glibc(tmp_path, f'"{project}=={version}"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    for spelling in same + other:
        asked = f"{project}==={spelling}"
        assert uv_itself(cfg, tmp_path, asked) == (spelling in same), asked
        (case,) = asyncio.run(resolve(asking(cfg, asked)))
        assert (case.problem is None) == (spelling in same), case
        assert case.problem in (None, NOTHING) and not case.skipped


@needs_uv
def test_arbitrary_equality_beside_another_requirement_is_read_the_same(tmp_path):
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "0.9"), wheel("radio", "1.0"))
    cfg = newer_glibc(tmp_path, '"radio===1.0.0", "radio>=0.5"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    assert uv_itself(cfg, tmp_path, "radio===1.0.0", "radio>=0.5")
    said = outcome(cfg)
    assert said["radio===1.0.0,>=0.5", "3.13", "manylinux_2_40_x86_64"] == "ok"
    assert set(said.values()) == {"ok"}


@needs_uv
def test_what_follows_arbitrary_equality_and_is_no_version_meets_nothing(tmp_path):
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0"))
    cfg = newer_glibc(tmp_path, '"radio"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    sync(cfg, index)
    assert not uv_itself(cfg, tmp_path, "radio===foobar")
    (case,) = asyncio.run(resolve(asking(cfg, "radio===foobar")))
    assert case.problem == NOTHING


@needs_uv
def test_a_sync_mirrors_what_arbitrary_equality_means_to_uv(tmp_path):
    """The plan and the check go by one rule: 1.0 is mirrored for `===1.0.0`, where it is
    configured and where a dependency asks for it, and nothing is said to be missing."""
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "0.9"), wheel("radio", "1.0", ["lib===1"]))
    index.add("lib", wheel("lib", "0.5"), wheel("lib", "1.0"), wheel("lib", "2.0"))
    cfg = newer_glibc(tmp_path, '"radio===1.0.0"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    mirror, report = sync(cfg, index)
    store = Store(cfg.mirror, "pypi")
    assert not report.failed and not store.unavailable() and not mirror.walk.gaps()
    assert "radio-1.0-py3-none-any.whl" in {e["filename"] for e in store.entries("radio")}
    assert "lib-1.0-py3-none-any.whl" in {e["filename"] for e in store.entries("lib")}
    assert uv_itself(cfg, tmp_path, "radio===1.0.0")
    assert set(outcome(cfg).values()) == {"ok"}


def overtaken(monkeypatch, publish):
    """Make `publish` run in the middle of each check: after the cases and the addresses of
    the indexes are settled, and before the views of a newer glibc are made."""
    original = verify._views

    def publish_then_build(*args):
        publish()
        return original(*args)

    monkeypatch.setattr(verify, "_views", publish_then_build)


@needs_uv
def test_a_sync_that_switches_during_the_check_does_not_mix_two_generations(tmp_path, monkeypatch):
    """Generation 1 passes and so does generation 2. The default index of the first beside
    the owned index of the second does not: it lacks `lib`, which the second one needs."""
    cfg = newer_glibc(tmp_path, '"app"', SDR)
    cfg = replace(cfg, targets=targets.build(["3.13"], ["debian-13-x86_64"]))
    main, sdr = Index("pypi.test"), Index("sdr.test")
    main.add("app", wheel("app", "1.0", ["radio"]))
    sdr.add("radio", wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_28_x86_64"))
    sync(cfg, main, sdr)
    assert generation(cfg.mirror) == "000001"
    assert set(outcome(cfg).values()) == {"ok"}

    checks = []

    def publish():
        main.add("lib", wheel("lib", "1.0"))
        tag = "cp313-cp313-manylinux_2_41_x86_64"
        sdr.add("radio", wheel("radio", "1.0", ["lib"], tag=tag))
        sync(replace(cfg, state=tmp_path / "other-state"), main, sdr)
        checks.append(generation(cfg.mirror))

    with monkeypatch.context() as patch:
        overtaken(patch, publish)
        during = outcome(cfg)
    assert checks == ["000002"]  # and the one check, of generation 1, was enough
    assert (cfg.mirror / "generations" / "000001").is_dir()  # so what was read stayed whole
    assert set(during.values()) == {"ok"}, during
    assert set(outcome(cfg).values()) == {"ok"}


@needs_uv
def test_a_check_whose_generation_was_cleared_away_is_made_again_on_the_one_in_use(
    tmp_path, monkeypatch
):
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0", ["ghost"], tag="cp313-cp313-manylinux_2_41_x86_64"))
    cfg = replace(newer_glibc(tmp_path, '"radio"'), keep_generations=1)
    sync(cfg, index)
    assert by_platform(cfg, "radio")["debian-13-x86_64"] == "failed"
    published = []

    def publish():
        if not published:
            index.add("ghost", wheel("ghost", "1.0"))
            sync(replace(cfg, state=tmp_path / "other-state"), index)
        published.append(generation(cfg.mirror))

    overtaken(monkeypatch, publish)
    during = by_platform(cfg, "radio")
    assert published == ["000002", "000002"]  # the check was made twice
    assert not (cfg.mirror / "generations" / "000001").exists()
    assert during["debian-13-x86_64"] == "ok"  # as generation 2 has it, not the one that went


@needs_uv
def test_a_mirror_that_switches_during_every_check_is_not_judged(tmp_path, monkeypatch):
    index = Index("pypi.test")
    tag = "cp313-cp313-manylinux_2_41_x86_64"
    index.add("radio", wheel("radio", "1.0", ["ghost"], tag=tag))
    cfg = newer_glibc(tmp_path, '"radio"')
    sync(cfg, index)
    published = []

    def publish():
        index.add("radio", wheel("radio", f"{len(published) + 2}.0", ["ghost"], tag=tag))
        # a state of its own each time: a sync trusts the pages it fetched a moment ago
        sync(replace(cfg, state=tmp_path / f"state-{len(published)}"), index)
        published.append(generation(cfg.mirror))

    overtaken(monkeypatch, publish)
    with pytest.raises(RuntimeError, match="switched to another generation during each of 3"):
        outcome(cfg)
    assert published == ["000002", "000003", "000004"]


def test_a_snapshot_reads_every_index_from_the_generation_in_use_when_it_was_taken(tmp_path):
    cfg = newer_glibc(tmp_path, '"app"', SDR)
    main, sdr = Index("pypi.test"), Index("sdr.test")
    main.add("app", wheel("app", "1.0", ["radio"]))
    sdr.add("radio", wheel("radio", "1.0"))
    sync(cfg, main, sdr)
    stores = snapshot(cfg.mirror, ["pypi", "sdr"])
    sdr.add("radio", wheel("radio", "2.0"))
    sync(replace(cfg, state=tmp_path / "other-state"), main, sdr)
    first = (cfg.mirror / "generations" / "000001").resolve()
    assert {name: store.live for name, store in stores.items()} == {
        "pypi": first / "pypi",
        "sdr": first / "sdr",
    }
    assert [e["filename"] for e in stores["sdr"].entries("radio")] == [wheel("radio", "1.0")[0]]
    assert len(Store(cfg.mirror, "sdr").entries("radio")) == 2


def test_a_snapshot_of_a_mirror_without_generations_reads_every_index_beside_its_files(
    tmp_path,
):
    """A mirror made before generations existed has its pages beside its files. Its first
    switch must not catch a snapshot with one index there and the next in the generation."""
    cfg = newer_glibc(tmp_path, '"app"', SDR)
    main, sdr = Index("pypi.test"), Index("sdr.test")
    main.add("app", wheel("app", "1.0", ["radio"]))
    sdr.add("radio", wheel("radio", "1.0"))
    sync(cfg, main, sdr)
    for upstream in ("pypi", "sdr"):
        pages = cfg.mirror / "current" / upstream / "simple"
        shutil.copytree(pages, cfg.mirror / upstream / "simple")
    (cfg.mirror / "current").rename(cfg.mirror / "next")  # the switch, ready to be made

    def indexes():
        yield "pypi"
        (cfg.mirror / "next").replace(cfg.mirror / "current")
        yield "sdr"

    stores = snapshot(cfg.mirror, indexes())
    # one look, made before the switch: every index beside its files, none in generation 1
    assert {store.live.parent for store in stores.values()} == {cfg.mirror.resolve()}
    assert [e["filename"] for e in stores["sdr"].entries("radio")] == [wheel("radio", "1.0")[0]]
    assert generation(cfg.mirror) == "000001"
    after = snapshot(cfg.mirror, ["pypi", "sdr", "never-synced"])
    assert {store.live.parent for store in after.values()} == {
        (cfg.mirror / "generations" / "000001").resolve()
    }
    assert after["never-synced"].projects() == []


@needs_uv
def test_the_command_checks_files_and_dependencies_in_one_generation(tmp_path, monkeypatch):
    """Generation 1 has its files and lacks `ghost`. Generation 2 has `ghost` and lost a
    page. Each fails, and so must a check that starts on the first and ends on the second:
    the files of one and the dependencies of the other would pass."""
    cfg = newer_glibc(tmp_path, '"radio"')
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0", ["ghost"]))
    sync(cfg, index)
    index.add("ghost", wheel("ghost", "1.0"))
    sync(replace(cfg, state=tmp_path / "other-state"), index)
    assert generation(cfg.mirror) == "000002"
    (cfg.mirror / "current/pypi/simple/index.json").rename(tmp_path / "missing-page")

    def switch(name):
        link = cfg.mirror / "next"
        link.symlink_to("generations/" + name)
        link.replace(cfg.mirror / "current")

    def check():
        command = ["-c", str(tmp_path / "castorwheel.toml"), "verify", "--resolve"]
        return CliRunner().invoke(cli.app, command)

    second = check()
    assert second.exit_code == 1 and "index.json" in second.stdout, second.stdout
    switch("000001")
    first = check()
    assert first.exit_code == 1 and "ghost" in first.stdout, first.stdout
    original = cli.resolve

    async def switch_then_resolve(*args, **kwargs):
        switch("000002")
        return await original(*args, **kwargs)

    monkeypatch.setattr(cli, "resolve", switch_then_resolve)
    during = check()
    assert during.exit_code == 1, during.stdout
    # the check that was overtaken is not reported: the one made again on generation 2 is
    assert "index.json" in during.stdout and "ghost" not in during.stdout, during.stdout


@needs_uv
def test_with_strict_a_skipped_case_from_a_generation_that_was_replaced_is_checked_again(
    tmp_path, monkeypatch
):
    """Generation 1 has no wheel for glibc 2.39, and upstream had none, so that target is
    skipped, which --strict counts as a failure. Generation 2 has one. A check that was
    overtaken must not fail for what the first generation lacked."""
    cfg = newer_glibc(tmp_path, '"radio"')
    index = Index("pypi.test")
    index.add("radio", wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_41_x86_64"))
    sync(cfg, index)

    def check():
        command = ["-c", str(tmp_path / "castorwheel.toml"), "verify", "--resolve", "--strict"]
        return CliRunner().invoke(cli.app, command)

    def switch(name):
        link = cfg.mirror / "next"
        link.symlink_to("generations/" + name)
        link.replace(cfg.mirror / "current")

    first = check()
    assert first.exit_code == 1 and "0 failed, 1 skipped" in first.stdout, first.stdout
    index.add("radio", wheel("radio", "1.0", tag="cp313-cp313-manylinux_2_28_x86_64"))
    sync(replace(cfg, state=tmp_path / "other-state"), index)
    assert generation(cfg.mirror) == "000002" and check().exit_code == 0
    switch("000001")
    original = cli.resolve

    async def switch_then_resolve(*args, **kwargs):
        switch("000002")
        return await original(*args, **kwargs)

    monkeypatch.setattr(cli, "resolve", switch_then_resolve)
    during = check()
    assert (cfg.mirror / "generations/000001").is_dir()  # still whole, and still not accepted
    assert during.exit_code == 0 and "0 failed, 0 skipped" in during.stdout, during.stdout


@needs_uv
@pytest.mark.parametrize("sdists", ["missing", "always"])
def test_a_source_archive_is_mirrored_where_the_only_wheel_is_withdrawn(tmp_path, sdists):
    """Issue 30. `app` alone is met by the archive, and `app==1.0` still by the wheel."""
    cfg = config(tmp_path, '"app"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]), sdists=sdists)
    index = Index("pypi.test")
    binary = wheel("app", "1.0")
    source = sdist(
        "app",
        "1.0",
        {
            "PKG-INFO": "Metadata-Version: 2.3\nName: app\nVersion: 1.0\n",
            "pyproject.toml": (
                "[build-system]\nrequires = []\n"
                '[project]\nname = "app"\nversion = "1.0"\ndependencies = []\n'
            ),
        },
    )
    index.add("app", binary, source)
    index.yanked.add(binary[0])
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    assert set(listed(cfg, "app")) == {binary[0], source[0]}
    assert uv_itself(cfg, tmp_path, "app==1.0")
    assert uv_itself(cfg, tmp_path, "app")


@needs_uv
@pytest.mark.parametrize("marker", ["extra == 'fast'", "'fast' in extra"])
def test_what_an_extra_needs_is_mirrored_however_its_marker_is_written(tmp_path, marker):
    """Issue 32. uv takes both forms for the extra `fast`, so the mirror has to hold `lib`."""
    cfg = config(tmp_path, '"app[fast]"')
    cfg = replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))
    index = Index("pypi.test")
    index.add("app", wheel("app", "1", [f"lib ; {marker}"], extras=["fast"]))
    index.add("lib", wheel("lib", "1"))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    assert listed(cfg, "lib")
    assert uv_itself(cfg, tmp_path, "app[fast]")


def one_python_on_windows(tmp_path, packages, *wheels):
    cfg = config(tmp_path, packages)
    cfg = replace(cfg, targets=targets.build(["3.13"], ["windows-amd64"]))
    index = Index("pypi.test")
    index.add("app", *wheels)
    mirror, report = sync(cfg, index)
    assert not report.failed
    return cfg, mirror.walk


def test_a_requirement_for_the_middle_patch_releases_of_a_python_is_mirrored_and_checked(tmp_path):
    """Issue 31. 3.13.1 to 3.13.3 need the package, though 3.13.0 and the last 3.13 do not."""
    marker = "python_full_version >= '3.13.1' and python_full_version < '3.13.4'"
    cfg, walk = one_python_on_windows(tmp_path, f'"app; {marker}"', wheel("app", "1.0"))
    assert len(listed(cfg, "app")) == 1 and not walk.idle
    (case,) = cases(cfg)
    assert not case.problem and not case.skipped


def test_requirements_for_different_patch_releases_are_not_checked_as_one(tmp_path):
    """Issue 31. No Python release is asked for both pins, so there is no both to fail."""
    packages = "\"app==1; python_full_version < '3.13.2'\", "
    packages += "\"app==2; python_full_version >= '3.13.2'\""
    cfg, walk = one_python_on_windows(tmp_path, packages, wheel("app", "1"), wheel("app", "2"))
    assert len(listed(cfg, "app")) == 2 and not walk.gaps()
    found = cases(cfg)
    assert sorted(c.requirement for c in found) == sorted(cfg.upstreams[0].packages)
    assert all(not c.problem and not c.skipped for c in found)


@needs_uv
def test_requirements_for_different_releases_of_the_system_are_not_checked_as_one(tmp_path):
    """Issue 39. Both are mirrored and each is checked, and no client has to meet the two."""
    cfg = config(
        tmp_path, "\"app==1; platform_release == '10'\", \"app==2; platform_release == '11'\""
    )
    cfg = replace(cfg, targets=targets.build(["3.13"], ["windows-amd64"]))
    index = Index("pypi.test")
    index.add("app", wheel("app", "1"), wheel("app", "2"))
    mirror, _ = sync(cfg, index)
    assert not mirror.walk.gaps() and len(listed(cfg, "app")) == 2
    found = verify.cases(cfg)
    assert len(found) == 2 and not any(c.problem or c.skipped for c in found)


def test_requirements_that_share_some_patch_releases_are_checked_as_one_as_well(tmp_path):
    packages = "\"app<2; python_full_version < '3.13.5'\", "
    packages += "\"app>=2; python_full_version >= '3.13.2'\""
    cfg, walk = one_python_on_windows(tmp_path, packages, wheel("app", "1"), wheel("app", "2"))
    assert [spec for _, spec, _ in walk.gaps()] == ["<2,>=2"]
    said = {c.requirement: c.problem for c in asyncio.run(resolve(cfg))}
    assert len(said) == 3 and [r for r, problem in said.items() if problem] == ["app<2,>=2"]
    assert verify.TOGETHER in said["app<2,>=2"]


def one_python_on_linux(tmp_path, *requirements):
    cfg = config(tmp_path, ", ".join(f'"{r}"' for r in requirements))
    return replace(cfg, targets=targets.build(["3.13"], ["manylinux_2_40_x86_64"]))


@needs_uv
@pytest.mark.parametrize("beside", [[], ["app==99; python_full_version >= '3.13.5'"]])
def test_what_upstream_lacks_for_one_patch_release_excuses_nothing_on_another(tmp_path, beside):
    """Review of #37. Nothing has `app==99`, and that is skipped. It is asked of 3.13.5 and
    later, so it does not excuse the two requirements that contradict each other on 3.13.2."""
    clash = [
        "app<2; python_full_version < '3.13.3'",
        "app>=2; python_full_version >= '3.13.2' and python_full_version < '3.13.5'",
    ]
    cfg = one_python_on_linux(tmp_path, *clash, *beside)
    index = Index("pypi.test")
    index.add("app", wheel("app", "1"), wheel("app", "2"))
    _, done = sync(cfg, index)
    assert not done.failed and len(listed(cfg, "app")) == 2
    assert not uv_itself(cfg, tmp_path, *clash, *beside, python="3.13.2")
    found = asyncio.run(resolve(cfg))
    assert [c.requirement for c in found if c.problem] == ["app<2,>=2"]
    assert verify.TOGETHER in next(c.problem for c in found if c.problem)
    assert [c.requirement for c in found if c.skipped] == beside
    assert next(c.patch for c in found if c.problem) == 2  # where the two meet


@needs_uv
@pytest.mark.parametrize("fault", ["dependency", "requires-python", "transitive"])
def test_a_requirement_for_one_patch_release_is_resolved_for_that_release(tmp_path, fault):
    """Review of #37. uv is asked about 3.13.2, where the requirement applies, and not
    about 3.13.0: what a dependency's marker or a Requires-Python says there is what counts."""
    written = "app; python_full_version == '3.13.2'"
    cfg = one_python_on_linux(tmp_path, written)
    index = Index("pypi.test")
    if fault == "dependency":  # on 3.13.2 alone, `plug` comes too and wants another `lib`
        index.add("app", wheel("app", "1", ["lib==1", "plug; python_full_version == '3.13.2'"]))
        index.add("lib", wheel("lib", "1"), wheel("lib", "2"))
        index.add("plug", wheel("plug", "1", ["lib==2"]))
    elif fault == "requires-python":
        index.add("app", wheel("app", "1", python=">=3.13.2"))
    else:
        index.add("app", wheel("app", "1", ["lib>=1"]))
        index.add("lib", wheel("lib", "1", python=">=3.13.2"))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    resolves = uv_itself(cfg, tmp_path, written, python="3.13.2")
    assert resolves == (fault != "dependency")
    (case,) = asyncio.run(resolve(cfg))
    assert case.patch == 2 and not case.skipped
    assert case.where == "python 3.13.2 on manylinux_2_40_x86_64"
    assert bool(case.problem) == (not resolves), case.problem


def test_a_pin_for_some_patch_releases_leaves_the_others_to_a_dependency(tmp_path):
    """Review of #37. On 3.13.2 and later nothing is configured for `app`, so what `client`
    needs of it there is mirrored, and no check is made of a requirement nobody wrote."""
    cfg = one_python_on_linux(
        tmp_path,
        "app==1; python_full_version < '3.13.2'",
        "client; python_full_version >= '3.13.2'",
    )
    index = Index("pypi.test")
    index.add("app", wheel("app", "0.5"), wheel("app", "1"), wheel("app", "2"))
    index.add("client", wheel("client", "1", ["app==2"]))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    # from what the configuration asks for upwards: not everything the free releases allow
    assert sorted(listed(cfg, "app")) == ["app-1-py3-none-any.whl", "app-2-py3-none-any.whl"]
    assert sorted((c.requirement, c.patch) for c in cases(cfg)) == [
        ("app==1; python_full_version < '3.13.2'", 0),
        ("client; python_full_version >= '3.13.2'", 2),
    ]


@needs_uv
@pytest.mark.parametrize("bound", ["3.13", "3.13.0"])
def test_the_first_release_after_a_bound_is_the_same_however_the_bound_is_written(tmp_path, bound):
    """Review of #37. `> "3.13"` and `> "3.13.0"` both begin at 3.13.1, where `plug` still
    comes along and wants another `lib`. Checked on a late release instead, that passed."""
    written = f"app; python_full_version > '{bound}'"
    cfg = one_python_on_linux(tmp_path, written)
    index = Index("pypi.test")
    index.add("app", wheel("app", "1", ["lib==1", "plug; python_full_version < '3.13.3'"]))
    index.add("plug", wheel("plug", "1", ["lib==2"]))
    index.add("lib", wheel("lib", "1"), wheel("lib", "2"))
    _, done = sync(cfg, index)
    assert not done.failed
    assert not uv_itself(cfg, tmp_path, written, python="3.13.1")
    assert uv_itself(cfg, tmp_path, written, python="3.13.3")
    (case,) = asyncio.run(resolve(cfg))
    assert case.patch == 1 and case.problem and "lib" in case.problem


class Bounded(Index):
    """An index that gives a Requires-Python for every file, as PyPI does, or for some:
    those whose names end with `only`, or one bound for each start of a name."""

    def __init__(self, host, bound, only=""):
        super().__init__(host)
        self.bounds, self.only = bound if isinstance(bound, dict) else {"": bound}, only

    def page(self, project):
        kind, body = super().page(project)
        data = json.loads(body)
        for f in data["files"]:
            for start, bound in self.bounds.items():
                if f["filename"].startswith(start) and f["filename"].endswith(self.only):
                    f["requires-python"] = bound
        return kind, json.dumps(data).encode()


@needs_uv
@pytest.mark.parametrize("advertised", [True, False])
def test_a_wheel_for_the_middle_patch_releases_is_mirrored_and_passes(tmp_path, advertised):
    """Review of #37. The wheel is for 3.13.1 to 3.13.3 and the requirement for 3.13.2,
    whether the index says so on its page or only the wheel does."""
    bound, written = ">=3.13.1,<3.13.4", "app; python_full_version == '3.13.2'"
    cfg = one_python_on_linux(tmp_path, written)
    index = Bounded("pypi.test", bound) if advertised else Index("pypi.test")
    index.add("app", wheel("app", "1", python=bound))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    assert [e["requires-python"] for e in listed(cfg, "app").values()] == [bound]
    assert Store(cfg.mirror, "pypi").unavailable() == {}
    assert uv_itself(cfg, tmp_path, written, python="3.13.2")
    (case,) = asyncio.run(resolve(cfg))
    assert case.patch == 2 and not case.problem and not case.skipped


@pytest.mark.parametrize("advertised", [True, False])
def test_a_wheel_for_other_patch_releases_than_the_requirement_is_what_upstream_lacks(
    tmp_path, advertised
):
    """Review of #37. The requirement is for 3.13.2 and all there is upstream is for 3.13.4
    onwards. No sync can change that, so it is skipped and said, and is no failure."""
    bound, written = ">=3.13.4", "app; python_full_version == '3.13.2'"
    cfg = one_python_on_linux(tmp_path, written)
    index = Bounded("pypi.test", bound) if advertised else Index("pypi.test")
    index.add("app", wheel("app", "1", python=bound))
    _, done = sync(cfg, index)
    assert not done.failed
    assert Store(cfg.mirror, "pypi").unavailable() == {written: [str(t) for t in cfg.targets]}
    (case,) = cases(cfg)
    assert case.skipped == UPSTREAM and case.patch == 2
    # A requirement for a release the wheel is for is served, and upstream lacks nothing.
    cfg = one_python_on_linux(tmp_path, "app; python_full_version >= '3.13.2'")
    _, done = sync(cfg, index)
    assert not done.failed and Store(cfg.mirror, "pypi").unavailable() == {}
    (case,) = cases(cfg)
    assert not case.skipped and case.patch == 4


def test_a_source_archive_is_mirrored_for_the_patch_releases_its_wheel_leaves_out(tmp_path):
    """Review of #37. The wheel is for 3.13.1 to 3.13.3 and the archive for any release, so
    a client on 3.13.0 or 3.13.4 has the archive alone."""
    bound = ">=3.13.1,<3.13.4"
    cfg = one_python_on_linux(tmp_path, "app")
    index = Bounded("pypi.test", bound, only=".whl")
    archive = sdist("app", "1", {"PKG-INFO": "Metadata-Version: 2.2\n"})
    index.add("app", wheel("app", "1", python=bound), archive)
    _, done = sync(cfg, index)
    assert not done.failed
    assert sorted(listed(cfg, "app")) == ["app-1-py3-none-any.whl", "app-1.tar.gz"]


@needs_uv
def test_a_version_is_checked_on_a_patch_release_that_can_install_it(tmp_path):
    """Review of #37. `app` 2 is for 3.13.1 to 3.13.3, so its extra and the version itself
    are checked there and not on 3.13.0, where a client is served `app` 1."""
    bound = ">=3.13.1,<3.13.4"
    index = Index("pypi.test")
    newer = wheel("app", "2", ["speed; extra == 'fast'"], extras=["fast"], python=bound)
    index.add("app", wheel("app", "1"), newer)
    index.add("speed", wheel("speed", "1"))
    cfg = one_python_on_linux(tmp_path, "app")
    _, done = sync(cfg, index)
    assert not done.failed
    assert sorted((c.requirement, c.patch) for c in cases(cfg, versions=True)) == [
        ("app", 0),
        ("app==1", 0),
        ("app==2", 1),
        ("app[fast]==2", 1),
    ]
    found = asyncio.run(resolve(cfg, versions=True))
    assert [c.problem or c.skipped for c in found] == [None] * 4
    # A requirement for releases the version leaves out has no use for that version.
    late = "app; python_full_version >= '3.13.4'"
    cfg = one_python_on_linux(tmp_path, late)
    assert sorted((c.requirement, c.patch) for c in cases(cfg, versions=True)) == [
        (late, 4),
        ("app==1", 4),
    ]


@needs_uv
def test_a_requirement_is_checked_on_a_patch_release_that_can_install_what_is_mirrored(tmp_path):
    """Review of #37. All there is of `app` is for 3.13.1 to 3.13.3. The target has it, as
    some release can install it, and the check is made on one of those."""
    index = Index("pypi.test")
    index.add("app", wheel("app", "2", python=">=3.13.1,<3.13.4"))
    for written in (["app"], ["app>=1", "app<3"], ["app; python_full_version >= '3.13.3'"]):
        cfg = one_python_on_linux(tmp_path, *written)
        _, done = sync(cfg, index)
        assert not done.failed
        found = asyncio.run(resolve(cfg))
        assert [c.problem or c.skipped for c in found] == [None] * len(found)
        assert {c.patch for c in found} == {3 if "3.13.3" in written[0] else 1}
        assert len(found) == (3 if len(written) == 2 else 1)  # each, and the two as one
    # Nothing of it is for the releases this one applies to.
    cfg = one_python_on_linux(tmp_path, "app; python_full_version >= '3.13.4'")
    (case,) = asyncio.run(resolve(cfg))
    assert case.problem == NOTHING and case.patch == 4


@needs_uv
@pytest.mark.parametrize("asked", [None, "lib", "lib<3", "lib>=1"])
def test_a_dependency_finds_a_wheel_for_the_python_the_configuration_leaves_open(tmp_path, asked):
    """Review of #37. `lib` is configured for 3.12 alone and its newest wheel is for 3.12
    alone, so `client` on 3.13 needs the release before. With no `client`, nothing does."""
    written = [
        "lib>=2; python_version < '3.13'",
        *(["client; python_version >= '3.13'"] * bool(asked)),
    ]
    cfg = config(tmp_path, ", ".join(f'"{r}"' for r in written))
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], ["manylinux_2_40_x86_64"]))
    old = wheel("lib", "1", tag="cp313-cp313-manylinux_2_40_x86_64")
    new = wheel("lib", "2", tag="cp312-cp312-manylinux_2_40_x86_64")
    index = Index("pypi.test")
    index.add("lib", old, new)
    if asked:
        index.add("client", wheel("client", "1", [asked]))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    assert sorted(listed(cfg, "lib")) == ([old[0], new[0]] if asked else [new[0]])
    assert uv_itself(cfg, tmp_path, "client") == bool(asked)
    assert set(outcome(cfg).values()) == {"ok"}


@needs_uv
@pytest.mark.parametrize("asked", ["lib", "lib<3", "lib>=1"])
def test_a_dependency_finds_a_version_for_the_patch_releases_of_an_open_python(tmp_path, asked):
    """Review of #37. `lib` is configured for 3.13 alone, and 2 is for 3.12.2 onwards.
    `client` is for 3.12.0 and 3.12.1, so what it asks for there is `lib` 1."""
    written = ["lib>=2; python_version >= '3.13'", "client; python_version == '3.12'"]
    cfg = config(tmp_path, ", ".join(f'"{r}"' for r in written))
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], ["manylinux_2_40_x86_64"]))
    index = Bounded("pypi.test", {"lib-2-": ">=3.12.2", "client-": "<3.12.2"})
    old, new = wheel("lib", "1"), wheel("lib", "2", python=">=3.12.2")
    index.add("lib", old, new)
    index.add("client", wheel("client", "1", [asked], python="<3.12.2"))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    assert sorted(listed(cfg, "lib")) == [old[0], new[0]]
    assert uv_itself(cfg, tmp_path, "client", python="3.12.0")
    assert set(outcome(cfg).values()) == {"ok"}


@needs_uv
@pytest.mark.parametrize(
    "second", ["plugin", "lib!=2; python_version == '3.12'", "lib!=2; extra == 'fast'"]
)
def test_requirements_one_client_has_together_find_the_version_that_meets_them_all(
    tmp_path, second
):
    """Review of #37. `lib` is configured for 3.13 alone. On 3.12 `client` comes with
    `lib<3` and, from its plugin, by a marker or for an extra, with `lib!=2`. A kept
    version meets each of the two, and only `lib` 1 meets both."""
    written = ["lib>=2; python_version >= '3.13'", "client; python_version == '3.12'"]
    cfg = config(tmp_path, ", ".join(f'"{r}"' for r in written))
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], ["manylinux_2_40_x86_64"]))
    index = Index("pypi.test")
    lib = [wheel("lib", version) for version in "123"]
    index.add("lib", *lib)
    index.add("client", wheel("client", "1", ["lib<3", second], extras=["fast"]))
    index.add("plugin", wheel("plugin", "1", ["lib!=2"]))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    assert sorted(listed(cfg, "lib")) == [name for name, _ in lib]
    assert set(outcome(cfg).values()) == {"ok"}


@needs_uv
def test_a_version_is_there_for_a_client_that_cannot_have_the_newer_ones(tmp_path):
    """Review of #37. `client` asks for any `lib`, and for an `other` that `lib` 2 and 3
    cannot go with. Nothing that is asked of `lib` says so, and a client still ends up
    with `lib` 1: what it takes depends on everything else it installs."""
    written = ["lib>=2; python_version >= '3.13'", "client; python_version == '3.12'"]
    cfg = config(tmp_path, ", ".join(f'"{r}"' for r in written))
    cfg = replace(cfg, targets=targets.build(["3.12", "3.13"], ["manylinux_2_40_x86_64"]))
    index = Index("pypi.test")
    lib = [wheel("lib", "1"), wheel("lib", "2", ["other>=2"]), wheel("lib", "3", ["other>=2"])]
    index.add("lib", *lib)
    index.add("other", wheel("other", "1"), wheel("other", "2"))
    index.add("client", wheel("client", "1", ["lib", "other<2"]))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    assert sorted(listed(cfg, "lib")) == [name for name, _ in lib]
    assert set(outcome(cfg).values()) == {"ok"}


def locked(tmp_path, source, *lines, python="3.13"):
    """The versions uv chooses for these lines, by package, from where `source` tells it to look."""
    options = ["-q", "--offline", "--no-config", "--no-header", "--no-annotate"]
    target = ["--python-version", python, "--python-platform", "x86_64-manylinux_2_40"]
    asked = subprocess.run(
        ["uv", "pip", "compile", "-", *options, "--no-python-downloads", *target, *source],
        input="\n".join(lines),
        text=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "UV_CACHE_DIR": str(tmp_path / "uv-locked")},
    )
    assert asked.returncode == 0, asked.stderr
    return dict(line.split("==") for line in asked.stdout.split())


def both(tmp_path, cfg, index, *lines):
    """What uv chooses for these lines from all that upstream has, and what from the mirror."""
    upstream = tmp_path / "upstream"
    upstream.mkdir(exist_ok=True)
    for files in index.projects.values():
        for name, data in files.items():
            (upstream / name).write_bytes(data)
    mirror = (Store(cfg.mirror, "pypi").live / "simple").resolve().as_uri()
    return (
        locked(tmp_path, ["--no-index", "--find-links", str(upstream)], *lines),
        locked(tmp_path, ["--default-index", mirror], *lines),
    )


@needs_uv
def test_a_client_is_given_by_the_mirror_the_versions_it_is_given_upstream(tmp_path):
    """Decision on #37. To change only the index is to get the same versions.

    `p` and `q` are mirrored, and a client installs either or both. Each by itself takes
    `r` 2. The two together need `s` 2, which `r` 2 will not have, so they take `r` 1: a
    version that neither needs alone. And `p` alone takes `s` 1, which only the two
    requirements for `s` that it comes with, each from another package, leave it with.
    """
    cfg = config(tmp_path, '"p", "q"')
    index = Index("pypi.test")
    index.add("p", wheel("p", "1", ["r", "s<=2"]))
    index.add("q", wheel("q", "1", ["r", "s>=2"]))
    index.add("r", wheel("r", "1", ["s"]), wheel("r", "2", ["s!=2"]))
    index.add("s", *(wheel("s", version) for version in "123"))
    mirror, done = sync(cfg, index)
    assert not done.failed and not mirror.walk.gaps()
    chosen = {
        ("p",): {"p": "1", "r": "2", "s": "1"},
        ("q",): {"q": "1", "r": "2", "s": "3"},
        ("p", "q"): {"p": "1", "q": "1", "r": "1", "s": "2"},
    }
    for asked, versions in chosen.items():
        assert both(tmp_path, cfg, index, *asked) == (versions, versions), asked
    assert set(outcome(cfg).values()) == {"ok"}
