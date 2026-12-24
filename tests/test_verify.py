# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""verify must check what the configuration asks for, on every target, and say what it skipped."""

import asyncio
import shutil

import pytest
from fake import Index, wheel
from test_mirror import config, pypi, sync

from castorwheel.verify import NOTHING, UPSTREAM, cases, resolve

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
