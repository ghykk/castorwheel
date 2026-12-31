# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The command line as a person or a script meets it: options, exit status and output."""

import asyncio
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading

import pytest
from fake import Index, transport, wheel
from rich.logging import RichHandler
from test_mirror import PYTORCH, TOML, pypi
from typer.testing import CliRunner

from castorwheel import cli
from castorwheel import prune as prune_module
from castorwheel import store as store_module
from castorwheel.config import load
from castorwheel.net import Net
from castorwheel.output import LOG, Out, setup_logging
from castorwheel.store import Busy, writing

needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
TARGETS = TOML.partition("[upstream.pypi]")[0]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the command line against an in-memory index. Returns the click result."""
    served: list[Index] = [pypi()]

    def open_net(cfg):
        return Net(cfg.state / "cache", rate=1e6, transport=transport(*served), backoff=0)

    monkeypatch.setattr(cli, "open_net", open_net)
    monkeypatch.delenv("JOURNAL_STREAM", raising=False)

    def invoke(*args, packages='"app>=1"', index=None, where=True, toml=None):
        if index is not None:
            served[:] = index if isinstance(index, list) else [index]
        (tmp_path / "castorwheel.toml").write_text(toml or TOML.format(packages=packages))
        before = ["-c", str(tmp_path / "castorwheel.toml")] if where else []
        result = CliRunner().invoke(cli.app, [*before, *args])
        for text in (result.stdout, result.stderr):  # nothing here is an interactive terminal
            assert "\x1b" not in text and "\r" not in text
        return result

    invoke.mirror = tmp_path / "mirror"
    return invoke


def test_help_names_the_commands(run):
    result = run("--help", where=False)
    assert result.exit_code == 0
    assert all(word in result.stdout for word in ("plan", "sync", "verify", "prune", "--config"))
    assert "--every-version" in run("verify", "--help").stdout


@pytest.mark.parametrize("name", ["GITHUB_ACTIONS", "PY_COLORS"])
def test_help_and_usage_errors_stay_plain_where_typer_would_force_styling(name):
    """typer reads these when it is imported, so this needs a process of its own."""
    for args in (["--help"], ["sync", "--nonsense"]):
        result = subprocess.run(
            [sys.executable, "-c", "from castorwheel.cli import app; app()", *args],
            env={**{k: v for k, v in os.environ.items() if k != "FORCE_COLOR"}, name: "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == (0 if args == ["--help"] else 2)
        assert "Usage" in result.stdout + result.stderr
        assert "\x1b" not in result.stdout + result.stderr


def test_mistakes_on_the_command_line_are_status_2(run):
    assert run("sync", "--no-such-option").exit_code == 2
    assert run("launch").exit_code == 2
    # the configuration file is a setting of the whole program, so it goes before the command
    assert run("plan", "-c", "elsewhere.toml", where=False).exit_code == 2


def test_a_missing_or_wrong_configuration_is_one_line_and_status_1(run, tmp_path):
    result = CliRunner().invoke(cli.app, ["-c", str(tmp_path / "absent.toml"), "plan"])
    assert result.exit_code == 1 and "absent.toml" in result.stderr
    assert "Traceback" not in result.stderr and result.stdout == ""
    result = run("plan", packages='"app"]\nsdists = "sometimes"\n[x')
    assert result.exit_code == 1 and "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("section", "said"),
    [
        ('url = "https://pypi.test/simple/"\npackages = "flask"', "packages must be a list"),
        ('url = "https://pypi.test/simple/"\npackages = ["flask", 3]', "packages must be a list"),
        ('url = "https://pypi.test/simple/"\nowns = "torch"', "owns must be a list of strings"),
        ('packages = ["flask"]', r"\[upstream.pypi\] needs url"),
        ("url = 3", r"\[upstream.pypi\] needs url"),
    ],
)
def test_a_mistyped_upstream_is_one_clear_error_before_anything_is_fetched(
    run, tmp_path, section, said
):
    index = pypi()
    for name in "flask":  # what a string read letter by letter would have asked for
        index.add(name, wheel(name, "1"))
    result = run("plan", "--json", index=index, toml=TARGETS + "[upstream.pypi]\n" + section)
    assert result.exit_code == 1 and result.stdout == ""
    assert len(result.stderr.strip().splitlines()) == 1 and re.search(said, result.stderr)
    assert "such as" in result.stderr and index.log == []


def test_a_list_of_packages_is_taken_whole_and_may_be_empty(run):
    index = pypi()
    index.add("flask", wheel("flask", "1"))
    section = '[upstream.pypi]\nurl = "https://pypi.test/simple/"\npackages = '
    result = run("plan", "--json", index=index, toml=TARGETS + section + '["flask"]')
    assert result.exit_code == 0 and list(json.loads(result.stdout)["projects"]) == ["pypi/flask"]
    assert run("plan", "--json", index=index, toml=TARGETS + section + "[]").exit_code == 0


def test_plan_prints_json_alone_on_standard_output(run):
    result = run("plan", "--json")
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["new"] == ["pypi/app", "pypi/lib"] and data["download-files"] == 4
    assert "Reading indexes" in result.stderr and "Reading indexes" not in result.stdout
    assert "Reading indexes" not in run("-q", "plan").stderr


def test_plan_in_words_and_sync_report_what_they_did(run):
    planned = run("plan")
    assert planned.exit_code == 0 and "New projects (2):" in planned.stdout
    synced = run("sync")
    assert synced.exit_code == 0 and "Downloaded 4 files" in synced.stdout
    again = run("sync")
    assert again.exit_code == 0 and "Downloaded 0 files" in again.stdout
    assert "0 files written in the mirror" in again.stdout


def test_sync_is_status_1_when_a_download_fails(run):
    index = pypi()
    index.corrupt.add("lib-3.0-py3-none-any.whl")
    result = run("sync", index=index)
    assert result.exit_code == 1 and "FAILED (1):" in result.stdout
    assert "1 files could not be fetched" in result.stderr
    assert "Not switched" in result.stdout and "Nothing was switched" in result.stderr
    assert not (run.mirror / "current").exists()
    partial = run("sync", "--partial", index=index)
    assert partial.exit_code == 1 and "Switched to generation 000001" in partial.stdout
    assert (run.mirror / "current" / "pypi" / "simple" / "lib" / "index.json").is_file()


def test_verify_fails_on_a_mirror_that_has_not_been_synced(run):
    result = run("verify", "--hashes", "--resolve")
    assert result.exit_code == 1 and "is not a directory, so there is no mirror" in result.stderr
    run.mirror.mkdir()  # there, and empty: every requirement is then named as unmet
    assert run("verify", "--hashes").exit_code == 1
    result = run("verify", "--hashes", "--resolve")
    assert result.exit_code == 1 and f"Checking {run.mirror}" in result.stdout
    assert "current is missing, so nothing is published from this directory" in result.stdout
    assert "pypi: app>=1 for python 3.12 on windows-amd64" in result.stdout
    assert "nothing in the mirror satisfies it" in result.stdout


@needs_uv
def test_verify_passes_after_a_sync_and_fails_once_the_requirement_asks_for_more(run):
    assert run("sync").exit_code == 0
    passed = run("verify", "--hashes", "--resolve")
    assert passed.exit_code == 0 and "4 checks, 0 failed, 0 skipped" in passed.stdout
    failed = run("verify", "--resolve", packages='"app>=99"')
    assert failed.exit_code == 1 and "4 checks, 4 failed" in failed.stdout
    assert "app>=99" in failed.stdout


@needs_uv
def test_strict_counts_what_upstream_could_not_serve(run):
    index = Index("pypi.test")
    index.add("nix", wheel("nix", "1.0", tag="py3-none-manylinux_2_28_x86_64"))
    assert run("sync", packages='"nix"', index=index).exit_code == 0
    lenient = run("verify", "--resolve", packages='"nix"')
    assert lenient.exit_code == 0 and "2 checks, 0 failed, 2 skipped" in lenient.stdout
    assert "Skipped (1):" in lenient.stdout and "windows-amd64" in lenient.stdout
    assert run("verify", "--resolve", "--strict", packages='"nix"').exit_code == 1


@pytest.mark.parametrize("hashes", [(), ("--hashes",)])
@pytest.mark.parametrize("lost", ["lib", "lib/index.json", "lib/index.html", "index.json"])
def test_verify_misses_no_page_that_the_index_lists(run, tmp_path, hashes, lost):
    assert run("sync").exit_code == 0
    whole = run("verify", *hashes)
    assert whole.exit_code == 0 and "pypi: 4 files checked, 0 problems" in whole.stdout
    simple = run.mirror / "current" / "pypi" / "simple"
    (simple / lost).rename(tmp_path / "elsewhere")  # as a copy that lost it on the way
    result = run("verify", *hashes)
    assert result.exit_code == 1
    named = "pypi/simple/lib" if lost == "lib" else f"pypi/simple/{lost}"
    assert f"{named}/index.json is missing" in result.stdout or (
        f"{named} is missing" in result.stdout
    )
    if lost.startswith("lib"):
        assert "the index lists lib" in result.stdout
    if lost == "lib/index.html":  # its files are still there to be checked
        assert "pypi: 4 files checked, 1 problems" in result.stdout


def test_verify_reports_pages_that_the_index_does_not_list(run):
    assert run("sync").exit_code == 0
    simple = run.mirror / "current" / "pypi" / "simple"
    root = json.loads((simple / "index.json").read_bytes())
    root["projects"] = [p for p in root["projects"] if p["name"] != "lib"]
    (simple / "index.json").write_text(json.dumps(root))
    result = run("verify")
    assert result.exit_code == 1
    assert "pypi/simple/index.html and index.json disagree about lib" in result.stdout
    assert "pypi/simple/lib has pages, but the index does not list lib" in result.stdout


def test_verify_passes_an_index_that_nothing_was_published_to(run):
    empty = TARGETS + '[upstream.pypi]\nurl = "https://pypi.test/simple/"\n'
    assert run("sync", toml=empty).exit_code == 0
    assert (run.mirror / "current" / "pypi").is_dir()
    result = run("verify", "--hashes", toml=empty)
    assert result.exit_code == 0 and "pypi: 0 files checked, 0 problems" in result.stdout


@pytest.mark.parametrize("hashes", [(), ("--hashes",)])
def test_verify_does_not_take_an_index_that_lost_its_pages_for_one_that_lists_nothing(
    run, tmp_path, hashes
):
    """A copy can arrive with `current` and every file in place and an index's pages gone.
    Nothing is then left to check, and that must not read as nothing being wrong."""
    assert run("sync").exit_code == 0
    assert "pypi: 4 files checked, 0 problems" in run("verify", *hashes).stdout
    (run.mirror / "current/pypi/simple").rename(tmp_path / "saved-simple")
    assert (run.mirror / "current").is_dir()
    result = run("verify", *hashes)
    said = " ".join(result.stdout.split())
    assert result.exit_code == 1, result.stdout
    assert "pypi: 0 files checked, 1 problems" in said
    assert "pypi holds 8 files, and generation 000001 has no list of projects for it" in said
    assert "at pypi/simple/index.json. Which files it lists is not known" in said
    # the way back is the one `prune` gives, which refuses this mirror as well
    assert "restore its pages from a complete copy of this generation before any sync" in said
    assert "A sync cannot bring back a release that has since left the upstream index" in said
    assert "Only if pypi was never published, or you know that it served nothing, run" in said
    assert "Then run `castorwheel verify` again" in said and "nothing was pruned" not in said
    assert run("prune").exit_code == 1
    (tmp_path / "saved-simple").rename(run.mirror / "current/pypi/simple")
    assert "pypi: 4 files checked, 0 problems" in run("verify", *hashes).stdout


def test_verify_fails_on_an_index_that_holds_files_and_that_no_sync_has_published(run):
    """As for `prune`: they may be a sync's downloads, or an index whose whole part of the
    generation was lost on the way. The pages cannot say which. Without files there is
    nothing to be in doubt about."""
    assert run("sync").exit_code == 0
    toml = TOML.format(packages='"app>=1"')
    toml += '[upstream.added]\nurl = "https://other.test/simple"\nowns = ["extra"]\n'
    result = run("verify", toml=toml)
    assert result.exit_code == 0 and "added: 0 files checked, 0 problems" in result.stdout
    staged = run.mirror / "added/files/ab/abcd/new-1.0-py3-none-any.whl"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"placed by a sync that has not switched")
    result = run("verify", toml=toml)
    said = " ".join(result.stdout.split())
    assert result.exit_code == 1 and "pypi: 4 files checked, 0 problems" in said
    assert "added: 0 files checked, 1 problems" in said
    assert "added holds 1 files, and generation 000001 has no list of projects for it" in said


def test_verify_says_once_that_a_mirror_with_downloads_has_published_nothing(run):
    """A first sync that was stopped leaves its downloads and no generation. That nothing
    is published is said of the mirror, and not again of each index."""
    staged = run.mirror / "pypi/files/ab/abcd/new-1.0-py3-none-any.whl"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"placed by a sync that has not switched")
    result = run("verify")
    assert result.exit_code == 1 and "pypi: 0 files checked, 0 problems" in result.stdout
    assert "current is missing, so nothing is published from this directory" in result.stdout
    assert "generation None" not in result.stdout


def test_a_sync_refuses_a_mirror_another_is_writing_to_and_plan_only_reads(run):
    index = pypi()
    assert run("plan", index=index).exit_code == 0
    assert not run.mirror.exists()  # a plan leaves the mirror directory alone
    asked = len(index.log)
    with writing(run.mirror):
        result = run("sync", index=index)
        assert result.exit_code == 1 and "another sync is writing to" in result.stderr
        assert len(index.log) == asked and not (run.mirror / "current").exists()
        assert run("plan", index=index).exit_code == 0
        assert "nothing is published from this directory" in run("verify").stdout
    assert run("sync", index=index).exit_code == 0
    with writing(run.mirror):  # reading needs no lock
        assert run("verify").exit_code == 0


def test_a_sync_that_could_not_read_what_a_wheel_requires_ends_with_status_1(run):
    index = Index("pypi.test")
    index.add("app", wheel("app", "1.0", ["lib>=2"]))
    index.add("lib", wheel("lib", "2.0"))
    name = "app-1.0-py3-none-any.whl"
    index.refuse.update({name + ".metadata": 6, name: 12})
    result = run("sync", index=index)
    assert result.exit_code == 1 and "Not switched" in result.stdout
    assert "what it requires could not be read" in result.stdout
    assert "Nothing was switched" in result.stderr and not (run.mirror / "current").exists()
    again = run("sync", index=index)
    assert again.exit_code == 0 and "Switched to generation 000001" in again.stdout
    assert (run.mirror / "current/pypi/simple/lib/index.json").is_file()


def test_plan_and_sync_say_which_packages_change_index(run):
    main = Index("pypi.test")
    main.add("torch", wheel("torch", "3.0"))
    main.add("six", wheel("six", "1.0"))
    assert run("sync", packages='"torch", "six"', index=main).exit_code == 0
    build = Index("pt.test")
    build.add("torch", wheel("torch", "2.0+cu1"))
    toml = TOML.format(packages='"six"') + PYTORCH
    said = "torch: leaves pypi, which no longer owns it, for pt"
    plan = run("plan", index=[main, build], toml=toml)
    assert plan.exit_code == 0 and "Given to another index" in plan.stdout
    assert said in plan.stdout
    as_json = run("plan", "--json", index=[main, build], toml=toml)
    assert json.loads(as_json.stdout)["moved"] == [said]
    assert (run.mirror / "current/pypi/simple/torch").exists()  # a plan changes nothing
    synced = run("sync", index=[main, build], toml=toml)
    assert synced.exit_code == 0 and said in synced.stdout
    assert not (run.mirror / "current/pypi/simple/torch").exists()
    assert (run.mirror / "current/pt/simple/torch/index.json").is_file()
    assert run("verify", "--hashes", toml=toml).exit_code == 0
    assert said not in run("plan", index=[main, build], toml=toml).stdout


def for_pythons(*versions):
    both = 'python = ["3.12", "3.13"]'
    assert both in TOML
    pythons = ", ".join(f'"{v}"' for v in versions)
    return TOML.format(packages='"app"').replace(both, f"python = [{pythons}]")


def by_python():
    """A package with a build for each Python, and one that only the older Python needs."""
    index = Index("pypi.test")
    index.add("app", wheel("app", "1.0", ["fast", "backport; python_version < '3.13'"]))
    index.add(
        "fast",
        wheel("fast", "1.0", tag="cp312-none-any", pad=300_000),
        wheel("fast", "1.0", tag="cp313-none-any", pad=300_000),
        wheel("fast", "1.0", tag="cp312-abi3-win_amd64"),  # for 3.12 and every later one
    )
    index.add("backport", wheel("backport", "1.0", python="<3.13"))
    return index


def on_disk(mirror, upstream="pypi"):
    return sorted(p.name for p in (mirror / upstream / "files").rglob("*") if p.is_file())


def listed(mirror, project, upstream="pypi"):
    page = mirror / "current" / upstream / "simple" / project / "index.json"
    return sorted(e["filename"] for e in json.loads(page.read_bytes())["files"])


OLD_PYTHON = [
    "backport-1.0-py3-none-any.whl",
    "backport-1.0-py3-none-any.whl.metadata",
    "fast-1.0-cp312-none-any.whl",
    "fast-1.0-cp312-none-any.whl.metadata",
]


def test_prune_removes_what_no_target_can_install_once_a_python_version_is_dropped(run):
    both, newer = for_pythons("3.12", "3.13"), for_pythons("3.13")
    index = by_python()
    assert run("sync", toml=both, index=index).exit_code == 0
    everything = on_disk(run.mirror)
    assert len(everything) == 10 and set(OLD_PYTHON) < set(everything)
    clean = run("prune", toml=both)
    assert clean.exit_code == 0 and "pypi: 0 files that no target can install" in clean.stdout

    # Python 3.12 leaves the targets. A sync only ever adds, so all of it stays, and listed.
    assert run("sync", toml=newer).exit_code == 0
    assert on_disk(run.mirror) == everything
    assert "fast-1.0-cp312-none-any.whl" in listed(run.mirror, "fast")
    assert listed(run.mirror, "backport") == ["backport-1.0-py3-none-any.whl"]
    pages = {p: p.read_bytes() for p in (run.mirror / "generations").rglob("index.*")}

    found = run("prune", toml=newer)
    assert found.exit_code == 0
    assert "pypi: 2 files that no target can install any more, 0.3 MB" in found.stdout
    assert "  fast: fast-1.0-cp312-none-any.whl" in found.stdout
    assert "  backport: backport-1.0-py3-none-any.whl" in found.stdout
    assert "abi3" not in found.stdout and "cp313" not in found.stdout
    assert "Nothing was removed. Run this again with --delete" in found.stdout
    assert on_disk(run.mirror) == everything  # and no page changed
    assert pages == {p: p.read_bytes() for p in (run.mirror / "generations").rglob("index.*")}

    with writing(run.mirror):  # as while a sync is writing
        busy = run("prune", "--delete", toml=newer)
        assert busy.exit_code == 1 and "another sync is writing" in busy.stderr
    assert on_disk(run.mirror) == everything

    removed = run("prune", "--delete", toml=newer)
    assert removed.exit_code == 0 and "Removed 4 files, 0.3 MB" in removed.stdout
    assert "Switched to generation 000002, which lists none of them" in removed.stdout
    assert on_disk(run.mirror) == sorted(set(everything) - set(OLD_PYTHON))
    assert listed(run.mirror, "fast") == [
        "fast-1.0-cp312-abi3-win_amd64.whl",
        "fast-1.0-cp313-none-any.whl",
    ]
    root = json.loads((run.mirror / "current/pypi/simple/index.json").read_bytes())
    assert [p["name"] for p in root["projects"]] == ["app", "fast"]  # nothing of backport is left
    assert not (run.mirror / "current/pypi/simple/backport").exists()
    html = (run.mirror / "current/pypi/simple/fast/index.html").read_text()
    assert "cp313-none-any" in html and "cp312-none-any" not in html
    # the generation from before lists files that are gone, so it goes too
    assert [p.name for p in (run.mirror / "generations").iterdir()] == ["000002"]

    assert run("verify", "--hashes", toml=newer).exit_code == 0
    again = run("prune", "--delete", toml=newer)
    assert again.exit_code == 0 and "Removed 0 files" in again.stdout
    assert os.readlink(run.mirror / "current") == "generations/000002"
    # and a sync does not bring them back
    asked = len(index.log)
    assert run("sync", toml=newer).exit_code == 0
    assert on_disk(run.mirror) == sorted(set(everything) - set(OLD_PYTHON))
    assert not [url for url in index.log[asked:] if "cp312-none-any" in str(url)]
    assert os.readlink(run.mirror / "current") == "generations/000002"


def test_prune_goes_by_platform_as_it_does_by_python(run):
    both = for_pythons("3.12", "3.13")
    linux = both.replace('"windows-amd64", ', "")
    assert linux != both
    assert run("sync", toml=both, index=by_python()).exit_code == 0
    found = run("prune", toml=linux)
    assert "pypi: 1 files that no target can install any more" in found.stdout
    assert "  fast: fast-1.0-cp312-abi3-win_amd64.whl" in found.stdout
    assert run("prune", "--delete", toml=linux).exit_code == 0
    assert "fast-1.0-cp312-abi3-win_amd64.whl" not in on_disk(run.mirror)
    assert len(on_disk(run.mirror)) == 8 and run("verify", "--hashes", toml=linux).exit_code == 0


def test_prune_carries_an_index_that_nothing_was_published_to(run):
    empty = '[upstream.empty]\nurl = "https://other.test/simple"\nowns = ["extra"]\n'
    both, newer = for_pythons("3.12", "3.13") + empty, for_pythons("3.13") + empty
    assert run("sync", toml=both, index=[by_python(), Index("other.test")]).exit_code == 0
    kept = (run.mirror / "current/empty/unavailable.json").read_bytes()
    root = (run.mirror / "current/empty/simple/index.json").read_bytes()
    assert json.loads(root)["projects"] == []  # its list of projects, which is empty
    assert "Switched to generation 000002" in run("prune", "--delete", toml=newer).stdout
    # its empty list, what it holds beside pages, and its link to its files are carried on
    assert (run.mirror / "current/empty/simple/index.json").read_bytes() == root
    assert (run.mirror / "current/empty/unavailable.json").read_bytes() == kept
    assert (run.mirror / "current/empty/files").is_dir()
    checked = run("verify", "--hashes", toml=newer)
    assert checked.exit_code == 0 and "empty: 0 files checked, 0 problems" in checked.stdout


def test_prune_covers_an_index_that_is_no_longer_configured(run):
    both, newer = for_pythons("3.12", "3.13"), for_pythons("3.13")
    other = Index("other.test")
    other.add("extra", wheel("extra", "1.0", tag="cp312-none-any"), wheel("extra", "2.0"))
    second = '[upstream.other]\nurl = "https://other.test/simple"\npackages = ["extra"]\n'
    second += 'owns = ["extra"]\n'
    assert run("sync", toml=both + second, index=[by_python(), other]).exit_code == 0
    assert len(on_disk(run.mirror, "other")) == 4
    # the index leaves the configuration, and what it serves stays, until this
    assert run("sync", toml=newer).exit_code == 0 and len(listed(run.mirror, "extra", "other")) == 2
    removed = run("prune", "--delete", toml=newer)
    assert "other: 1 files that no target can install any more" in removed.stdout
    assert listed(run.mirror, "extra", "other") == ["extra-2.0-py3-none-any.whl"]
    assert on_disk(run.mirror, "other") == [
        "extra-2.0-py3-none-any.whl",
        "extra-2.0-py3-none-any.whl.metadata",
    ]
    assert run("sync", toml=newer).exit_code == 0  # which carries the trimmed pages on
    assert listed(run.mirror, "extra", "other") == ["extra-2.0-py3-none-any.whl"]


def test_a_prune_that_fails_partway_leaves_a_sound_mirror_and_the_next_one_finishes(
    run, monkeypatch
):
    both, newer = for_pythons("3.12", "3.13"), for_pythons("3.13")
    assert run("sync", toml=both, index=by_python()).exit_code == 0
    real, calls = prune_module.discard, []

    def failing(paths):
        calls.append(paths)
        if len(calls) == 2:
            raise OSError("the disk went away")
        real(paths)

    monkeypatch.setattr(prune_module, "discard", failing)
    failed = run("prune", "--delete", toml=newer)
    assert failed.exit_code == 1 and isinstance(failed.exception, OSError)
    assert len(on_disk(run.mirror)) == 9  # one of the four went
    # no page names a file that is gone: the pages were changed first
    assert run("verify", "--hashes", toml=newer).exit_code == 0
    monkeypatch.setattr(prune_module, "discard", real)
    found = run("prune", toml=newer)
    assert "pypi: 0 files that no target can install" in found.stdout
    assert "pypi: 3 files that no page lists" in found.stdout
    assert "Removed 3 files" in run("prune", "--delete", toml=newer).stdout
    assert on_disk(run.mirror) == sorted(set(on_disk(run.mirror)) - set(OLD_PYTHON))
    assert len(on_disk(run.mirror)) == 6


@needs_uv
def test_a_mirror_pruned_of_a_python_version_still_resolves_for_the_ones_left(run):
    both, newer = for_pythons("3.12", "3.13"), for_pythons("3.13")
    assert run("sync", toml=both, index=by_python()).exit_code == 0
    assert run("prune", "--delete", toml=newer).exit_code == 0
    result = run("verify", "--hashes", "--resolve", toml=newer)
    assert result.exit_code == 0 and "0 failed" in result.stdout


def test_prune_refuses_a_current_that_leads_nowhere(run, tmp_path, monkeypatch):
    assert run("sync").exit_code == 0
    files = sorted(p for p in (run.mirror / "pypi/files").rglob("*") if p.is_file())
    assert len(files) == 8  # four wheels, and the metadata of each
    (run.mirror / "generations/000001").rename(tmp_path / "elsewhere")
    asked = []
    monkeypatch.setattr(prune_module, "discard", lambda paths: asked.extend(paths))
    for args in (("prune",), ("prune", "--delete")):
        result = run(*args)
        assert result.exit_code == 1 and "nothing was pruned" in result.stderr
        assert "current points to generations/000001, which is not there" in result.stderr
    # and with the link gone altogether, where no generation counts as the one in use
    (tmp_path / "elsewhere").rename(run.mirror / "generations/000001")
    (run.mirror / "current").unlink()
    result = run("prune", "--delete")
    assert result.exit_code == 1 and "nothing was pruned" in result.stderr
    assert "current is missing, though generation 000001 is there" in result.stderr
    assert asked == [] and all(p.is_file() for p in files)


def test_prune_holds_the_writer_lock_until_the_removing_has_stopped(run, monkeypatch):
    assert run("sync").exit_code == 0
    extra = run.mirror / "pypi/files/ab/abcd/old-1.0-py3-none-any.whl"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"listed by no page")
    removing, go_on = threading.Event(), threading.Event()

    def paused(paths):
        removing.set()
        assert go_on.wait(20)

    monkeypatch.setattr(prune_module, "discard", paused)
    config = load(run.mirror.parent / "castorwheel.toml")

    def second_writer():
        with writing(run.mirror):
            pass

    async def stopped_midway():
        task = asyncio.create_task(cli.pruning(config, Out(plain=True), True, 10))
        assert await asyncio.to_thread(removing.wait, 20)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # the command has been stopped, and its worker is still removing
        with pytest.raises(Busy, match="another sync is writing"):
            second_writer()
        go_on.set()
        await asyncio.get_running_loop().shutdown_default_executor()
        second_writer()  # only now

    asyncio.run(stopped_midway())


def test_prune_removes_what_no_page_lists_only_when_told_to(run):
    main = Index("pypi.test")
    main.add("torch", wheel("torch", "3.0"))
    main.add("six", wheel("six", "1.0"))
    refused = run("prune", "--delete", index=main)
    assert refused.exit_code == 1 and "no generation in use yet" in refused.stderr
    assert run("sync", packages='"torch", "six"', index=main).exit_code == 0
    clean = run("prune", packages='"torch", "six"')
    assert clean.exit_code == 0 and "pypi: 0 files that no page lists" in clean.stdout
    assert "--delete" not in clean.stdout

    build = Index("pt.test")
    build.add("torch", wheel("torch", "2.0+cu1"))
    toml = TOML.format(packages='"six"') + PYTORCH
    assert run("sync", index=[main, build], toml=toml).exit_code == 0
    old = sorted((run.mirror / "pypi/files").rglob("torch-3.0-*"))
    assert [p.name for p in old] == [
        "torch-3.0-py3-none-any.whl",
        "torch-3.0-py3-none-any.whl.metadata",
    ]  # a sync keeps them, for lock files that hold the address

    listed = run("prune", toml=toml)
    assert listed.exit_code == 0 and "pypi: 2 files that no page lists" in listed.stdout
    assert "pt: 0 files that no page lists" in listed.stdout
    assert str(old[0].relative_to(run.mirror)) in listed.stdout
    assert "Nothing was removed" in listed.stdout and all(p.is_file() for p in old)

    with writing(run.mirror):  # as while a sync is putting files in place
        busy = run("prune", "--delete", toml=toml)
        assert busy.exit_code == 1 and "another sync is writing" in busy.stderr
        assert run("prune", toml=toml).exit_code == 0 and all(p.is_file() for p in old)

    # pages that are damaged say nothing about what they list, so nothing is pruned by them
    page = run.mirror / "current/pypi/simple/six/index.json"
    kept_aside = page.read_bytes()
    page.unlink()
    for args in (("prune",), ("prune", "--delete")):
        damaged = run(*args, toml=toml)
        assert damaged.exit_code == 1 and "pages of pypi are damaged" in damaged.stderr
        assert "pypi/simple/six/index.json is missing" in damaged.stderr
    assert list((run.mirror / "pypi/files").rglob("six-1.0-*.whl")) and all(
        p.is_file() for p in old
    )
    page.write_bytes(kept_aside)

    generations = sorted(p.name for p in (run.mirror / "generations").iterdir())
    assert generations == ["000001", "000002"]  # the first still lists torch on pypi
    removed = run("prune", "--delete", toml=toml)
    assert removed.exit_code == 0 and "Removed 2 files" in removed.stdout
    assert not any(p.exists() for p in old) and not old[0].parent.parent.exists()
    # no page had to change, so no generation was made, and the one that listed them went
    assert [p.name for p in (run.mirror / "generations").iterdir()] == ["000002"]
    assert "Switched to generation" not in removed.stdout
    kept = {p.name for p in (run.mirror).glob("*/files/*/*/*.whl")}
    assert kept == {"six-1.0-py3-none-any.whl", "torch-2.0+cu1-py3-none-any.whl"}
    assert run("verify", "--hashes", toml=toml).exit_code == 0
    assert "Removed 0 files" in run("prune", "--delete", toml=toml).stdout
    assert run("sync", index=[main, build], toml=toml).exit_code == 0


BY_PYTHON = """ "lib<2; python_version < '3.13'", "lib>=2; python_version >= '3.13'" """


@needs_uv
def test_requirements_split_by_python_version_are_each_met_on_their_own_targets(run):
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1"), wheel("lib", "2"))
    assert run("sync", packages=BY_PYTHON, index=index).exit_code == 0
    page = json.loads((run.mirror / "current/pypi/simple/lib/index.json").read_bytes())
    assert len(page["files"]) == 2
    result = run("verify", "--hashes", "--resolve", packages=BY_PYTHON)
    assert result.exit_code == 0 and "4 checks, 0 failed, 0 skipped" in result.stdout


@needs_uv
def test_a_requirement_for_another_platform_is_neither_mirrored_nor_checked(run):
    linux = TARGETS.replace('"windows-amd64", ', "")
    upstream = '[upstream.pypi]\nurl = "https://pypi.test/simple/"\npackages = '
    toml = linux + upstream + """["winonly; sys_platform == 'win32'", "lib"]"""
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1"))
    index.add("winonly", wheel("winonly", "1"))
    synced = run("sync", index=index, toml=toml)
    assert synced.exit_code == 0 and "applies to no target" in synced.stdout
    assert not (run.mirror / "current/pypi/simple/winonly").exists()
    assert not any("winonly" in line for line in index.log)
    result = run("verify", "--resolve", toml=toml)
    assert result.exit_code == 0 and "2 checks, 0 failed, 0 skipped" in result.stdout


@needs_uv
def test_requirements_that_contradict_each_other_fail_for_the_target_they_meet_on(run):
    conflict = """ "lib<2", "lib>=2; python_version >= '3.13'" """
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1"), wheel("lib", "2"))
    synced = run("sync", packages=conflict, index=index)
    assert "pypi/lib<2,>=2, needed by the configuration for python 3.13 on" in synced.stdout
    result = run("verify", "--resolve", packages=conflict)
    # six checks of one requirement on one target, and two of the pair where both apply
    assert result.exit_code == 1 and "8 checks, 4 failed, 0 skipped" in result.stdout
    assert "lib>=2; python_version >= '3.13' for python 3.13 on windows-amd64" in result.stdout


@needs_uv
def test_requirements_that_each_pass_alone_fail_together_on_the_target_they_share(run):
    # Python 3.12 may have any lib, so both releases are mirrored. On 3.13 one requirement
    # is met by lib 1 and the other by lib 2, and no release meets both.
    packages = """ "lib; python_version < '3.13'", "lib<2; python_version >= '3.13'",
        "LIB >= 2 ; python_version >= '3.13'" """
    index = Index("pypi.test")
    index.add("lib", wheel("lib", "1"), wheel("lib", "2"))
    synced = run("sync", packages=packages, index=index)
    assert "pypi/lib<2,>=2, needed by the configuration for python 3.13 on" in synced.stdout
    page = json.loads((run.mirror / "current/pypi/simple/lib/index.json").read_bytes())
    assert len(page["files"]) == 2
    result = run("verify", "--resolve", "--strict", packages=packages)
    assert result.exit_code == 1 and "8 checks, 2 failed, 0 skipped" in result.stdout
    assert (
        "pypi: lib<2,>=2 for python 3.13 on windows-amd64, python 3.13 on ubuntu" in result.stdout
    )
    assert "apply together on this target, and nothing in the mirror meets them all" in (
        result.stdout
    )
    # requirements that do agree on a target are resolved as one, and pass
    agreeing = """ "lib>=1", "lib<2; python_version >= '3.13'" """
    assert run("sync", packages=agreeing, index=index).exit_code == 0
    result = run("verify", "--resolve", "--strict", packages=agreeing)
    assert result.exit_code == 0 and "8 checks, 0 failed, 0 skipped" in result.stdout


@pytest.mark.parametrize("damage", ["target gone", "not a link"])
@pytest.mark.parametrize("hashes", [(), ("--hashes",)])
def test_verify_and_sync_refuse_a_current_that_leads_nowhere(run, tmp_path, damage, hashes):
    assert run("sync").exit_code == 0
    if damage == "target gone":  # the link is there, and the generation it names is not
        (run.mirror / "generations/000001").rename(tmp_path / "elsewhere")
        said = "current points to generations/000001, which is not there"
    else:  # as a copy that followed links leaves it
        (run.mirror / "current").unlink()
        shutil.copytree(run.mirror / "generations/000001", run.mirror / "current")
        said = "current is not a symbolic link"
    result = run("verify", *hashes)
    assert result.exit_code == 1 and said in result.stdout
    assert "pypi: 0 files checked, 1 problems" in result.stdout
    synced = run("sync")
    assert (
        synced.exit_code == 1 and said in synced.stderr and "Nothing was changed" in (synced.stderr)
    )
    assert not (run.mirror / "generations/000002").exists()


def test_verify_fails_on_a_copy_that_lost_its_current_link(run):
    assert run("sync").exit_code == 0 and run("verify", "--hashes").exit_code == 0
    (run.mirror / "current").unlink()  # as `rsync -r` without `-l` leaves a copy
    result = run("verify", "--hashes")
    assert result.exit_code == 1 and "pypi: 0 files checked, 1 problems" in result.stdout
    assert "current is missing, though generation 000001 is there" in result.stdout
    assert f"ln -s generations/000001 {run.mirror}/current" in result.stdout


def catalogs(mirror):
    """Every page of every generation, by path."""
    return {
        str(p.relative_to(mirror)): p.read_bytes()
        for p in sorted((mirror / "generations").rglob("index.*"))
        if "files" not in p.relative_to(mirror).parts
    }


def test_a_sync_keeps_the_generations_of_a_mirror_that_lost_its_current_link(run, tmp_path):
    index = pypi()
    index.add("six", wheel("six", "1.0"))
    assert run("sync", index=index).exit_code == 0  # app, and lib which it needs
    assert run("sync", packages='"six"').exit_code == 0  # generation 2 lists six as well
    assert sorted(p.name for p in (run.mirror / "generations").iterdir()) == ["000001", "000002"]
    before = catalogs(run.mirror)
    assert any("000001/pypi/simple/lib" in p for p in before)
    assert any("000002/pypi/simple/six" in p for p in before)
    (run.mirror / "current").rename(tmp_path / "current")  # the link alone goes

    checked = run("verify", "--hashes", packages='"six"')
    assert checked.exit_code == 1 and "current is missing" in checked.stdout
    result = run("sync", packages='"six"')
    assert result.exit_code == 1 and "Nothing was changed" in result.stderr
    assert "current is missing, though generations 000001 and 000002 are there" in result.stderr
    assert f"ln -s generations/000002 {run.mirror}/current" in result.stderr
    assert catalogs(run.mirror) == before and not (run.mirror / "current").is_symlink()

    # the recovery the message gives
    os.symlink("generations/000002", run.mirror / "current")
    assert run("verify", "--hashes", packages='"six"').exit_code == 0
    assert run("sync", packages='"six"').exit_code == 0 and catalogs(run.mirror) == before


def test_a_first_sync_that_stopped_just_before_its_switch_is_taken_up_again(run, monkeypatch):
    real = store_module._move

    def stop_at_the_switch(source, target):
        if target.name == "current":
            raise KeyboardInterrupt
        return real(source, target)

    monkeypatch.setattr(store_module, "_move", stop_at_the_switch)
    assert run("sync").exit_code == 130
    # the generation is whole and was never switched to, which its pointer says
    assert [p.name for p in (run.mirror / "generations").iterdir()] == ["000001"]
    assert not (run.mirror / "current").is_symlink()
    assert os.readlink(run.mirror / ".current-next") == "generations/000001"
    monkeypatch.setattr(store_module, "_move", real)
    assert run("sync").exit_code == 0
    assert os.readlink(run.mirror / "current") == "generations/000001"
    assert not (run.mirror / ".current-next").is_symlink()
    assert run("verify", "--hashes").exit_code == 0


def test_the_mirror_option_names_the_directory_that_is_checked(run, tmp_path):
    assert run("sync").exit_code == 0
    copy = tmp_path / "copy"
    shutil.copytree(run.mirror, copy, symlinks=True)
    shutil.rmtree(copy / "generations/000001/pypi/simple/lib")
    # the configuration names the sound mirror. The copy is what is asked about
    sound = run("verify")
    assert sound.exit_code == 0 and f"Checking {run.mirror}" in sound.stdout
    damaged = run("--mirror", str(copy), "verify", where=True)
    assert damaged.exit_code == 1 and f"Checking {copy}" in damaged.stdout
    assert "the index lists lib" in damaged.stdout
    absent = run("--mirror", str(tmp_path / "typo"), "verify")
    assert absent.exit_code == 1 and "is not a directory, so there is no mirror" in absent.stderr


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_the_log_is_styled_only_for_a_person_at_a_terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("JOURNAL_STREAM", raising=False)
    assert isinstance(setup_logging(stream=Terminal()), RichHandler)
    assert not isinstance(setup_logging(stream=Terminal(), plain=True), RichHandler)
    monkeypatch.setenv("TERM", "dumb")
    assert not isinstance(setup_logging(stream=Terminal()), RichHandler)

    piped = io.StringIO()
    setup_logging(stream=piped)
    LOG.info("500 of 2054 files in place")
    LOG.debug("not shown unless asked for")
    line = piped.getvalue()
    assert line.endswith(" INFO 500 of 2054 files in place\n") and line.count("\n") == 1
    assert "\x1b" not in line and "\r" not in line

    monkeypatch.setenv("JOURNAL_STREAM", "8:12345")  # journald adds the time itself
    journal = io.StringIO()
    setup_logging(stream=journal, verbose=True)
    LOG.debug("detail")
    assert journal.getvalue() == "DEBUG detail\n"


def test_results_are_plain_text_when_piped():
    piped = io.StringIO()
    Out(stream=piped).line("FAILED (1):", "bold red")
    assert piped.getvalue() == "FAILED (1):\n"
    shown = Terminal()
    Out(stream=shown).line("x" * 300)
    assert shown.getvalue().count("\n") == 1  # a long line is left for the terminal to wrap


def test_the_system_log_gets_plain_lines(tmp_path):
    address = str(tmp_path / "log")
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as listener:
        listener.bind(address)
        listener.settimeout(5)
        handler = setup_logging(syslog=address)
        LOG.warning("pypi.org asked for a pause of 30 seconds")
        got = listener.recv(4096).decode()
        handler.close()
    assert got.startswith("<12>castorwheel[") and "\x1b" not in got
    assert got.rstrip("\x00").endswith("]: pypi.org asked for a pause of 30 seconds")
    with pytest.raises(RuntimeError, match="cannot reach the system log"):
        setup_logging(syslog=str(tmp_path / "absent"))


@pytest.fixture(autouse=True)
def quiet_afterwards():
    yield
    for handler in LOG.handlers:
        handler.close()
    LOG.handlers[:] = [logging.NullHandler()]


def test_prune_does_not_take_an_index_that_lost_its_pages_for_one_that_lists_nothing(
    run, tmp_path, monkeypatch
):
    """A copy can arrive with `current` and every file in place and an index's pages gone.
    No page then names a file, and that must not mean that every file may go."""
    assert run("sync").exit_code == 0 and run("sync").exit_code == 0
    files = {p for p in (run.mirror / "pypi/files").rglob("*") if p.is_file()}
    assert len(files) == 8
    (run.mirror / "current/pypi/simple").rename(tmp_path / "saved-simple")
    generations = sorted(p.name for p in (run.mirror / "generations").iterdir())
    candidates = []
    monkeypatch.setattr(prune_module, "discard", candidates.extend)
    preview = run("prune")
    removal = run("prune", "--delete")
    assert all(p.is_file() for p in files)
    assert (preview.exit_code, removal.exit_code, candidates) == (1, 1, []), preview.stdout
    said = " ".join(removal.stderr.split())
    # the same words, whatever second each was logged in
    assert said.split(" ERROR ")[1:] == " ".join(preview.stderr.split()).split(" ERROR ")[1:] != []
    assert "pypi holds 8 files, and generation" in said
    assert "no list of projects for it at pypi/simple/index.json" in said
    assert "nothing was pruned" in said
    # the way back is the pages, and a sync only where there is nothing to bring back
    assert "restore its pages from a complete copy of this generation before any sync" in said
    assert "A sync cannot bring back a release that has since left the upstream index" in said
    assert "Only if pypi was never published, or you know that it served nothing, run" in said
    # refused before anything was changed: the earlier generations are still there
    assert sorted(p.name for p in (run.mirror / "generations").iterdir()) == generations
    (tmp_path / "saved-simple").rename(run.mirror / "current/pypi/simple")
    assert run("prune").exit_code == 0


def test_prune_leaves_the_files_of_an_index_that_no_sync_has_published(run):
    """They may be a sync's downloads, or an index whose whole part of the generation was
    lost on the way. The pages cannot say which."""
    assert run("sync").exit_code == 0
    staged = run.mirror / "added/files/ab/abcd/new-1.0-py3-none-any.whl"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"placed by a sync that has not switched")
    refused = run("prune", "--delete")
    assert refused.exit_code == 1 and staged.is_file()
    said = " ".join(refused.stderr.split())
    assert "added holds 1 files" in said and "added is not in the configuration" in said


def put(path, data):
    """Replace a page as a copy would. A page that did not change is a hard link to the
    one in the generation before, which writing in place would change as well."""
    path.unlink()
    path.write_bytes(data)


@pytest.mark.parametrize("behind", ["index.json", "index.html"])
def test_a_project_whose_two_pages_are_of_different_generations_is_not_gone_by(
    run, tmp_path, monkeypatch, behind
):
    """A copy can bring one of a project's two pages from an earlier generation. Each page
    is sound by itself. A file that only the other one names is still one a client is
    given, so it is not for `prune` to take, and `verify` says that the two disagree."""
    index = pypi()
    assert run("sync", index=index).exit_code == 0
    project = run.mirror / "current/pypi/simple/app"
    earlier = (project / behind).read_bytes()
    added = wheel("app", "3.0")
    index.add("app", added)
    for path in (tmp_path / "state/cache/pages").rglob("*"):
        os.utime(path, (0, 0))  # and the sync asks upstream again
    assert run("sync", index=index).exit_code == 0
    assert "pypi: 5 files checked, 0 problems" in run("verify", "--hashes").stdout
    put(project / behind, earlier)
    ahead = "index.html" if behind == "index.json" else "index.json"
    assert added[0] in (project / ahead).read_text()
    files = {p for p in (run.mirror / "pypi/files").rglob("*") if p.is_file()}
    assert len(files) == 10
    candidates = []
    monkeypatch.setattr(prune_module, "discard", candidates.extend)
    checked = run("verify", "--hashes")
    preview = run("prune")
    removal = run("prune", "--delete")
    assert all(p.is_file() for p in files)
    assert (checked.exit_code, preview.exit_code, removal.exit_code, candidates) == (
        1,
        1,
        1,
        [],
    ), (checked.stdout, [p.name for p in candidates])
    disagree = f"pypi/simple/app/index.html and index.json disagree about {added[0]}"
    assert disagree in checked.stdout and checked.stdout.count("disagree") == 1
    for refused in (preview, removal):
        said = " ".join(refused.stderr.split())
        assert disagree in said and "pages of pypi are damaged" in said
        assert "nothing can be pruned" in said
    # refused before anything was changed: no generation was made, and none was removed
    assert sorted(p.name for p in (run.mirror / "generations").iterdir()) == ["000001", "000002"]


@pytest.mark.parametrize("arrived", ["index.html", "index.json"])
def test_a_project_of_which_one_page_arrived_and_no_list_names_it_is_not_passed_over(
    run, tmp_path, monkeypatch, arrived
):
    """A copy can bring a new project's files and one of its two pages, and neither of the
    index's lists that name it. A client that asks for the project by name is still given
    that page, so the project is the index's to answer for, and its files are not unlisted."""
    index, both = pypi(), '"app>=1", "radio"'
    assert run("sync", index=index).exit_code == 0
    simple = run.mirror / "current/pypi/simple"
    lists = {name: (simple / name).read_bytes() for name in ("index.html", "index.json")}
    radio = wheel("radio", "1")
    index.add("radio", radio)
    assert run("sync", packages=both, index=index).exit_code == 0
    whole = run("verify", "--hashes", packages=both)
    assert whole.exit_code == 0 and "pypi: 5 files checked, 0 problems" in whole.stdout
    for name, data in lists.items():
        put(simple / name, data)
    lost = "index.json" if arrived == "index.html" else "index.html"
    (simple / "radio" / lost).rename(tmp_path / "elsewhere")
    assert radio[0] in (simple / "radio" / arrived).read_text()
    files = {p for p in (run.mirror / "pypi/files").rglob("*") if p.is_file()}
    assert len(files) == 10
    candidates = []
    monkeypatch.setattr(prune_module, "discard", candidates.extend)
    checked = run("verify", "--hashes", packages=both)
    preview = run("prune", packages=both)
    removal = run("prune", "--delete", packages=both)
    assert all(p.is_file() for p in files)
    assert (checked.exit_code, preview.exit_code, removal.exit_code, candidates) == (
        1,
        1,
        1,
        [],
    ), (checked.stdout, [p.name for p in candidates])
    assert "pypi/simple/radio has pages, but the index does not list radio" in checked.stdout
    assert f"pypi/simple/radio/{lost} is missing" in checked.stdout
    # the files of a page that is there are checked, and those of one that is not cannot be
    count = 5 if arrived == "index.json" else 4
    assert f"pypi: {count} files checked, 2 problems" in checked.stdout
    for refused in (preview, removal):
        said = " ".join(refused.stderr.split())
        assert "pages of pypi are damaged" in said and "nothing can be pruned" in said
    assert sorted(p.name for p in (run.mirror / "generations").iterdir()) == ["000001", "000002"]


@pytest.mark.parametrize("differs", ["/{sha}/", "#sha256={sha}"], ids=["address", "hash"])
def test_two_pages_that_send_a_client_to_different_files_of_one_name_disagree(
    run, monkeypatch, differs
):
    """The name alone does not say which file a page gives: its address and its hash do."""
    assert run("sync").exit_code == 0
    project = run.mirror / "current/pypi/simple/app"
    name = "app-2.0-py3-none-any.whl"
    (entry,) = (
        e
        for e in json.loads((project / "index.json").read_bytes())["files"]
        if e["filename"] == name
    )
    sha = entry["hashes"]["sha256"]
    text = (project / "index.html").read_text()
    assert text.count(differs.format(sha=sha)) == 1
    put(
        project / "index.html",
        text.replace(differs.format(sha=sha), differs.format(sha="0" * 64)).encode(),
    )
    candidates = []
    monkeypatch.setattr(prune_module, "discard", candidates.extend)
    checked = run("verify")
    assert checked.exit_code == 1 and "pypi: 4 files checked, 1 problems" in checked.stdout
    assert f"pypi/simple/app/index.html and index.json disagree about {name}" in checked.stdout
    for args in (("prune",), ("prune", "--delete")):
        refused = run(*args)
        assert refused.exit_code == 1 and "pages of pypi are damaged" in refused.stderr
    assert candidates == []


APART = {
    "python in json": "the Python that {name} requires",
    "python in html": "the Python that {name} requires",
    "withdrawn": "whether {name} is withdrawn",
    "metadata": "the metadata of {name}",
}


@pytest.mark.parametrize("differs", APART)
def test_two_pages_that_say_different_things_of_one_file_disagree(run, monkeypatch, differs):
    """The pages can send a client to the same file and still not say the same of it. Which
    Python a file requires decides whether `prune` takes it for one that no target can
    install, and it reads that from the JSON page alone. A copy that brought only the HTML
    page up to date would have it remove a wheel that the HTML page gives to a client."""
    assert run("sync").exit_code == 0
    project = run.mirror / "current/pypi/simple/app"
    name = "app-2.0-py3-none-any.whl"
    data = json.loads((project / "index.json").read_bytes())
    (entry,) = (e for e in data["files"] if e["filename"] == name)
    text = (project / "index.html").read_text()
    link = f'#sha256={entry["hashes"]["sha256"]}"'
    assert text.count(link) == 1 and "data-requires-python" not in text
    if differs == "python in json":  # 3.12 and 3.13 are the targets, so nothing installs it
        entry["requires-python"] = ">=3.14"
    elif differs == "python in html":
        text = text.replace(link, f'{link} data-requires-python="&gt;=3.14"')
    elif differs == "withdrawn":
        entry["yanked"] = "it does not start"
    else:  # under both of the names that the HTML page gives it
        was = "sha256=" + entry["core-metadata"]["sha256"]
        assert text.count(f'metadata="{was}"') == 2
        text = text.replace(f'metadata="{was}"', 'metadata="sha256=' + "0" * 64 + '"')
    put(project / "index.json", json.dumps(data).encode())
    put(project / "index.html", text.encode())
    files = {p for p in (run.mirror / "pypi/files").rglob("*") if p.is_file()}
    candidates = []
    monkeypatch.setattr(prune_module, "discard", candidates.extend)
    checked = run("verify")
    preview = run("prune")
    removal = run("prune", "--delete")
    assert all(p.is_file() for p in files)
    assert (checked.exit_code, preview.exit_code, removal.exit_code, candidates) == (
        1,
        1,
        1,
        [],
    ), (checked.stdout, removal.stdout, [p.name for p in candidates])
    said = "pypi/simple/app/index.html and index.json disagree about "
    said += APART[differs].format(name=name)
    assert said in checked.stdout and checked.stdout.count("disagree") == 1
    for refused in (preview, removal):
        assert said in " ".join(refused.stderr.split())
        assert "pages of pypi are damaged" in refused.stderr
    # refused before anything was changed: the pages still list the file
    assert [p.name for p in (run.mirror / "generations").iterdir()] == ["000001"]


@pytest.mark.parametrize("wrong", ["filename", "hash"])
def test_a_page_whose_name_or_hash_for_a_file_is_not_that_of_its_address_is_refused(
    run, monkeypatch, wrong
):
    """A client and `verify` follow the address. `prune` keeps the file that the name and
    the hash say, which is another one once they do not belong to the address, and the
    file a client is sent to would go as one that no page lists."""
    assert run("sync").exit_code == 0
    project = run.mirror / "current/pypi/simple/app"
    name = "app-2.0-py3-none-any.whl"
    data = json.loads((project / "index.json").read_bytes())
    (entry,) = (e for e in data["files"] if e["filename"] == name)
    sha = entry["hashes"]["sha256"]
    text = (project / "index.html").read_text()
    assert entry["url"].endswith(f"/{sha}/{name}") and f"/{sha}/{name}#sha256={sha}" in text
    if wrong == "filename":  # one character of it, and the HTML page is as it was
        entry["filename"] = name.replace("2.0", "2.1")
    else:  # in both pages alike, so that they agree with each other
        entry["hashes"]["sha256"] = "0" * 64
        put(project / "index.html", text.replace(f"#sha256={sha}", "#sha256=" + "0" * 64).encode())
    put(project / "index.json", json.dumps(data).encode())
    files = {p for p in (run.mirror / "pypi/files").rglob("*") if p.is_file()}
    candidates = []
    monkeypatch.setattr(prune_module, "discard", candidates.extend)
    checked = run("verify")
    preview = run("prune")
    removal = run("prune", "--delete")
    assert all(p.is_file() for p in files)
    assert (checked.exit_code, preview.exit_code, removal.exit_code, candidates) == (
        1,
        1,
        1,
        [],
    ), (checked.stdout, [p.name for p in candidates])
    said = f"pypi/simple/app/index.json gives {entry['filename']} an address that is not where"
    assert said in checked.stdout and "pypi: 4 files checked, 1 problems" in checked.stdout
    for refused in (preview, removal):
        assert said in " ".join(refused.stderr.split())
        assert "pages of pypi are damaged" in refused.stderr
    assert [p.name for p in (run.mirror / "generations").iterdir()] == ["000001"]


@pytest.mark.parametrize(
    "page",
    ["{}", '{"files":null}', "{", '{"files":[{"filename":"app-2.0-py3-none-any.whl"}]}'],
    ids=["no files", "files that are no list", "cut short", "an entry cut short"],
)
@pytest.mark.parametrize("flags", [(), ("--hashes", "--resolve")])
def test_verify_names_a_page_that_cannot_be_read_whatever_else_it_was_asked_to_check(
    run, page, flags
):
    """What a client can install is read from the same pages. It is not looked into once
    one of them cannot be read, since that would end in an error that names no page."""
    assert run("sync").exit_code == 0
    put(run.mirror / "current/pypi/simple/app/index.json", page.encode())
    result = run("verify", *flags)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert "pypi: 2 files checked, 1 problems" in result.stdout
    assert "pypi/simple/app/index.json does not hold a list of files" in result.stdout
    unresolved = "What a client can install was not checked" in result.stdout
    assert unresolved == bool(flags) and " checks, " not in result.stdout
    assert "Traceback" not in result.stderr


def test_the_pages_of_projects_are_read_where_the_list_of_projects_cannot_be(run):
    """A list of projects that is damaged leaves the pages that are there to go by, and
    one of those that cannot be read is named beside it, not left to end the check."""
    assert run("sync").exit_code == 0
    simple = run.mirror / "current/pypi/simple"
    put(simple / "index.json", b"{")
    put(simple / "app/index.json", b"{")
    result = run("verify", "--hashes", "--resolve")
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert "pypi: 2 files checked, 2 problems" in result.stdout
    assert "pypi/simple/index.json does not hold a list of projects" in result.stdout
    assert "pypi/simple/app/index.json does not hold a list of files" in result.stdout


def test_a_list_of_projects_that_is_not_text_is_a_problem_like_any_other(run):
    assert run("sync").exit_code == 0
    put(run.mirror / "current/pypi/simple/index.html", b"\xff\xfe\x00 not a page")
    result = run("verify")
    assert result.exit_code == 1 and "pypi: 4 files checked, 2 problems" in result.stdout
    assert "pypi/simple/index.html and index.json disagree about app" in result.stdout
    assert "pypi/simple/index.html and index.json disagree about lib" in result.stdout


def test_a_project_page_that_cannot_be_read_is_named_and_nothing_is_pruned_by_it(run):
    assert run("sync").exit_code == 0
    project = run.mirror / "current/pypi/simple/app"
    whole = (project / "index.json").read_bytes()
    for damaged in (whole[: len(whole) // 2], b'{"files": 3}', b"[]"):
        put(project / "index.json", damaged)
        checked = run("verify", "--hashes")
        assert checked.exit_code == 1, checked.stdout
        # the files of the pages that can be read are still checked
        assert "pypi: 2 files checked, 1 problems" in checked.stdout
        assert "pypi/simple/app/index.json does not hold a list of files" in checked.stdout
        refused = run("prune", "--delete")
        assert refused.exit_code == 1 and "pages of pypi are damaged" in refused.stderr
    put(project / "index.json", whole)
    assert run("verify", "--hashes").exit_code == 0 and run("prune").exit_code == 0


@pytest.mark.parametrize("lost", [False, True], ids=["pages in place", "pages lost and restored"])
def test_a_release_that_left_upstream_stays_listed_when_the_pages_are_put_back_first(
    run, tmp_path, lost
):
    """A sync keeps what an index served by reading the pages that are there. So for an
    index whose pages were lost, the pages come back first, as the refusal says. A sync
    made without them could not list the release again, and its files would be unlisted."""
    index = pypi()
    old = "app-1.0-py3-none-any.whl"
    assert run("sync", index=index).exit_code == 0
    del index.projects["app"][old]  # upstream no longer serves it
    for path in (tmp_path / "state/cache/pages").rglob("*"):
        os.utime(path, (0, 0))  # and the sync asks upstream again
    if lost:
        pages = run.mirror / "current/pypi/simple"
        saved = pages.rename(tmp_path / "saved-simple")
        assert run("prune").exit_code == 1
        saved.rename(pages)
    assert run("sync", index=index).exit_code == 0
    assert old in listed(run.mirror, "app")
    preview = run("prune")
    assert preview.exit_code == 0 and old not in preview.stdout


def test_prune_does_not_send_an_index_that_left_the_configuration_to_a_sync(run, tmp_path):
    """A sync carries such an index on as it finds it, and writes no pages for it. Its
    pages can only come back from a copy."""
    other = Index("other.test")
    other.add("radio", wheel("radio", "1.0"))
    main = TOML.format(packages='"app>=1"')
    extra = '[upstream.other]\nurl = "https://other.test/simple"\npackages = ["radio"]\n'
    extra += 'owns = ["radio"]\n'
    assert run("sync", toml=main + extra, index=[pypi(), other]).exit_code == 0
    assert run("sync", toml=main).exit_code == 0
    (run.mirror / "current/other/simple").rename(tmp_path / "saved-other")
    for _ in range(2):  # a sync in between changes nothing about it
        refused = run("prune", toml=main)
        said = " ".join(refused.stderr.split())
        assert refused.exit_code == 1 and "other holds 2 files" in said
        assert "other is not in the configuration, so no sync writes its pages" in said
        assert "restore its pages from a complete copy of this generation" in said
        assert "castorwheel sync" not in said
        assert run("sync", toml=main).exit_code == 0
    (tmp_path / "saved-other").rename(run.mirror / "current/other/simple")
    assert run("prune", toml=main).exit_code == 0


def test_an_index_that_prune_emptied_is_finished_by_the_next_run(run, monkeypatch):
    """Every file of the index is for Python 3.12. The first run takes them off its pages
    and is stopped before it removes them. The index then lists nothing, and says so, which
    is what lets the next run remove the files."""
    other = Index("other.test")
    other.add("extra", wheel("extra", "1.0", tag="cp312-none-any"))
    second = '[upstream.other]\nurl = "https://other.test/simple"\npackages = ["extra"]\n'
    second += 'owns = ["extra"]\n'
    both, newer = for_pythons("3.12", "3.13") + second, for_pythons("3.13") + second
    assert run("sync", toml=both, index=[by_python(), other]).exit_code == 0
    assert len(on_disk(run.mirror, "other")) == 2

    def fail(paths):
        raise OSError("the disk went away")

    with monkeypatch.context() as patch:
        patch.setattr(prune_module, "discard", fail)
        assert run("prune", "--delete", toml=newer).exception is not None
    root = json.loads((run.mirror / "current/other/simple/index.json").read_bytes())
    assert root["projects"] == [] and len(on_disk(run.mirror, "other")) == 2
    assert run("verify", toml=newer).exit_code == 0
    again = run("prune", "--delete", toml=newer)
    assert again.exit_code == 0 and on_disk(run.mirror, "other") == []


def test_a_sync_gives_an_index_from_before_its_list_of_projects(run):
    """Mirrors made before every index had a list have none for an index that serves
    nothing. The next sync writes it, so `prune` can tell that index from a damaged one."""
    empty = '[upstream.empty]\nurl = "https://other.test/simple"\nowns = ["extra"]\n'
    toml = TOML.format(packages='"app>=1"') + empty
    assert run("sync", toml=toml, index=[pypi(), Index("other.test")]).exit_code == 0
    shutil.rmtree(run.mirror / "current/empty/simple")  # as an earlier version left it
    assert run("sync", toml=toml).exit_code == 0
    root = json.loads((run.mirror / "current/empty/simple/index.json").read_bytes())
    assert root["projects"] == [] and (run.mirror / "current").resolve().name == "000002"


def test_prune_removes_nothing_where_it_cannot_keep_a_sync_out(run, monkeypatch):
    """Without `fcntl` there is no lock to take, and a sync's files are unlisted from when
    it places them until it switches. Listing what could go needs no lock and still works."""
    assert run("sync").exit_code == 0
    candidates = []
    monkeypatch.setattr(prune_module, "discard", candidates.extend)
    monkeypatch.setitem(sys.modules, "fcntl", None)  # as on a system that has no such module
    generation = (run.mirror / "current").resolve().name
    with writing(run.mirror) as alone:  # a sync, between placing a file and its switch
        assert alone is False
        pending = run.mirror / "pypi/files/ab/abcd/new-1.0-py3-none-any.whl"
        pending.parent.mkdir(parents=True, exist_ok=True)
        pending.write_bytes(b"staged by sync")
        removal = run("prune", "--delete")
        assert pending.is_file()
        assert (removal.exit_code, candidates) == (1, []), removal.stdout
        said = " ".join(removal.stderr.split())
        assert "no file lock that castorwheel can take" in said and "Nothing was changed" in said
        assert (run.mirror / "current").resolve().name == generation
        preview = run("prune")
        assert preview.exit_code == 0 and "pypi: 1 files that no page lists" in preview.stdout


def test_the_writer_lock_says_that_it_is_held_where_there_is_one(tmp_path):
    with writing(tmp_path) as alone:
        assert alone is True
