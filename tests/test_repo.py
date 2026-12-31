# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The repository's own automation: what CI runs must not change unless a commit changes it."""

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
from fake import wheel
from packaging.specifiers import SpecifierSet
from test_mirror import config, pypi, sync
from typer.testing import CliRunner

from castorwheel import cli
from castorwheel.config import load
from castorwheel.prune import remove
from castorwheel.store import Busy, generation
from castorwheel.targets import build

ROOT = Path(__file__).parent.parent
CI = (ROOT / ".github/workflows/ci.yml").read_text()
PARITY = (ROOT / ".github/workflows/parity.yml").read_text()


@pytest.mark.parametrize("workflow", [CI, PARITY], ids=["ci", "parity"])
def test_every_action_is_named_by_the_commit_of_a_release(workflow):
    uses = re.findall(r"^\s*-? *uses: *(.+)$", workflow, re.M)
    assert len(uses) >= 3
    for line in uses:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", line), line
    assert "github-actions" in (ROOT / ".github/dependabot.yml").read_text()


def test_every_job_installs_the_same_uv_and_says_which():
    jobs = re.split(r"^  (?=\w+:$)", CI.partition("\njobs:\n")[2], flags=re.M)[1:]
    assert len(jobs) == 2
    for job in jobs:
        assert "version: ${{ env.UV_VERSION }}" in job and "- run: uv --version" in job
    (version,) = re.findall(r'^  UV_VERSION: "(\d+\.\d+\.\d+)"$', CI, re.M)
    build = tomllib.loads((ROOT / "pyproject.toml").read_text())["build-system"]["requires"]
    assert all(version in SpecifierSet(r.partition("uv_build")[2]) for r in build)


def test_the_workflow_can_only_read_the_repository():
    assert re.findall(r"^permissions:\n((?:  .+\n)+)", CI, re.M) == ["  contents: read\n"]
    assert "persist-credentials: false" in CI and "pull_request_target" not in CI


def test_the_parity_run_uses_the_uv_of_ci_and_can_change_nothing():
    pin = r'^  UV_VERSION: "([\d.]+)"$'
    assert re.findall(pin, PARITY, re.M) == re.findall(pin, CI, re.M)
    (granted,) = re.findall(r"^permissions:\n((?:  .+\n)+)", PARITY, re.M)
    assert "write" not in granted and "permissions" not in PARITY.partition("\njobs:\n")[2]
    assert "persist-credentials: false" in PARITY and "pull_request" not in PARITY


GUIDE = (ROOT / "docs/air-gap-transfer.md").read_text()
TOOLS = ("bash", "rsync", "flock", "sha256sum", "cmp")
needs_tools = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in TOOLS), reason=f"needs {', '.join(TOOLS)}"
)


@pytest.fixture
def site(tmp_path):
    """Both sides of an air gap in one directory, with the guide's own `manifest` function."""
    function = re.search(r"```sh\n(manifest\(\) \{.*?\n\})\n```", GUIDE, re.S).group(1)

    def sh(script):
        done = subprocess.run(
            ["bash", "-c", f"{function}\n{script}"], cwd=tmp_path, capture_output=True, text=True
        )
        return done.returncode, done.stdout + done.stderr

    def verify(staged):
        """The guide's own command for the staged copy, with the configuration left alone."""
        written = re.search(r"^   castorwheel (--mirror /srv/mirrors/000042 .*)$", GUIDE, re.M)
        words = written.group(1).replace("/srv/mirrors/000042", str(staged)).split()
        return CliRunner().invoke(cli.app, ["-c", str(tmp_path / "castorwheel.toml"), *words])

    sh.verify = verify
    return sh


def export(cfg, index):
    for page in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(page, (0, 0))
    sync(cfg, index)
    return generation(cfg.mirror)


@needs_tools
def test_the_transfer_guide_works_as_written(tmp_path, site):
    for command in ("flock /srv/mirror/.lock rsync -a --delete", "cp -al ", "| cmp - mirror-"):
        assert command in GUIDE  # what is run below is what the guide tells an operator to run
    cfg, index = config(tmp_path), pypi()

    # a first import
    assert export(cfg, index) == "000001"
    carry = "flock mirror/.lock rsync -a --delete mirror/ transfer/"
    assert site(carry) == (0, "")
    # the copy is frozen first, and it is the copy that is checked and then signed
    assert GUIDE.index("**Freeze the copy") < GUIDE.index("**Check the frozen copy**")
    assert GUIDE.index("**Check the frozen copy**") < GUIDE.index("**Write the manifest")
    assert site.verify(tmp_path / "transfer").exit_code == 0
    assert site("manifest transfer none > first.manifest") == (0, "")
    assert site("head -n 3 first.manifest")[1].splitlines() == [
        "generation 000001",
        "base none",
        "link ./current -> generations/000001",
    ]
    assert ".lock" not in (tmp_path / "first.manifest").read_text()
    assert site("mkdir imports && rsync -a transfer/ imports/000001/")[0] == 0
    assert site("manifest imports/000001 none | cmp - first.manifest") == (0, "")
    assert site.verify(tmp_path / "imports/000001").exit_code == 0

    # an update, staged from hard links to the import in use, which must not change
    index.add("lib", wheel("lib", "4.0"))
    assert export(cfg, index) == "000002"
    assert site(f"{carry} && manifest transfer 000001 > second.manifest") == (0, "")
    assert site("head -n 2 second.manifest")[1] == "generation 000002\nbase 000001\n"
    stage = "cp -al imports/000001 imports/000002 && rsync -a --delete transfer/ imports/000002/"
    assert site(stage)[0] == 0
    assert site("manifest imports/000002 000001 | cmp - second.manifest") == (0, "")
    assert site.verify(tmp_path / "imports/000002").exit_code == 0
    assert site("manifest imports/000001 none | cmp - first.manifest") == (0, "")


@needs_tools
@pytest.mark.parametrize("damage", ["pages lost", "file changed", "file added"])
def test_the_checks_in_the_transfer_guide_catch_a_copy_that_is_not_what_was_signed(
    tmp_path, site, damage
):
    cfg = config(tmp_path)
    export(cfg, pypi())
    site("rsync -a mirror/ transfer/ && manifest transfer none > signed.manifest")
    staged = tmp_path / "staged"
    assert site("rsync -a transfer/ staged/")[0] == 0
    if damage == "pages lost":
        shutil.rmtree(staged / "generations/000001/pypi/simple/lib")
    elif damage == "file changed":
        wheel_file = next((staged / "pypi/files").rglob("lib-3.0-*.whl"))
        wheel_file.write_bytes(wheel_file.read_bytes()[:-1] + b"?")
    else:
        (staged / "pypi/files/extra.whl").write_bytes(b"not part of what was approved")
    status, said = site("manifest staged none | cmp - signed.manifest")
    assert status == 1 and "signed.manifest" in said
    result = site.verify(staged)
    if damage == "pages lost":
        assert result.exit_code == 1 and "the index lists lib" in result.stdout
    elif damage == "file changed":
        assert result.exit_code == 1 and "has the wrong hash" in result.stdout
    else:  # a file no page names is no fault of the index: only the manifest can know
        assert result.exit_code == 0


@needs_tools
def test_a_prune_is_carried_across_by_the_steps_of_the_transfer_guide(tmp_path, site):
    assert "## After a prune" in GUIDE
    cfg, index = config(tmp_path), pypi()
    index.add("lib", wheel("lib", "5.0", tag="cp312-none-any"))
    assert export(cfg, index) == "000001"
    carry = "flock mirror/.lock rsync -a --delete mirror/ transfer/"
    assert site(f"{carry} && manifest transfer none > first.manifest") == (0, "")
    assert site("mkdir imports && rsync -a transfer/ imports/000001/")[0] == 0
    old = "lib-5.0-cp312-none-any.whl"
    assert list((tmp_path / "imports/000001").rglob(old))

    # Python 3.12 leaves the targets on the export side, and what only it could use goes
    newer = build(["3.13"], sorted({t.platform.name for t in cfg.targets}))
    count, _ = remove(cfg.mirror, newer)
    assert count == 2 and generation(cfg.mirror) == "000002"
    assert site(f"{carry} && manifest transfer 000001 > second.manifest") == (0, "")
    assert old not in (tmp_path / "second.manifest").read_text()
    stage = "cp -al imports/000001 imports/000002 && rsync -a --delete transfer/ imports/000002/"
    assert site(stage)[0] == 0
    assert site("manifest imports/000002 000001 | cmp - second.manifest") == (0, "")
    assert site.verify(tmp_path / "imports/000002").exit_code == 0
    assert not list((tmp_path / "imports/000002").rglob(old))
    # the import in use is as it was, down to the file that was removed from the next
    assert list((tmp_path / "imports/000001").rglob(old))
    assert site("manifest imports/000001 none | cmp - first.manifest") == (0, "")
    # and a staged copy that kept the removed file is caught
    kept = next((tmp_path / "imports/000001").rglob(old))
    there = tmp_path / "imports/000002" / kept.relative_to(tmp_path / "imports/000001")
    there.parent.mkdir(parents=True)
    shutil.copy(kept, there)
    assert site("manifest imports/000002 000001 | cmp - second.manifest")[0] == 1


def test_every_check_in_the_transfer_guide_names_its_directory():
    # Rewriting the configuration file by pattern leaves it as it was when the setting is
    # spelt another way or left out, and the check then passes on the wrong directory.
    assert "sed " not in GUIDE
    commands = re.findall(r"^\s*\$? ?(castorwheel .*verify.*)$", GUIDE, re.M)
    assert len(commands) == 7
    assert all(c.startswith("castorwheel --mirror ") for c in commands)


SETTINGS = ['mirror="{}"\n', 'mirror = "{}"\n', " mirror  =  '{}'\n", ""]


@needs_tools
@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("sound", ["the copy", "the mirror"])
def test_the_guide_checks_the_copy_however_the_configuration_names_the_mirror(
    tmp_path, site, setting, sound
):
    cfg = config(tmp_path)
    export(cfg, pypi())
    toml = tmp_path / "castorwheel.toml"
    toml.write_text(setting.format(tmp_path / "mirror") + toml.read_text())
    assert load(toml).mirror == tmp_path / "mirror"  # with the setting, or by default
    staged = tmp_path / "staged"
    assert site("rsync -a mirror/ staged/")[0] == 0
    damaged = staged if sound == "the mirror" else tmp_path / "mirror"
    shutil.rmtree(damaged / "generations/000001/pypi/simple/lib")
    result = site.verify(staged)
    assert result.stdout.startswith(f"Checking {staged}\n")
    assert result.exit_code == (1 if sound == "the mirror" else 0)
    assert ("the index lists lib" in result.stdout) == (sound == "the mirror")


@needs_tools
def test_a_copy_made_under_the_lock_keeps_a_sync_out(tmp_path):
    cfg = config(tmp_path)
    sync(cfg, pypi())
    lock = str(cfg.mirror / ".lock")
    held = subprocess.Popen(
        ["flock", lock, "sh", "-c", "echo held; read wait"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert held.stdout.readline() == "held\n"
        with pytest.raises(Busy, match="another sync is writing"):
            sync(cfg, pypi())
    finally:
        held.communicate("\n", timeout=20)
    assert subprocess.run(["flock", "-n", lock, "true"]).returncode == 0
    sync(cfg, pypi())
