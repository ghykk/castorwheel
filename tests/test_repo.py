# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The repository's own automation: what CI runs must not change unless a commit changes it."""

import re
import tomllib
from pathlib import Path

from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).parent.parent
CI = (ROOT / ".github/workflows/ci.yml").read_text()


def test_every_action_is_named_by_the_commit_of_a_release():
    uses = re.findall(r"^\s*-? *uses: *(.+)$", CI, re.M)
    assert len(uses) >= 4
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
