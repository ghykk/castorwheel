# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""What uv locks from the mirror, beside what it locks from everything upstream has.

To change only the index is to get the same lock."""

import json
import os
import subprocess
import sys
import tomllib
from hashlib import sha256

import pytest
from fake import Index, sdist, wheel
from test_cli import run as run
from test_verify import needs_uv

from castorwheel.config import load
from castorwheel.store import Store

LINUX = "sys_platform == 'linux' and platform_machine == 'x86_64'"
WINDOWS = "sys_platform == 'win32' and platform_machine == 'AMD64'"


def full_index(root, index):
    """Expose every file in this fixture through the Simple API."""
    for name, files in index.projects.items():
        directory = root / name
        directory.mkdir(parents=True)
        links = []
        for filename, data in files.items():
            (directory / filename).write_bytes(data)
            digest = sha256(data).hexdigest()
            links.append(f'<a href="{filename}#sha256={digest}">{filename}</a>')
        (directory / "index.html").write_text("\n".join(links))
    return root.resolve().as_uri()


def lock(directory, url, deps, target):
    directory.mkdir()
    environment = f"{target} and implementation_name == 'cpython'"
    (directory / "pyproject.toml").write_text(f"""
[project]
name = "client-demo"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = {json.dumps(deps)}

[tool.uv]
environments = {json.dumps([environment])}
""")
    result = subprocess.run(
        [
            "uv",
            "lock",
            "--offline",
            "--no-python-downloads",
            "--python",
            sys.executable,
            "--default-index",
            url,
        ],
        cwd=directory,
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "UV_CACHE_DIR": str(directory / "cache")},
    )
    assert result.returncode == 0, result.stderr
    data = tomllib.loads((directory / "uv.lock").read_text())
    # Compare the resolution, including dependency edges and markers. The two
    # registries necessarily have different URLs and different artifact paths.
    for pkg in data["package"]:
        for key in ("source", "sdist", "wheels"):
            pkg.pop(key, None)
    return data


def versions(graph):
    return {p["name"]: p["version"] for p in graph["package"] if p["name"] != "client-demo"}


def compare(run, tmp_path, index, roots, deps, expected, target=LINUX):
    platform = "windows-amd64" if target == WINDOWS else "manylinux_2_40_x86_64"
    toml = f"""
[targets]
python = ["3.12"]
platforms = ["{platform}"]
[upstream.pypi]
url = "https://pypi.test/simple"
packages = {json.dumps(roots)}
"""
    upstream = full_index(tmp_path / "upstream", index)
    synced = run("sync", toml=toml, index=index)
    assert synced.exit_code == 0, synced.stderr
    cfg = load(tmp_path / "castorwheel.toml")
    mirror = (Store(cfg.mirror, "pypi").live / "simple").resolve().as_uri()
    checked = run("verify", "--resolve", "--every-version", toml=toml)
    assert checked.exit_code == 0, checked.stdout
    full = lock(tmp_path / "full", upstream, deps, target)
    copy = lock(tmp_path / "copy", mirror, deps, target)
    assert versions(full) == expected
    assert versions(copy) == expected
    assert full == copy


@needs_uv
@pytest.mark.parametrize(
    "target, marker",
    [
        (WINDOWS, "platform_release == '10'"),
        (WINDOWS, "platform_release != '10'"),
        (WINDOWS, "platform_version == '10.0.19045'"),
        (WINDOWS, "platform_system == 'Windows'"),
        (LINUX, "platform_release >= '5.10'"),
        (LINUX, "'microsoft' in platform_release"),
        (LINUX, "'Ubuntu' in platform_version"),
    ],
)
def test_a_dependency_for_some_releases_of_the_system_is_locked_as_upstream(
    run, tmp_path, target, marker
):
    """Issue 39. A target does not say which release of its system a client runs."""
    index = Index("pypi.test")
    index.add("pkg", wheel("pkg", "1"), wheel("pkg", "2", ["helper; " + marker]))
    index.add("helper", wheel("helper", "1"))
    compare(run, tmp_path, index, ["pkg"], ["pkg"], {"pkg": "2", "helper": "1"}, target)


OLD = "Metadata-Version: 2.1\nName: core\nVersion: 1\n"


@needs_uv
@pytest.mark.parametrize(
    "asked, info, project",
    [
        ("core", OLD, 'version = "1"\ndependencies = ["leaf>=1"]'),
        ("core", OLD, 'dynamic = ["version"]\ndependencies = ["leaf>=1"]'),
        ("core[x]", OLD, 'version = "1"\n[project.optional-dependencies]\nx = ["leaf>=1"]'),
        (
            "core",
            "Metadata-Version: 2.2\nName: core\nVersion: 1\nDynamic: Requires-Dist\n",
            'version = "1"\ndependencies = ["leaf>=1"]',
        ),
        (
            "core",
            "Metadata-Version: 2.3\nName: core\nVersion: 1\nRequires-Dist: leaf>=1\n",
            'version = "1"\ndependencies = ["leaf>=1"]',
        ),
    ],
    ids=["static", "dynamic-version", "extra", "dynamic-metadata", "in-metadata"],
)
def test_what_only_pyproject_toml_says_of_a_source_archive_is_locked_as_upstream(
    run, tmp_path, asked, info, project
):
    """Issue 38. uv reads the [project] table where the archive's PKG-INFO says nothing."""
    index = Index("pypi.test")
    index.add("pkg", wheel("pkg", "1"), wheel("pkg", "2", [f"{asked}>=1"]))
    pyproject = (
        '[build-system]\nrequires = ["setuptools>=61"]\n'
        f'build-backend = "setuptools.build_meta"\n[project]\nname = "core"\n{project}\n'
    )
    archive = {"PKG-INFO": info, "pyproject.toml": pyproject, "core.py": ""}
    index.add("core", sdist("core", "1", archive))
    index.add("setuptools", wheel("setuptools", "70"))
    index.add("leaf", wheel("leaf", "1"))
    expected = {"pkg": "2", "core": "1", "leaf": "1"}
    compare(run, tmp_path, index, ["pkg"], ["pkg"], expected)
