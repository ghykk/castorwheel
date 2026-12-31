# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""What uv locks from the mirror, beside what it locks from everything upstream has.

To change only the index is to get the same lock."""

import json
import os
import subprocess
import sys
import threading
import tomllib
from contextlib import contextmanager
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fake import Index, sdist, wheel
from test_cli import run as run
from test_verify import needs_uv

from castorwheel.config import load
from castorwheel.store import Store

# The Python the tests run on, as uv locks for a project with the one it is given.
PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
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


def lock(directory, url, deps, target, options=("--offline",)):
    directory.mkdir()
    environment = f"{target} and implementation_name == 'cpython'"
    (directory / "pyproject.toml").write_text(f"""
[project]
name = "client-demo"
version = "0.1.0"
requires-python = "=={PYTHON}.*"
dependencies = {json.dumps(deps)}

[tool.uv]
environments = {json.dumps([environment])}
""")
    result = subprocess.run(
        [
            "uv",
            "lock",
            *options,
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


def settings(roots, target=LINUX, skip=()):
    platform = "windows-amd64" if target.startswith(WINDOWS) else "manylinux_2_40_x86_64"
    return f"""
skip-extras = {json.dumps(skip)}
[targets]
python = ["{PYTHON}"]
platforms = ["{platform}"]
[upstream.pypi]
url = "https://pypi.test/simple"
packages = {json.dumps(roots)}
"""


def compare(run, tmp_path, index, roots, deps, expected, target=LINUX, skip=(), check=True):
    toml = settings(roots, target, skip)
    upstream = full_index(tmp_path / "upstream", index)
    synced = run("sync", toml=toml, index=index)
    assert synced.exit_code == 0, synced.stderr
    cfg = load(tmp_path / "castorwheel.toml")
    mirror = (Store(cfg.mirror, "pypi").live / "simple").resolve().as_uri()
    if check:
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


# Published packages that main left without a dependency, with their metadata as it is on PyPI.
# What they need is stood in for by empty wheels, so that nothing here changes with the index.

GRUNNUR = {
    "PKG-INFO": """\
Metadata-Version: 2.1
Name: pytest_grunnur
Version: 0.1.0
Summary: Uniform API for PyOpenCL and PyCUDA.
License: MIT
Author-email: Bogdan Opanchuk <bogdan@opanchuk.net>
Requires-Python: >=3.8
Provides-Extra: docs
Provides-Extra: lint
Provides-Extra: tests
Project-URL: homepage, https://github.com/fjarri/pytest-grunnur
Description-Content-Type: text/markdown
""",
    "pyproject.toml": """\
[project]
name = "pytest_grunnur"
version = "0.1.0"
dependencies = [
    "pytest>=6",
    "grunnur>=0.3",
]
requires-python = ">=3.8"

[project.optional-dependencies]
tests = [
    "pytest-cov",
]
docs = [
    "sphinx>=4",
    "furo",
    "setuptools-scm",
]
lint = [
    "mypy>=0.941",
    "black",
]

[build-system]
requires = [
    "pdm-pep517",
]
build-backend = "pdm.pep517.api"
""",
}
PONS = {
    "PKG-INFO": """\
Metadata-Version: 2.1
Name: pons
Version: 0.1.0
Summary: Async RPC client for Ethereum
License: MIT
Author-email: Bogdan Opanchuk <bogdan@opanchuk.net>
Requires-Python: >=3.8
Provides-Extra: dev
Project-URL: homepage, https://github.com/fjarri/pons
""",
    "pyproject.toml": """\
[project]
name = "pons"
version = "0.1.0"
dependencies = [
    "trio>=0.19.0",
    "httpx>=0.22",
    "eth-account>=0.5",
    "eth-utils>=1.10",
    "eth-abi>=2",
    "py-solc-x>=1",
    "pysha3>=1",
    "eth-tester[pyevm]",
]
requires-python = ">=3.8"

[project.optional-dependencies]
dev = [
    "pytest>=6",
    "pytest-trio",
]

[build-system]
requires = [
    "pdm-pep517",
]
build-backend = "pdm.pep517.api"
""",
}


@needs_uv
@pytest.mark.parametrize(
    "name, files, needs, others",
    [
        (
            "pytest-grunnur",
            GRUNNUR,
            ["pytest", "grunnur"],
            ["pytest-cov", "sphinx", "furo", "setuptools-scm", "mypy", "black"],
        ),
        (
            "pons",
            PONS,
            ["trio", "httpx", "eth-account", "eth-utils", "eth-abi", "py-solc-x", "pysha3"],
            ["pytest", "pytest-trio"],
        ),
    ],
    ids=["pytest-grunnur-0.1.0", "pons-0.1.0"],
)
def test_a_published_source_archive_is_locked_as_upstream(
    run, tmp_path, name, files, needs, others
):
    """Issue 38. Both were built by pdm-pep517, which left the dependencies out of PKG-INFO,
    and neither has a wheel. The client pins the release, so there is no older one to take."""
    index = Index("pypi.test")
    index.add(name, sdist(name, "0.1.0", files))
    expected = {name: "0.1.0"} | dict.fromkeys(needs, "50")
    for needed in [*needs, *others, "pdm-pep517"]:
        index.add(needed, wheel(needed, "50"))
    if name == "pons":
        index.add("eth-tester", wheel("eth-tester", "50", ['py-evm; extra == "pyevm"'], ["pyevm"]))
        index.add("py-evm", wheel("py-evm", "50"))
        expected |= {"eth-tester": "50", "py-evm": "50"}
    pin = [f"{name}==0.1.0"]
    compare(run, tmp_path, index, pin, pin, expected)


@needs_uv
def test_a_published_wheel_for_old_builds_of_windows_is_locked_as_upstream(run, tmp_path):
    """Issue 39, with out 0.80."""
    requires = [
        "console>0.9902",
        'colorama; os_name == "nt" and platform_version < "10.0.10586"',
        'pygments>=2.4.0; extra == "highlight"',
    ]
    index = Index("pypi.test")
    index.add("out", wheel("out", "0.80", requires, ["highlight"]))
    for needed in ("console", "colorama", "pygments"):
        index.add(needed, wheel(needed, "50"))
    expected = {"out": "0.80", "console": "50", "colorama": "50"}
    compare(run, tmp_path, index, ["out==0.80"], ["out==0.80"], expected, WINDOWS)


@needs_uv
def test_a_published_extra_for_newer_releases_of_windows_is_locked_as_upstream(run, tmp_path):
    """Issue 39, with the Qt 6 extras of Photini 2026.11.1.

    An empty release is in every text, so the mirror held what Photini asks for on Windows
    7, which no index has, and not PyQt6. `verify --resolve` is left out: uv puts an empty
    release into the marker as well when it is asked about another platform.
    """
    requires = [
        'photini[PyQt6-linux]; platform_system == "Linux" and extra == "pyqt6"',
        'photini[PyQt6-windows]; platform_system == "Windows" and extra == "pyqt6"',
        'PyQt6>=6.2; python_version != "3.6.*" and extra == "pyqt6-linux"',
        'PyQt6-WebEngine>=6.2; python_version != "3.6.*" and extra == "pyqt6-linux"',
        'PyQt6>=6.2; platform_release not in "7" and extra == "pyqt6-windows"',
        'PyQt6-WebEngine>=6.2; platform_release not in "7" and extra == "pyqt6-windows"',
        'Qt6-unavailable; platform_release in "7" and extra == "pyqt6-windows"',
    ]
    index = Index("pypi.test")
    extras = ["pyqt6", "pyqt6-linux", "pyqt6-windows"]
    index.add("photini", wheel("photini", "2026.11.1", requires, extras))
    for needed in ("pyqt6", "pyqt6-webengine"):
        index.add(needed, wheel(needed, "50"))
    expected = {"photini": "2026.11.1", "pyqt6": "50", "pyqt6-webengine": "50"}
    system = f"{WINDOWS} and platform_release not in '7'"
    asked = ["photini[pyqt6]==2026.11.1"]
    skip = ["pyqt6-linux"]  # it asks for PyQt6 too, and would hide what is missing
    compare(run, tmp_path, index, asked, asked, expected, system, skip, check=False)


class Pages(SimpleHTTPRequestHandler):
    """Serves the JSON pages, as uv reads upload times from no other kind."""

    def translate_path(self, path):
        return super().translate_path(path + "index.json" if path.endswith("/") else path)

    def guess_type(self, path):
        page = str(path).endswith("index.json")
        return "application/vnd.pypi.simple.v1+json" if page else "application/octet-stream"

    def log_message(self, *args):
        pass


@contextmanager
def serving(root):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), lambda *args: Pages(*args, directory=os.fspath(root))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


# When the wheels of each release of pnu-libpnu were uploaded to PyPI.
LIBPNU = {
    "1.0.0": "2022-02-28T10:06:34.886173Z",
    "1.1.0": "2022-03-27T08:51:29.968776Z",
    "1.1.1": "2022-12-17T15:06:25.370442Z",
    "1.1.2": "2022-12-17T15:21:53.439014Z",
    "1.2.0": "2023-05-08T11:45:14.486249Z",
    "1.2.1": "2024-03-10T11:32:26.563147Z",
    "1.3.0": "2024-03-14T00:40:24.128720Z",
}


@needs_uv
def test_every_release_of_a_dependency_without_a_version_is_there_for_a_lock_with_a_date(
    run, tmp_path
):
    """pnu-libmanconf 1.1.2 asks for `pnu-libpnu` and no more, so the date a client locks by
    decides which release it gets. Without that one the lock still succeeds, with the release
    before it, and only the comparison with upstream shows it."""
    index = Index("pypi.test")
    parent = wheel("pnu-libmanconf", "1.1.2", ["pnu-libpnu"])
    index.add("pnu-libmanconf", parent)
    index.uploaded[parent[0]] = "2022-03-06T21:52:55.301520Z"
    for version, when in LIBPNU.items():
        release = wheel("pnu-libpnu", version)
        index.add("pnu-libpnu", release)
        index.uploaded[release[0]] = when
    for name, files in index.projects.items():
        directory = tmp_path / "upstream" / name
        directory.mkdir(parents=True)
        page = json.loads(index.page(name)[1])
        for entry in page["files"]:
            entry |= {"url": entry["filename"], "core-metadata": False}
            (directory / entry["filename"]).write_bytes(files[entry["filename"]])
        (directory / "index.json").write_text(json.dumps(page))

    toml = settings(["pnu-libmanconf>=1.1.2"])  # and no `[minimums]` for pnu-libpnu
    synced = run("sync", toml=toml, index=index)
    assert synced.exit_code == 0, synced.stderr
    live = Store(load(tmp_path / "castorwheel.toml").mirror, "pypi").live

    with serving(tmp_path / "upstream") as upstream, serving(live) as mirror:

        def locked(name, url, cutoff):
            options = ("--exclude-newer", cutoff)
            return lock(tmp_path / name, url, ["pnu-libmanconf==1.1.2"], LINUX, options)

        # The two are 15 minutes apart.
        first, second = "2022-12-17T15:16:25Z", "2022-12-17T15:31:53Z"
        for cutoff, expected in ((first, "1.1.1"), (second, "1.1.2")):
            full = locked(f"full-{expected}", upstream, cutoff)
            assert versions(full) == {"pnu-libmanconf": "1.1.2", "pnu-libpnu": expected}
            assert locked(f"copy-{expected}", f"{mirror}/simple", cutoff) == full

        page = live / "simple/pnu-libpnu/index.json"
        data = json.loads(page.read_bytes())
        data["files"] = [f for f in data["files"] if "-1.1.1-" not in f["filename"]]
        assert len(data["files"]) == len(LIBPNU) - 1
        page.unlink()
        page.write_text(json.dumps(data))
        without = locked("without", f"{mirror}/simple", first)
        assert versions(without) == {"pnu-libmanconf": "1.1.2", "pnu-libpnu": "1.1.0"}
