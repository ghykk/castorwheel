# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Whole syncs against an in-memory index."""

import asyncio
import contextlib
import itertools
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote

import httpx
import pytest
from fake import Index, sdist, transport, wheel
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from castorwheel import store as store_module
from castorwheel import sync as sync_module
from castorwheel.cli import only_run
from castorwheel.config import ConfigError, load
from castorwheel.dists import read_sdist
from castorwheel.net import Net, retry_after
from castorwheel.pages import File
from castorwheel.store import Busy, Store, digest, generation, writing
from castorwheel.sync import Mirror
from castorwheel.verify import NOTHING
from castorwheel.verify import cases as verify_cases
from castorwheel.walk import Key, file_version

TOML = """
[targets]
python = ["3.12", "3.13"]
platforms = ["windows-amd64", "ubuntu-24.04-x86_64"]
[upstream.pypi]
url = "https://pypi.test/simple"
packages = [{packages}]
"""
PYTORCH = """
[upstream.pt]
url = "https://pt.test/whl/cu1/"
packages = ["torch>=2"]
owns = ["torch"]
"""


def config(tmp_path, packages='"app"', more=""):
    (tmp_path / "castorwheel.toml").write_text(TOML.format(packages=packages) + more)
    return load(tmp_path / "castorwheel.toml")


def sync(cfg, *indexes, partial=False):
    async def go():
        async with Net(
            cfg.state / "cache", rate=1e6, transport=transport(*indexes), backoff=0
        ) as net:
            m = Mirror(cfg, net)
            await m.explore()
            return m, await m.publish(partial=partial)

    return asyncio.run(go())


def pypi():
    index = Index("pypi.test")
    index.add("app", wheel("app", "1.0", ["lib>=2"]), wheel("app", "2.0", ["lib>=2"]))
    index.add(
        "lib",
        *(wheel("lib", v) for v in ("1.0", "2.0", "3.0")),
        sdist("lib", "3.0", {"PKG-INFO": "Metadata-Version: 2.2\n"}),
    )
    return index


def nothing_listed(cfg, upstream):
    """The index serves no project, and says so with a list of projects that is empty."""
    simple = cfg.mirror / "current" / upstream / "simple"
    root = json.loads((simple / "index.json").read_bytes())
    return root["projects"] == [] and sorted(p.name for p in simple.iterdir()) == [
        "index.html",
        "index.json",
    ]


def listed(cfg, project, upstream="pypi"):
    return {e["filename"]: e for e in Store(cfg.mirror, upstream).entries(project)}


def test_sync_publishes_only_what_it_holds(tmp_path):
    cfg = config(tmp_path)
    _, report = sync(cfg, pypi())
    assert set(listed(cfg, "lib")) == {"lib-2.0-py3-none-any.whl", "lib-3.0-py3-none-any.whl"}
    assert report.downloaded == 4 and not report.failed
    assert Store(cfg.mirror, "pypi").check(hashes=True) == (4, [])


def test_repeating_a_sync_writes_nothing_and_downloads_nothing(tmp_path):
    cfg, index = config(tmp_path), pypi()
    sync(cfg, index)
    before = {p: p.stat().st_mtime_ns for p in cfg.mirror.rglob("*")}
    index.log.clear()
    _, report = sync(cfg, index)
    assert (report.written, report.downloaded) == (0, 0) and index.log == []
    assert before == {p: p.stat().st_mtime_ns for p in cfg.mirror.rglob("*")}


def test_upstream_changes_arrive_and_withdrawn_files_stay(tmp_path):
    cfg, index = config(tmp_path), pypi()
    sync(cfg, index)
    index.add("lib", wheel("lib", "4.0"))
    index.yanked.add("lib-3.0-py3-none-any.whl")
    del index.projects["lib"]["lib-2.0-py3-none-any.whl"]
    for p in (cfg.state / "cache" / "pages").rglob("*"):  # let the ten-minute freshness window pass
        os.utime(p, (0, 0))
    _, report = sync(cfg, index)
    files = listed(cfg, "lib")
    # With its wheel withdrawn, 3.0 is left to its source archive, which now comes too.
    assert set(files) == {
        *(f"lib-{v}-py3-none-any.whl" for v in ("2.0", "3.0", "4.0")),
        "lib-3.0.tar.gz",
    }
    assert files["lib-3.0-py3-none-any.whl"]["yanked"] is True
    assert report.downloaded == 2 and report.withdrawn == ["pypi/lib: lib-2.0-py3-none-any.whl"]


def test_the_mirror_grows_when_packages_are_added_and_keeps_what_it_had(tmp_path):
    index = pypi()
    index.add("other", wheel("other", "1", ["lib==1.0"]))
    sync(config(tmp_path), index)
    cfg = config(tmp_path, '"other"')
    sync(cfg, index)
    assert set(Store(cfg.mirror, "pypi").projects()) == {"app", "lib", "other"}
    assert len(listed(cfg, "lib")) == 3


def test_pytorch_style_index_is_completed(tmp_path):
    """HTML only, no sizes, hashes, metadata or Python bounds, a repeated link, a + in a name."""
    pt = Index("pt.test", "html", metadata=False, hashes=False)
    pt.add(
        "torch",
        wheel(
            "torch", "2.0+cu1", ["lib"], python=">=3.12", tag="cp313-cp313-win_amd64", pad=200_000
        ),
        wheel("torch", "1.0+cu1"),
    )
    cfg, index = config(tmp_path, '"app"', PYTORCH), pypi()
    index.add("torch", wheel("torch", "9.0"))
    _, report = sync(cfg, index, pt)
    (entry,) = listed(cfg, "torch", "pt").values()
    assert (
        entry["requires-python"] == ">=3.12"
        and entry["size"] > 200_000
        and entry["core-metadata"]["sha256"]
    )
    assert unquote(entry["url"]).endswith("/torch-2.0+cu1-cp313-cp313-win_amd64.whl")
    assert "torch" not in Store(cfg.mirror, "pypi").projects()
    assert (
        sum("torch" in line and line.startswith("GET /torch") for line in pt.log) <= 6
    )  # ranges, then one download
    assert Store(cfg.mirror, "pt").check(hashes=True) == (1, []) and not report.failed
    assert sync(cfg, index, pt)[1].written == 0


def test_one_switch_covers_every_index(tmp_path):
    """A release on one index and what it needs from another appear together, or not at all."""
    pt = Index("pt.test", "html", metadata=False, hashes=False)
    pt.add("torch", wheel("torch", "1.0+cu1", ["lib"]))
    cfg, index = config(tmp_path, '"app"', PYTORCH), pypi()
    assert sync(cfg, index, pt)[1].generation == "000001"
    before = served(cfg)
    pt.add("torch", wheel("torch", "2.0+cu1", ["lib", "extra-part"]))
    index.add("extra-part", wheel("extra-part", "1"))
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))
    _, report = sync(cfg, index, pt)
    assert report.generation == "000002" and report.switched
    now = served(cfg)
    changed = {k for k in now if now[k] != before.get(k)}
    assert {"pt/simple/torch/index.json", "pypi/simple/extra-part/index.json"} <= changed
    one = cfg.mirror / "generations" / "000001"
    assert before == {k: (one / k).read_bytes() for k in before}  # the old one is untouched
    assert os.readlink(cfg.mirror / "current") == "generations/000002"
    assert [p.name for p in cfg.mirror.iterdir() if p.name.startswith(".")] == [".lock"]


def test_two_indexes_that_name_the_same_address_each_get_the_file(tmp_path):
    """Two CUDA builds can link to one file. Its download is shared, and is not fought over."""
    a, b = Index("a.test"), Index("b.test", files="a.test")
    for index in (a, b):
        index.add("torch", wheel("torch", "1.0"), sdist("torch", "2.0", {"PKG-INFO": "x\n"}))
    both = "".join(
        f'[upstream.{n}]\nurl = "https://{n}.test/whl/"\npackages = ["torch"]\nowns = ["torch"]\n'
        for n in "ab"
    )
    cfg = config(tmp_path, "", both)
    for _ in range(2):  # the second time, with the source archive already downloaded
        _, report = sync(cfg, Index("pypi.test"), a, b)
        assert not report.failed
    assert Store(cfg.mirror, "a").check(hashes=True) == (2, [])
    assert Store(cfg.mirror, "b").check(hashes=True) == (2, [])


def test_a_configured_limit_that_shuts_out_what_upstream_has_is_not_blamed_on_upstream(tmp_path):
    cfg = config(tmp_path, '"app<2"', '[minimums]\napp = "2"\n')
    mirror, _ = sync(cfg, pypi())
    assert mirror.walk.unavailable() == {"pypi": {}}
    assert {c.problem for c in verify_cases(cfg)} == {NOTHING}


def owned_torch(*names):
    """Indexes that each own torch and serve their own build of it, with their configuration."""
    indexes, more = [], ""
    for name in names:
        more += f'[upstream.{name}]\nurl = "https://{name}.test/simple/"\n'
        more += 'packages = ["torch>=2"]\nowns = ["torch"]\n'
        indexes.append(Index(f"{name}.test"))
        indexes[-1].add("torch", wheel("torch", f"2.0+{name}"))
    return indexes, more


def test_a_package_given_to_another_index_is_withdrawn_from_the_one_that_had_it(tmp_path):
    main = pypi()
    main.add("torch", wheel("torch", "3.0"))
    main.add("six", wheel("six", "1.0"))
    cfg = config(tmp_path, '"torch", "six", "app"')
    assert sync(cfg, main)[1].moved == []
    old = listed(cfg, "torch")["torch-3.0-py3-none-any.whl"]
    address = (cfg.mirror / "current/pypi/simple/torch" / old["url"]).resolve()

    builds, more = owned_torch("cu1", "cu2")
    cfg = config(tmp_path, '"six"', more)
    mirror, report = sync(cfg, main, *builds)
    assert report.switched and report.moved == [
        "torch: leaves pypi, which no longer owns it, for cu1, cu2"
    ]
    # torch is offered by the indexes that own it, each with its own build, and by no other
    assert not (cfg.mirror / "current/pypi/simple/torch").exists()
    assert set(listed(cfg, "torch", "cu1")) == {"torch-2.0+cu1-py3-none-any.whl"}
    assert set(listed(cfg, "torch", "cu2")) == {"torch-2.0+cu2-py3-none-any.whl"}
    # what else the mirror had stays, named in the configuration or not
    assert Store(cfg.mirror, "pypi").catalog() == (["app", "lib", "six"], [])
    # and a lock file that holds the old file's address still finds it there
    assert address.is_file() and digest(address) == old["hashes"]["sha256"]
    assert address == (cfg.mirror / "current/pypi/files").resolve() / address.relative_to(
        cfg.mirror / "pypi/files"
    )
    for name in ("pypi", "cu1", "cu2"):
        assert Store(cfg.mirror, name).check(hashes=True)[1] == []
    assert mirror.moved() == []
    _, again = sync(cfg, main, *builds)
    assert not again.switched and again.moved == []


def test_a_package_stays_where_it_was_until_an_index_that_owns_it_serves_it(tmp_path):
    # `trainer` was mirrored with the torch it needs. It is then dropped from the
    # configuration, where it stays served, and torch is given to an index nobody asks
    # anything of. Taking torch off PyPI now would leave trainer with no torch anywhere.
    main = Index("pypi.test")
    main.add("trainer", wheel("trainer", "1.0", ["torch>=2"]))
    main.add("torch", wheel("torch", "2.0"))
    main.add("six", wheel("six", "1.0"))
    sync(config(tmp_path, '"trainer"'), main)
    build = Index("pt.test")
    build.add("torch", wheel("torch", "2.0+cu1"))
    owner = '[upstream.pt]\nurl = "https://pt.test/simple/"\nowns = ["torch"]\n'
    cfg = config(tmp_path, '"six"', owner)
    waits = "torch: stays on pypi until an index that owns it now serves it (pt)"

    async def forecast():
        async with Net(cfg.state / "cache", rate=1e6, transport=transport(main, build)) as net:
            mirror = Mirror(cfg, net)
            await mirror.explore()
            return mirror.moved()

    assert asyncio.run(forecast()) == [waits]
    _, report = sync(cfg, main, build)
    assert report.switched and report.moved == [waits]
    assert set(listed(cfg, "torch")) == {"torch-2.0-py3-none-any.whl"} and unmet(cfg) == []
    assert nothing_listed(cfg, "pt")
    _, again = sync(cfg, main, build)
    assert not again.switched and again.moved == [waits]  # said each time, until it is so

    cfg = config(tmp_path, '"six"', owner + 'packages = ["torch>=2"]\n')
    _, report = sync(cfg, main, build)
    assert report.moved == ["torch: leaves pypi, which no longer owns it, for pt"]
    assert not (cfg.mirror / "current/pypi/simple/torch").exists()
    assert set(listed(cfg, "torch", "pt")) == {"torch-2.0+cu1-py3-none-any.whl"}
    assert sync(cfg, main, build)[1].moved == []


def test_a_package_handed_back_to_the_default_index_leaves_the_index_that_owned_it(tmp_path):
    main = pypi()
    main.add("torch", wheel("torch", "3.0"))
    builds, more = owned_torch("cu1")
    sync(config(tmp_path, '"app"', more), main, *builds)
    handed_back = '[upstream.cu1]\nurl = "https://cu1.test/simple/"\nowns = ["other"]\n'
    cfg = config(tmp_path, '"app", "torch"', handed_back)
    _, report = sync(cfg, main, *builds)
    assert report.moved == ["torch: leaves cu1, which no longer owns it, for pypi"]
    assert nothing_listed(cfg, "cu1")
    assert set(listed(cfg, "torch")) == {"torch-3.0-py3-none-any.whl"}


def test_an_index_taken_out_of_the_configuration_keeps_serving_what_it_had(tmp_path):
    """Lock files hold its addresses, so its pages and files stay in every later generation."""
    pt = Index("pt.test", "html", metadata=False, hashes=False)
    pt.add("torch", wheel("torch", "2.0+cu1", ["lib"]))
    cfg, index = config(tmp_path, '"app"', PYTORCH), pypi()
    sync(cfg, index, pt)
    before = {k: v for k, v in served(cfg).items() if k.startswith("pt/")}
    assert "pt/simple/torch/index.json" in before
    cfg = config(tmp_path, '"app"')  # the same mirror, without that index
    assert not sync(cfg, index)[1].switched  # nothing changed, so nothing is made
    index.add("lib", wheel("lib", "4.0"))
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))
    _, report = sync(cfg, index)
    assert report.switched and report.generation == "000002"
    assert {k: v for k, v in served(cfg).items() if k.startswith("pt/")} == before
    assert Store(cfg.mirror, "pt").check(hashes=True) == (1, [])


def test_a_sync_stopped_while_it_writes_the_new_generation_does_not_switch(tmp_path, monkeypatch):
    """The pages are written in a worker thread, which a cancelled task does not stop by itself."""
    cfg, index = config(tmp_path), pypi()
    sync(cfg, index)
    before = served(cfg)
    index.add("lib", wheel("lib", "4.0"))
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))
    reached, release = threading.Event(), threading.Event()
    real = Mirror._generation

    def paused(self, *a):
        reached.set()
        release.wait(5)
        yield from real(self, *a)

    monkeypatch.setattr(Mirror, "_generation", paused)

    async def go():
        async with Net(cfg.state / "cache", rate=1e6, transport=transport(index), backoff=0) as net:
            m = Mirror(cfg, net)
            await m.explore()
            task = asyncio.ensure_future(m.publish())
            await asyncio.to_thread(reached.wait, 5)
            task.cancel()
            await asyncio.sleep(0.05)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(go())
    assert served(cfg) == before
    assert sorted(p.name for p in (cfg.mirror / "generations").iterdir()) == ["000001"]
    monkeypatch.setattr(Mirror, "_generation", real)
    assert sync(cfg, index)[1].generation == "000002"


def test_a_stop_that_arrives_after_the_switch_reports_the_sync_as_done(tmp_path, monkeypatch):
    cfg, index = config(tmp_path), pypi()
    reached, release = threading.Event(), threading.Event()
    real = sync_module.switch

    def late(mirror, upstreams, render, keep, abandon):
        changed = real(mirror, upstreams, render, keep)  # too far along to be asked
        reached.set()
        release.wait(5)
        return changed

    monkeypatch.setattr(sync_module, "switch", late)

    async def go():
        async with Net(cfg.state / "cache", rate=1e6, transport=transport(index), backoff=0) as net:
            m = Mirror(cfg, net)
            await m.explore()
            task = asyncio.ensure_future(m.publish())
            await asyncio.to_thread(reached.wait, 5)
            task.cancel()
            await asyncio.sleep(0.05)
            release.set()
            return await task

    report = asyncio.run(go())
    assert report.switched and report.generation == "000001" and report.pages == 2
    assert Store(cfg.mirror, "pypi").check(hashes=True) == (4, [])


def test_a_generation_that_was_never_switched_to_is_cleared_away(tmp_path):
    cfg, index = config(tmp_path), pypi()
    sync(cfg, index)
    for name in ("000002", ".tmp-000002"):  # as a run stopped just before its switch leaves
        (cfg.mirror / "generations" / name / "pypi").mkdir(parents=True)
    index.add("lib", wheel("lib", "4.0"))
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))
    assert sync(cfg, index)[1].generation == "000002"
    assert sorted(p.name for p in (cfg.mirror / "generations").iterdir()) == ["000001", "000002"]
    assert "lib-4.0-py3-none-any.whl" in listed(cfg, "lib")
    assert Store(cfg.mirror, "pypi").check(hashes=True)[1] == []


def test_a_mirror_in_the_older_layout_is_carried_into_its_first_generation(tmp_path):
    cfg, index = config(tmp_path), pypi()
    sync(cfg, index)
    old = served(cfg)
    for name in ("simple", "unavailable.json"):  # pages beside the files, and no generations
        shutil.move(cfg.mirror / "current" / "pypi" / name, cfg.mirror / "pypi" / name)
    shutil.rmtree(cfg.mirror / "generations")
    (cfg.mirror / "current").unlink()
    count, problems = Store(cfg.mirror, "pypi").check(hashes=True)
    assert count and not problems  # the older layout is still read
    _, report = sync(cfg, index)
    assert report.switched and report.generation == "000001" and report.downloaded == 0
    assert served(cfg) == old


def test_metadata_is_read_from_the_whole_file_when_ranges_are_refused(tmp_path):
    pt = Index("pt.test", "html", metadata=False, ranges=False)
    pt.add("torch", wheel("torch", "2.0", ["lib==1.0"]))
    cfg = config(tmp_path, '"app"', PYTORCH)
    sync(cfg, pypi(), pt)
    assert "lib-1.0-py3-none-any.whl" in listed(cfg, "lib")


def test_source_archives_bring_their_build_tools(tmp_path):
    index = pypi()
    index.add(
        "old",
        sdist(
            "old",
            "1",
            {
                "PKG-INFO": "Metadata-Version: 1.2\n",
                "old.egg-info/requires.txt": "lib\n\n[x:python_version > '3']\nextra-dep\n",
                "setup.py": "",
            },
        ),
    )
    index.add("setuptools", wheel("setuptools", "80"), wheel("setuptools", "30"))
    index.add("wheel", wheel("wheel", "1"))
    index.add("extra-dep", wheel("extra-dep", "1"))
    cfg = config(tmp_path, '"old"')
    sync(cfg, index)
    assert set(Store(cfg.mirror, "pypi").projects()) == {
        "old",
        "lib",
        "setuptools",
        "wheel",
    }  # nobody declared extra x
    assert list(listed(cfg, "setuptools")) == ["setuptools-80-py3-none-any.whl"]


@pytest.mark.parametrize(
    "project, requires, complete",
    [
        ('dependencies = ["lib", "win; os_name == \'nt\'"]', ["lib", 'win; os_name == "nt"'], True),
        ("", [], True),  # what the table leaves out and does not call dynamic is none
        ('dynamic = ["dependencies"]', [], False),
        ('dynamic = ["optional-dependencies"]\ndependencies = ["lib"]', ["lib"], False),
        (
            "[project.optional-dependencies]\nx = [\"lib; os_name == 'nt' or os_name == 'posix'\"]",
            ['lib; (os_name == "nt" or os_name == "posix") and extra == "x"'],
            True,
        ),
        ('dependencies = "lib"', [], False),  # not a list: no build accepts this
        ("[project.optional-dependencies]\nx = 1", [], False),
        ('optional-dependencies = ["lib"]', [], False),
    ],
)
def test_what_pyproject_toml_states_stands_in_for_metadata_that_is_not_there(
    tmp_path, project, requires, complete
):
    """Issue 38. Only what the table leaves to the build is still unknown."""
    name, data = sdist(
        "old",
        "1",
        {
            "PKG-INFO": "Metadata-Version: 2.1\nName: old\nVersion: 1\n",
            "pyproject.toml": f'[project]\nname = "old"\nversion = "1"\n{project}\n',
        },
    )
    (tmp_path / name).write_bytes(data)
    info = read_sdist(tmp_path / name)
    assert (list(map(Requirement, info.requires)), info.complete) == (
        list(map(Requirement, requires)),
        complete,
    )


def test_a_dropped_connection_resumes(tmp_path):
    cfg, index = config(tmp_path), pypi()
    index.break_after["lib-3.0-py3-none-any.whl"] = 100
    assert not sync(cfg, index)[1].failed
    assert Store(cfg.mirror, "pypi").check(hashes=True) == (4, [])


def test_a_failed_download_holds_the_switch_back_unless_partial_is_allowed(tmp_path):
    cfg, index = config(tmp_path), pypi()
    sync(cfg, index)
    before = served(cfg)
    index.add("lib", wheel("lib", "4.0"), wheel("lib", "5.0"))
    index.corrupt.add("lib-5.0-py3-none-any.whl")
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))
    _, report = sync(cfg, index)
    assert len(report.failed) == 1 and "advertised hash" in report.failed[0]
    assert not report.switched and report.generation == "000001" and served(cfg) == before
    _, report = sync(cfg, index, partial=True)
    assert report.switched and report.generation == "000002" and len(report.failed) == 1
    assert "lib-4.0-py3-none-any.whl" in listed(cfg, "lib")
    assert "lib-5.0-py3-none-any.whl" not in listed(cfg, "lib")
    index.corrupt.clear()
    _, report = sync(cfg, index)
    assert report.downloaded == 1 and report.switched and not report.failed
    assert "lib-5.0-py3-none-any.whl" in listed(cfg, "lib")


APP = "app-1.0-py3-none-any.whl"


def app_and_lib():
    index = Index("pypi.test")
    index.add("app", wheel("app", "1.0", ["lib>=2"]))
    index.add("lib", wheel("lib", "2.0"))
    return index


def test_a_metadata_file_that_cannot_be_fetched_is_read_from_the_wheel_instead(tmp_path):
    cfg, index = config(tmp_path), app_and_lib()
    index.refuse[APP + ".metadata"] = 6  # every try the first reader makes; the seventh works
    _, report = sync(cfg, index)
    assert report.switched and not report.failed and index.refuse[APP + ".metadata"] == 0
    assert set(listed(cfg, "app")) == {APP} and set(listed(cfg, "lib")) == {
        "lib-2.0-py3-none-any.whl"
    }
    assert unmet(cfg) == [] and Store(cfg.mirror, "pypi").check(hashes=True)[1] == []


@pytest.mark.parametrize("ranges", ["cut off", "not a wheel's end"])
def test_a_range_reply_that_is_wrong_sends_the_reader_to_the_whole_wheel(
    tmp_path, monkeypatch, ranges
):
    cfg, index = config(tmp_path), app_and_lib()
    index.refuse[APP + ".metadata"] = 6
    if ranges == "cut off":
        index.short.add(APP)
    else:  # the right length, and nothing a wheel ends with

        async def garbled(self, url, start, stop):
            return b"\0" * (stop - start)

        monkeypatch.setattr(Net, "span", garbled)
    _, report = sync(cfg, index)
    assert report.switched and not report.failed
    assert set(listed(cfg, "app")) == {APP} and listed(cfg, "lib") and unmet(cfg) == []


def test_a_file_whose_requirements_were_never_read_holds_the_switch_back(tmp_path):
    cfg, index = config(tmp_path, '"app", "six"'), app_and_lib()
    index.add("six", wheel("six", "1.0"))
    sync(cfg, index)
    before = served(cfg)
    index.add("app", wheel("app", "2.0", ["lib>=2", "new"]))
    index.add("new", wheel("new", "1.0"))
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))
    # nothing about the new wheel can be fetched while its requirements are looked for:
    # not the metadata file, not a part of the wheel, not the whole of it. Then it recovers.
    late = "app-2.0-py3-none-any.whl"
    index.refuse.update({late + ".metadata": 6, late: 12})
    mirror, report = sync(cfg, index)
    assert index.refuse[late] == 0 and Key("pypi", "new") not in mirror.walk.projects
    assert len(report.failed) == 1 and "what it requires could not be read" in report.failed[0]
    assert not report.switched and report.generation == "000001" and served(cfg) == before
    # the next run finds the wheel where the last one left it, and reads it there
    asked = len(index.log)
    _, report = sync(cfg, index)
    assert report.switched and not report.failed and unmet(cfg) == []
    assert late in listed(cfg, "app") and listed(cfg, "new")
    assert not [line for line in index.log[asked:] if line.endswith(late)]


def test_partial_leaves_out_a_file_whose_requirements_were_never_read(tmp_path):
    cfg, index = config(tmp_path, '"app", "six"'), app_and_lib()
    index.add("six", wheel("six", "1.0"))
    index.refuse.update({APP + ".metadata": 6, APP: 12})
    _, report = sync(cfg, index, partial=True)
    assert report.switched and len(report.failed) == 1
    assert listed(cfg, "six") and not listed(cfg, "app") and unmet(cfg) == []
    assert Store(cfg.mirror, "pypi").check()[1] == []
    _, report = sync(cfg, index)
    assert report.switched and not report.failed and listed(cfg, "app") and listed(cfg, "lib")


def test_generations_share_unchanged_pages_and_old_ones_are_cleared_away(tmp_path):
    cfg, index = config(tmp_path), pypi()  # two generations are kept unless told otherwise
    for version in ("4.0", "5.0", "6.0"):
        sync(cfg, index)
        index.add("lib", wheel("lib", version))
        for p in (cfg.state / "cache" / "pages").rglob("*"):
            os.utime(p, (0, 0))
    _, report = sync(cfg, index)
    assert report.generation == "000004" and report.pages == 1
    kept = sorted(p.name for p in (cfg.mirror / "generations").iterdir())
    assert (
        kept == ["000003", "000004"] and os.readlink(cfg.mirror / "current") == "generations/000004"
    )
    app = "pypi/simple/app/index.json"  # unchanged since the first sync: one file, linked
    a, b = (cfg.mirror / "generations" / g / app for g in kept)
    assert a.stat().st_ino == b.stat().st_ino
    assert (cfg.mirror / "current" / "pypi" / "files").is_symlink()
    _, report = sync(cfg, index)  # nothing new: no generation, nothing written
    assert not report.switched and report.generation == "000004" and report.written == 0


def test_file_names_cannot_escape_the_mirror(tmp_path):
    cfg, index = config(tmp_path), pypi()
    index.add("lib", ("../../evil-1.0-py3-none-any.whl", wheel("evil", "1.0")[1]))
    sync(cfg, index)
    assert not [p for p in tmp_path.rglob("*evil*")]


class Crash(BaseException):
    pass


def unmet(cfg, upstream="pypi"):
    """Requirements of listed wheels that no listed version of another project satisfies."""
    store, out = Store(cfg.mirror, upstream), []
    versions = {
        project: {file_version(File(e["filename"], "")) for e in store.entries(project)}
        for project in store.projects()
    }
    for project in store.projects():
        for e in store.entries(project):
            sha, name = e["hashes"]["sha256"], e["filename"]
            for line in store.path(sha, name + ".metadata").read_text().splitlines():
                if line.startswith("Requires-Dist: "):
                    r = Requirement(line.removeprefix("Requires-Dist: "))
                    have = versions.get(canonicalize_name(r.name), set())
                    if not any(r.specifier.contains(v, prereleases=True) for v in have):
                        out.append(f"{name} needs {r}")
    return out


def served(cfg):
    """What a reader of the mirror sees now: every page of every index, by path."""
    root = (cfg.mirror / "current").resolve()
    return {
        (Path(where) / name).relative_to(root).as_posix(): (Path(where) / name).read_bytes()
        for where, _, names in os.walk(root)
        for name in names
    }


def test_the_index_switches_over_atomically_however_a_sync_is_interrupted(tmp_path, monkeypatch):
    """Stop before the n-th change to the mirror, for every n, on a first sync and on an update.

    Whenever it stops, a reader sees exactly the index from before the sync or exactly the
    index after it, across every page, and never something in between.
    """
    left, interrupted = [10**9], set()

    def ticking(name, real, only=lambda *a: True):
        def step(*a, **k):
            if only(*a):
                left[0] -= 1
                if left[0] < 0:
                    interrupted.add(name)
                    raise Crash
            return real(*a, **k)

        return step

    in_mirror = lambda path, *_: "mirror" in path.parts  # noqa: E731
    monkeypatch.setattr(store_module, "write", ticking("write", store_module.write, in_mirror))
    monkeypatch.setattr(sync_module.Store, "adopt", ticking("adopt", Store.adopt))
    for name in ("_put", "_link", "_move"):
        monkeypatch.setattr(store_module, name, ticking(name, getattr(store_module, name)))

    def update(index):
        index.add("lib", wheel("lib", "4.0", ["fresh"]))
        index.add("fresh", wheel("fresh", "1"))
        return index

    reference = tmp_path / "reference"
    reference.mkdir()
    cfg = config(reference)
    sync(cfg, pypi())
    first = served(cfg)
    for p in (cfg.state / "cache" / "pages").rglob("*"):
        os.utime(p, (0, 0))
    sync(cfg, update(pypi()))
    second = served(cfg)
    assert first and second and first != second and "pypi/simple/fresh/index.json" in second

    def stale(cfg):
        for p in (cfg.state / "cache" / "pages").rglob("*"):
            os.utime(p, (0, 0))

    crashes = 0
    for updating, before, after in ((False, {}, first), (True, first, second)):
        for n in range(400):
            base = tmp_path / f"{updating}-{n}"
            base.mkdir()
            cfg, index = config(base), pypi()
            if updating:
                sync(cfg, index)
                stale(cfg)
                update(index)
            assert served(cfg) == before
            left[0] = n
            try:
                sync(cfg, index)
                finished = True
            except (Crash, BaseExceptionGroup):
                crashes, finished = crashes + 1, False
            left[0] = 10**9
            now = served(cfg)
            assert now == before or now == after  # the whole old index, or the whole new one
            assert Store(cfg.mirror, "pypi").check(hashes=True)[1] == []
            assert unmet(cfg) == []
            sync(cfg, index)  # and the next run completes it
            assert served(cfg) == after
            assert Store(cfg.mirror, "pypi").check(hashes=True)[1] == []
            if finished:
                break
        assert finished
    assert crashes > 30
    assert interrupted == {"write", "adopt", "_put", "_link", "_move"}


def test_a_slow_disk_does_not_stall_the_event_loop(tmp_path, monkeypatch):
    """Every write to the mirror or the cache takes 0.2 s here. Other work must carry on."""
    real_write, real_adopt = store_module.write, Store.adopt

    def write(path, data):
        time.sleep(0.2)
        return real_write(path, data)

    def adopt(self, *a):
        time.sleep(0.2)
        return real_adopt(self, *a)

    monkeypatch.setattr(store_module, "write", write)
    monkeypatch.setattr(sync_module.Store, "adopt", adopt)
    cfg, index, stalls = config(tmp_path), pypi(), [0.0]

    async def go():
        async def watch():
            while True:
                before = time.monotonic()
                await asyncio.sleep(0.005)
                stalls[0] = max(stalls[0], time.monotonic() - before - 0.005)

        watcher = asyncio.create_task(watch())
        async with Net(cfg.state / "cache", rate=1e6, transport=transport(index), backoff=0) as net:
            m = Mirror(cfg, net)
            await m.explore()
            report = await m.publish()
        watcher.cancel()
        return report

    report = asyncio.run(go())
    assert report.downloaded == 4 and report.written > 10
    assert stalls[0] < 0.1, f"the event loop stood still for {stalls[0]:.2f} s"


def test_the_count_of_files_written_is_exact_when_many_are_written_at_once(tmp_path, monkeypatch):
    real = store_module.write

    def slow(path, data):
        time.sleep(0.02)  # long enough for the other workers to finish theirs meanwhile
        return real(path, data)

    monkeypatch.setattr(store_module, "write", slow)
    cfg, index = config(tmp_path, '"many"'), Index("pypi.test")
    index.add("many", *(wheel("many", f"{n}.0") for n in range(1, 41)))
    _, report = sync(cfg, index)
    files = [p for p in (cfg.mirror / "pypi" / "files").rglob("*") if p.is_file()]
    assert len(files) == 80 and report.written == 80 + len(served(cfg))


def test_only_a_bounded_number_of_files_are_in_hand_at_once(tmp_path, monkeypatch):
    index = Index("pypi.test")
    index.add("app", *(wheel("app", f"{n}.0") for n in range(1, 41)))
    cfg, now, most = config(tmp_path), [0], [0]
    real_place = Mirror._place

    async def place(self, key, f, report):
        now[0] += 1
        most[0] = max(most[0], now[0])
        try:
            await real_place(self, key, f, report)
        finally:
            now[0] -= 1

    monkeypatch.setattr(Mirror, "_place", place)
    monkeypatch.setattr(sync_module, "WORKERS", 3)
    _, report = sync(cfg, index)
    assert report.downloaded == 40 and most[0] == 3


@pytest.mark.parametrize(
    "minimums",
    ["minimums = 2", 'minimums = [{lib = "2"}]', "[minimums]\nlib = 2", '[minimums]\nlib = "two"'],
)
def test_a_mistyped_minimums_is_a_named_mistake(tmp_path, minimums):
    (tmp_path / "castorwheel.toml").write_text(
        (minimums + "\n" if not minimums.startswith("[") else "")
        + TOML.format(packages='"app"')
        + (minimums + "\n" if minimums.startswith("[") else "")
    )
    with pytest.raises(ConfigError, match=r"\[minimums\]"):
        load(tmp_path / "castorwheel.toml")


@pytest.mark.parametrize(
    "setting",
    [
        '[network]\ndownloads = "4"',
        "[network]\ndownloads = [4]",
        "[network]\ndownloads = 2.5",
        "[network]\nrequests-per-second = {a = 1}",
        '[network]\nrequests-per-second = "fast"',
        "[network]\nrequests-per-second = true",
        "[network]\ncontact = 5",
    ],
)
def test_a_mistyped_network_setting_is_a_named_mistake(tmp_path, setting):
    (tmp_path / "castorwheel.toml").write_text(TOML.format(packages='"app"') + setting + "\n")
    with pytest.raises(ConfigError, match=r"\[network\]"):
        load(tmp_path / "castorwheel.toml")


def test_configuration_mistakes_are_named(tmp_path):
    with pytest.raises(ConfigError, match=r"unknown setting.*pakages"):
        config(tmp_path, '"a"', "pakages = []")
    for wrong in ("keep-generations = 0", 'keep-generations = "2"', "keep-generations = true"):
        with pytest.raises(ConfigError, match="keep-generations"):
            (tmp_path / "k.toml").write_text(wrong + TOML.format(packages='"a"'))
            load(tmp_path / "k.toml")
    with pytest.raises(ConfigError, match="cannot be called current"):
        (tmp_path / "k.toml").write_text(
            '[targets]\npython=["3.13"]\nplatforms=["windows-amd64"]\n[upstream.current]\nurl="https://x"'
        )
        load(tmp_path / "k.toml")
    with pytest.raises(ConfigError, match="names a file by its address"):
        config(tmp_path, '"demo @ https://host.test/demo-1.0-py3-none-any.whl"')
    with pytest.raises(ConfigError, match="not a requirement"):
        config(tmp_path, '"demo >>> 1"')
    with pytest.raises(ConfigError, match="unknown platform 'solaris'"):
        (tmp_path / "g.toml").write_text(
            '[targets]\npython=["3.13"]\nplatforms=["solaris"]\n[upstream.p]\nurl="https://x"'
        )
        load(tmp_path / "g.toml")


def test_each_cuda_version_listed_becomes_its_own_index(tmp_path):
    base = '[targets]\npython=["3.13"]\nplatforms=["windows-amd64"]\n[upstream.pypi]\nurl="https://pypi.test/simple"\n'
    (tmp_path / "g.toml").write_text(
        base + '[pytorch]\ncuda=["13.4", "13.5"]\npackages=["torch>=2.16"]\n'
    )
    made = load(tmp_path / "g.toml").upstreams[1:]
    assert [(u.name, u.url) for u in made] == [
        ("pytorch-cu134", "https://download.pytorch.org/whl/cu134/"),
        ("pytorch-cu135", "https://download.pytorch.org/whl/cu135/"),
    ]
    assert all(
        u.packages == ("torch>=2.16",) and u.owns == {"torch", "torchvision", "torchaudio"}
        for u in made
    )
    for wrong, said in [
        ('cuda="13.4"', "list of versions"),
        ('cuda=["cu134"]', "list of versions"),
        ('cuda=["13.4","13.4"]', "twice"),
        ('cuda=["13.4"]\nurl="https://x/"', "build"),
    ]:
        (tmp_path / "g.toml").write_text(base + "[pytorch]\n" + wrong)
        with pytest.raises(ConfigError, match=said):
            load(tmp_path / "g.toml")
    (tmp_path / "g.toml").write_text(
        base + '[upstream.pytorch-cu134]\nurl="https://x"\nowns=["torch"]\n[pytorch]\ncuda=["13.4"]'
    )
    with pytest.raises(ConfigError, match="same index name"):
        load(tmp_path / "g.toml")


def test_pages_are_valid_for_both_kinds_of_client(tmp_path):
    cfg, index = config(tmp_path), pypi()
    index.yanked.add("lib-3.0-py3-none-any.whl")
    sync(cfg, index)
    simple = cfg.mirror / "current" / "pypi" / "simple"
    data = json.loads((simple / "lib" / "index.json").read_text())
    assert data["meta"]["api-version"] == "1.4" and data["versions"] == ["2.0", "3.0"]
    text = (simple / "lib" / "index.html").read_text()
    assert (  # two wheels, and the source archive that stands in for the withdrawn one
        text.count("<a ") == 3
        and text.count("data-yanked") == 1
        and text.count("#sha256=") == 3
        and text.count("data-core-metadata") == 2
    )
    assert [p["name"] for p in json.loads((simple / "index.json").read_text())["projects"]] == [
        "app",
        "lib",
    ]


def three():
    index = Index("pypi.test")
    for name in ("original", "first", "second"):
        index.add(name, wheel(name, "1.0"))
    return index


def into_one_mirror(tmp_path, who, package):
    """A configuration with a state directory of its own, writing to the mirror all share."""
    (tmp_path / who).mkdir()
    (tmp_path / who / "castorwheel.toml").write_text(
        f'mirror = "{tmp_path}/mirror"\nstate = "{tmp_path}/{who}/state"\n'
        + TOML.format(packages=f'"{package}"')
    )
    return load(tmp_path / who / "castorwheel.toml")


def root_page(cfg):
    """The projects a client is shown. Fails if `current` points at nothing."""
    page = json.loads((cfg.mirror / "current" / "pypi" / "simple" / "index.json").read_bytes())
    return [p["name"] for p in page["projects"]]


def held_at_its_first_render(monkeypatch, cfg):
    """Stop the sync of `cfg` once it has read the generation in use, until it is let go."""
    reached, go, real = threading.Event(), threading.Event(), Mirror._generation

    def paused(self, *args, **kwargs):
        if self.config.state == cfg.state and not reached.is_set():
            reached.set()
            assert go.wait(20)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Mirror, "_generation", paused)
    return reached, go


def in_its_own_thread(cfg):
    def run():
        with only_run(cfg.state):
            return sync(cfg, three())[1]

    return ThreadPoolExecutor(1).submit(run)


def test_a_second_sync_into_the_same_mirror_ends_before_it_changes_anything(tmp_path, monkeypatch):
    sync(into_one_mirror(tmp_path, "0", "original"), three())
    a, b = into_one_mirror(tmp_path, "a", "first"), into_one_mirror(tmp_path, "b", "second")
    reached, go = held_at_its_first_render(monkeypatch, a)
    first = in_its_own_thread(a)
    assert reached.wait(20)
    before = served(a)
    with only_run(b.state), pytest.raises(Busy, match="another sync is writing to"):
        sync(b, three())
    assert served(a) == before and generation(a.mirror) == "000001"
    assert not list((b.mirror / "pypi" / "files").rglob("second-*"))
    go.set()
    assert first.result(20).generation == "000002" and root_page(a) == ["first", "original"]
    with only_run(b.state):
        assert sync(b, three())[1].generation == "000003"
    assert root_page(a) == ["first", "original", "second"]
    assert Store(a.mirror, "pypi").check(hashes=True)[1] == []


def test_a_switch_gives_way_when_the_mirror_was_switched_under_it(tmp_path, monkeypatch):
    # As where no lock can be had: the writer that finds `current` moved must not switch,
    # nor clear away the generation the other one made.
    monkeypatch.setattr("castorwheel.sync.writing", lambda mirror: contextlib.nullcontext())
    sync(into_one_mirror(tmp_path, "0", "original"), three())
    a, b = into_one_mirror(tmp_path, "a", "first"), into_one_mirror(tmp_path, "b", "second")
    reached, go = held_at_its_first_render(monkeypatch, a)
    first = in_its_own_thread(a)
    assert reached.wait(20)
    assert sync(b, three())[1].generation == "000002"
    go.set()
    with pytest.raises(Busy, match="went from generation 000001 to generation 000002"):
        first.result(20)
    assert generation(a.mirror) == "000002" and root_page(a) == ["original", "second"]
    assert sorted(p.name for p in (a.mirror / "generations").iterdir()) == ["000001", "000002"]
    assert sync(a, three())[1].generation == "000003"
    assert root_page(a) == ["first", "original", "second"]
    assert Store(a.mirror, "pypi").check(hashes=True)[1] == []


def test_a_writer_that_gives_way_leaves_the_generation_in_use_alone(tmp_path, monkeypatch):
    # Two writers with no lock between them. The first has its generation 000002 ready and
    # stops just short of switching. The second takes that for a leftover, clears it away,
    # makes its own 000002 and switches. The first must then give way without touching it.
    cfg = config(tmp_path)
    sync(cfg, pypi())
    root = cfg.mirror / "generations"
    ready, go, real = threading.Event(), threading.Event(), store_module._move

    def held(source, dest):
        real(source, dest)
        if dest == root / "000002" and not ready.is_set():
            ready.set()
            assert go.wait(20)

    monkeypatch.setattr(store_module, "_move", held)

    def pages(text):
        return lambda: iter([("pypi/simple/index.json", text)])

    first = ThreadPoolExecutor(1).submit(store_module.switch, cfg.mirror, ["pypi"], pages(b"1"))
    assert ready.wait(20)
    assert store_module.switch(cfg.mirror, ["pypi"], pages(b"2")) is not None
    go.set()
    with pytest.raises(Busy, match="went from generation 000001 to generation 000002"):
        first.result(20)
    assert (cfg.mirror / "current/pypi/simple/index.json").read_bytes() == b"2"


def test_a_check_reads_one_generation_even_if_the_index_switches_meanwhile(tmp_path, monkeypatch):
    cfg, index = config(tmp_path), pypi()
    sync(cfg, index)
    real, switched = Path.read_bytes, []

    def switching(self):
        data = real(self)
        if self.parent.name == "simple" and self.name == "index.json" and not switched:
            switched.append(True)  # between the two root pages, a sync adds a project
            index.add("six", wheel("six", "1.0"))
            sync(config(tmp_path, '"app", "six"'), index)
        return data

    monkeypatch.setattr(Path, "read_bytes", switching)
    assert Store(cfg.mirror, "pypi").check(hashes=True) == (4, [])
    assert switched and generation(cfg.mirror) == "000002"
    assert Store(cfg.mirror, "pypi").check(hashes=True) == (5, [])


def test_a_check_starts_again_when_the_generation_it_reads_is_cleared_away(tmp_path, monkeypatch):
    def cfg(packages):
        text = "keep-generations = 1\n" + TOML.format(packages=packages)
        (tmp_path / "castorwheel.toml").write_text(text)
        return load(tmp_path / "castorwheel.toml")

    index = pypi()
    sync(cfg('"app"'), index)
    real, switched = Path.read_bytes, []

    def switching(self):
        data = real(self)
        if self.parent.name == "simple" and self.name == "index.json" and not switched:
            switched.append(True)  # a sync switches, and keeps no generation but its own
            index.add("six", wheel("six", "1.0"))
            sync(cfg('"app", "six"'), index)
        return data

    monkeypatch.setattr(Path, "read_bytes", switching)
    store = Store(tmp_path / "mirror", "pypi")
    assert store.check(hashes=True) == (5, [])
    assert switched and not (tmp_path / "mirror/generations/000001").exists()


def test_a_check_starts_again_when_its_generation_goes_between_two_looks_at_a_project(
    tmp_path, monkeypatch
):
    """The project's pages were there when the index was gone through, and are gone when
    they are read. That is a generation cleared away, and no fault of the mirror's."""

    def cfg(packages):
        text = "keep-generations = 1\n" + TOML.format(packages=packages)
        (tmp_path / "castorwheel.toml").write_text(text)
        return load(tmp_path / "castorwheel.toml")

    index = pypi()
    sync(cfg('"app"'), index)
    real, switched = Path.read_bytes, []

    def switching(self):
        if self.parent.parent.name == "simple" and self.name == "index.json" and not switched:
            switched.append(True)  # a sync switches, and keeps no generation but its own
            index.add("six", wheel("six", "1.0"))
            sync(cfg('"app", "six"'), index)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", switching)
    store = Store(tmp_path / "mirror", "pypi")
    assert store.check(hashes=True) == (5, [])
    assert switched and not (tmp_path / "mirror/generations/000001").exists()


def test_the_mirror_is_let_go_when_a_sync_ends_however_it_ends(tmp_path):
    cfg, index = config(tmp_path), pypi()
    index.corrupt.add("lib-3.0-py3-none-any.whl")
    assert sync(cfg, index)[1].failed
    with writing(cfg.mirror):
        pass
    with writing(cfg.mirror), pytest.raises(Busy):
        sync(cfg, pypi())


def test_an_index_cannot_take_a_name_the_mirror_directory_uses_itself(tmp_path):
    for name in (".lock", "current", "a/b"):
        more = f'[upstream."{name}"]\nurl = "https://x.test/"\nowns = ["x"]\n'
        with pytest.raises(ConfigError, match="an index cannot be called"):
            config(tmp_path, more=more)


def test_two_runs_cannot_share_one_state_directory(tmp_path):
    with (
        only_run(tmp_path / "state"),
        pytest.raises(Busy, match="another plan or sync"),
        only_run(tmp_path / "state"),
    ):
        pass
    with only_run(tmp_path / "state"):
        pass


def test_retry_after_is_read_in_both_forms():
    assert retry_after("120", 0) == 120
    assert retry_after("Wed, 21 Oct 2015 07:28:00 GMT", 1445412420) == 60
    assert retry_after("Wed, 21 Oct 2015 07:28:00 GMT", 1445412500) == 0
    assert retry_after("soon", 0) is None and retry_after("", 0) is None


def test_requests_to_one_host_are_spaced_and_a_slow_down_is_obeyed(tmp_path):
    times, refused = [], [True]

    def handle(request):
        times.append((request.url.host, time.monotonic()))
        assert request.headers["user-agent"] == "castorwheel/0.1 (ops@example.org)"
        if request.url.host == "a.test" and refused[0]:
            refused[0] = False
            return httpx.Response(429, headers={"retry-after": "1"})
        return httpx.Response(200, content=b"x")

    async def go():
        async with Net(
            tmp_path, rate=20, transport=httpx.MockTransport(handle), contact="ops@example.org"
        ) as net:
            await asyncio.gather(
                *(net.constant(f"https://{h}.test/{i}") for i in range(5) for h in "ab")
            )

    asyncio.run(go())
    a, b = ([t for h, t in times if h == f"{x}.test"] for x in "ab")
    assert all(
        later - earlier >= 0.045 for earlier, later in itertools.pairwise(b)
    )  # 20 a second, never faster
    assert b[-1] - b[0] < 0.5  # one host being told to wait does not hold up another
    assert (
        len(a) == 6 and min(a[1:]) - a[0] >= 1
    )  # everything for the refused host waited the second it asked for
    assert all(later - earlier >= 0.045 for earlier, later in itertools.pairwise(sorted(a)))


def test_a_generation_leaves_its_name_before_any_of_it_is_removed(tmp_path, monkeypatch):
    """A check that reads a generation takes one that still stands for whole. So a
    generation that is being cleared away must not stand under its name meanwhile, with
    some of its indexes gone and looking like indexes that serve nothing."""
    cfg = replace(config(tmp_path), keep_generations=1)
    index = pypi()
    sync(cfg, index)
    numbered = cfg.mirror / "generations"
    seen = []
    real = shutil.rmtree

    def watch(path, *args, **kwargs):
        if Path(path).parent == numbered:
            seen.append((Path(path).name, sorted(p.name for p in numbered.glob("0*"))))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(store_module.shutil, "rmtree", watch)
    index.add("app", wheel("app", "3.0", ["lib>=2"]))
    sync(replace(cfg, state=tmp_path / "other-state"), index)
    assert seen == [(".tmp-gone-000001", ["000002"])]
    index.add("app", wheel("app", "4.0", ["lib>=2"]))
    sync(replace(cfg, state=tmp_path / "third-state", keep_generations=2), index)
    seen.clear()
    store_module.forget(cfg.mirror)  # as `prune --delete` does before it removes files
    assert seen == [(".tmp-gone-000002", ["000003"])]
    assert sorted(p.name for p in numbered.iterdir()) == ["000003"]
