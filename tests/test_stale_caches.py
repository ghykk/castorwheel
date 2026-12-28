# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""What the state directory keeps of a file is used only while the index says the same of it.

An index can put other content at an address it has used. What an earlier run kept from
that address then belongs to the old content, and must not be taken for the new.
"""

import asyncio
import hashlib
from datetime import timedelta

import httpx
import pytest
from fake import Index, metadata_of, sdist, wheel
from test_cli import run  # noqa: F401  (a fixture)
from test_cooldown import NOW, WEEK, ago, stale, sync
from test_mirror import config, listed

from castorwheel.net import Net
from castorwheel.store import Store


def source(dependency):
    return sdist(
        "app",
        "1.0",
        {
            "PKG-INFO": (
                f"Metadata-Version: 2.3\nName: app\nVersion: 1.0\nRequires-Dist: {dependency}\n"
            ),
            "pyproject.toml": "[build-system]\nrequires = []\n",
        },
    )


def planned(run, cfg):  # noqa: F811
    """An index whose source archive `plan` has read, and so left in the state directory."""
    index = Index("pypi.test")
    index.add("app", source("oldlib"))
    index.add("oldlib", wheel("oldlib", "1"))
    index.add("newlib", wheel("newlib", "1"))
    assert run("plan", index=index).exit_code == 0
    assert not cfg.mirror.exists()
    return index


# ------------------------------------------------------------------ whole files


def test_an_archive_kept_by_plan_is_fetched_again_once_the_index_gives_it_another_hash(
    run,  # noqa: F811
    tmp_path,
):
    """Issue 27: the old archive was published under the new hash, with the old requirements."""
    cfg = config(tmp_path)
    index = planned(run, cfg)
    name, new = source("newlib")
    index.add("app", (name, new))
    stale(cfg)
    result = run("sync", index=index)
    assert result.exit_code == 0, result.stdout
    verified = run("verify", "--hashes")
    assert verified.exit_code == 0, verified.stdout
    sha = listed(cfg, "app")[name]["hashes"]["sha256"]
    assert Store(cfg.mirror, "pypi").path(sha, name).read_bytes() == new
    assert (bool(listed(cfg, "newlib")), bool(listed(cfg, "oldlib"))) == (True, False)


def test_a_changed_archive_that_cannot_be_fetched_leaves_the_mirror_as_it_was(
    run,  # noqa: F811
    tmp_path,
):
    cfg = config(tmp_path)
    index = planned(run, cfg)
    name, _ = source("newlib")
    index.add("app", source("newlib"))
    index.corrupt.add(name)  # what arrives is not what the page advertises
    stale(cfg)
    result = run("sync", index=index)
    assert result.exit_code != 0
    assert not (cfg.mirror / "current").exists()
    index.corrupt.clear()
    assert run("sync", index=index).exit_code == 0
    assert run("verify", "--hashes").exit_code == 0
    assert listed(cfg, "newlib")


def test_an_archive_kept_by_plan_is_not_fetched_again_while_its_hash_stands(
    run,  # noqa: F811
    tmp_path,
):
    cfg = config(tmp_path)
    index = planned(run, cfg)
    stale(cfg)
    assert run("sync", index=index).exit_code == 0
    assert index.log.count("GET /app/app-1.0.tar.gz") == 1
    assert run("verify", "--hashes").exit_code == 0


def test_a_kept_download_that_no_longer_matches_is_replaced(tmp_path):
    served = [b"old"]

    def handle(request):
        requests.append(request.url.path)
        return httpx.Response(200, content=served[0])

    requests: list[str] = []
    old, new = (hashlib.sha256(b).hexdigest() for b in (b"old", b"new"))

    async def go():
        async with Net(tmp_path, rate=1e6, transport=httpx.MockTransport(handle)) as net:
            first = await net.file("https://f.test/a.tar.gz", old)
            assert (first[0].read_bytes(), first[1:]) == (b"old", (old, 3))
        # A later run: nothing is known of the file but what the cache holds.
        async with Net(tmp_path, rate=1e6, transport=httpx.MockTransport(handle)) as net:
            assert await net.file("https://f.test/a.tar.gz", old) == first
            assert await net.file("https://f.test/a.tar.gz", None) == first
            assert len(requests) == 1
            served[0] = b"new"
            again = await net.file("https://f.test/a.tar.gz", new)
            assert (again[0].read_bytes(), again[1:]) == (b"new", (new, 3))
            assert await net.file("https://f.test/a.tar.gz", new) == again
            assert len(requests) == 2

    asyncio.run(go())


# ------------------------------------------------------------------ what was read of a wheel


@pytest.mark.parametrize("metadata", [True, False])
def test_a_wheel_put_in_place_of_another_brings_its_own_requirements(tmp_path, metadata):
    """Issue 28: the new wheel was published with what the old one required."""
    cfg = config(tmp_path, '"app"', WEEK)
    index = Index("pypi.test", metadata=metadata)
    old = wheel("app", "1.0")
    index.add("app", old)
    index.uploaded[old[0]] = ago(100)
    sync(cfg, index)
    new = wheel("app", "1.0", ["lib>=2"])
    lib = wheel("lib", "2.0")
    index.add("app", new)
    index.add("lib", lib)
    index.uploaded[new[0]] = ago(1)
    index.uploaded[lib[0]] = ago(100)
    stale(cfg)
    _, waiting = sync(cfg, index)
    assert waiting.downloaded == 0
    stale(cfg)
    _, done = sync(cfg, index, now=NOW + timedelta(days=8))
    assert done.switched and not done.failed
    store = Store(cfg.mirror, "pypi")
    sha = listed(cfg, "app")[new[0]]["hashes"]["sha256"]
    assert store.path(sha, new[0]).read_bytes() == new[1]
    sidecar = store.path(sha, new[0] + ".metadata").read_bytes()
    assert store.check(hashes=True)[1] == []
    assert (sidecar == metadata_of(new[1]), lib[0] in listed(cfg, "lib")) == (True, True)


@pytest.mark.parametrize("metadata", [True, False])
def test_a_wheel_replaced_between_plan_and_sync_brings_its_own_requirements(
    run,  # noqa: F811
    tmp_path,
    metadata,
):
    cfg = config(tmp_path)
    index = Index("pypi.test", metadata=metadata)
    index.add("app", wheel("app", "1.0", ["oldlib"]))
    index.add("oldlib", wheel("oldlib", "1"))
    index.add("newlib", wheel("newlib", "1"))
    assert run("plan", index=index).exit_code == 0
    name, new = wheel("app", "1.0", ["newlib"])
    index.add("app", (name, new))
    stale(cfg)
    assert run("sync", index=index).exit_code == 0
    assert run("verify", "--hashes").exit_code == 0
    store = Store(cfg.mirror, "pypi")
    sha = listed(cfg, "app")[name]["hashes"]["sha256"]
    assert store.path(sha, name + ".metadata").read_bytes() == metadata_of(new)
    assert (bool(listed(cfg, "newlib")), bool(listed(cfg, "oldlib"))) == (True, False)


@pytest.mark.parametrize("metadata", [True, False])
def test_what_plan_read_of_a_wheel_is_not_asked_for_again_while_its_hash_stands(
    run,  # noqa: F811
    tmp_path,
    metadata,
):
    cfg = config(tmp_path)
    index = Index("pypi.test", metadata=metadata)
    index.add("app", wheel("app", "1.0", ["lib"]))
    index.add("lib", wheel("lib", "1"))
    assert run("plan", index=index).exit_code == 0
    asked = len(index.log)
    assert run("sync", index=index).exit_code == 0
    assert sorted(index.log[asked:]) == [  # the two wheels, whole, and nothing else
        "GET /app/app-1.0-py3-none-any.whl",
        "GET /lib/lib-1-py3-none-any.whl",
    ]
    assert listed(cfg, "lib")


def test_a_kept_metadata_file_is_used_only_while_it_is_as_advertised(tmp_path):
    served = [b"old"]

    def handle(request):
        requests.append(request.url.path)
        return httpx.Response(200, content=served[0])

    requests: list[str] = []
    old, new = (hashlib.sha256(b).hexdigest() for b in (b"old", b"new"))
    url = "https://f.test/a.whl.metadata"

    async def go():
        async with Net(tmp_path, rate=1e6, transport=httpx.MockTransport(handle)) as net:
            assert await net.constant(url, old) == b"old"
            assert await net.constant(url, old) == b"old"
            assert len(requests) == 1
            served[0] = b"new"
            assert await net.constant(url, new) == b"new"
            assert await net.constant(url, new) == b"new"
            assert len(requests) == 2
            # Not as advertised, kept or fetched: nothing to go by.
            assert await net.constant(url, old) is None

    asyncio.run(go())


def test_what_is_kept_without_a_hash_of_its_own_goes_by_the_hash_of_its_file(tmp_path):
    """An index may say that a wheel has a metadata file and give no hash for it, and may
    leave a file's size out. What is kept of either belongs to the wheel as it was then."""
    served = [b"old"]

    def handle(request):
        requests.append(f"{request.method} {request.url.path}")
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(served[0]))})
        return httpx.Response(200, content=served[0])

    requests: list[str] = []
    url = "https://f.test/a.whl"

    async def go():
        async with Net(tmp_path, rate=1e6, transport=httpx.MockTransport(handle)) as net:
            assert await net.constant(url + ".metadata", content="1" * 64) == b"old"
            assert await net.size(url, "1" * 64) == 3
            served[0] = b"newer"
            assert await net.constant(url + ".metadata", content="1" * 64) == b"old"
            assert await net.size(url, "1" * 64) == 3
            assert len(requests) == 2
            assert await net.constant(url + ".metadata", content="2" * 64) == b"newer"
            assert await net.size(url, "2" * 64) == 5
            assert await net.size(url, "2" * 64) == 5
            assert len(requests) == 4

    asyncio.run(go())
