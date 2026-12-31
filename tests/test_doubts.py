# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""What a sync says when it cannot be sure what a package needs."""

import json
import os

import pytest
from fake import Index, sdist, wheel
from test_cli import run as run
from test_verify import needs_uv
from test_walk import kept
from test_walk import run as walk

from castorwheel.config import load
from castorwheel.dists import Info, read_sdist
from castorwheel.doubts import KINDS, Doubt
from castorwheel.store import Store
from castorwheel.targets import build
from castorwheel.walk import Upstream

BOTH = build(["3.12"], ["ubuntu-24.04-x86_64", "windows-amd64"])
OLD = "Metadata-Version: 2.1\nName: core\nVersion: 1\n"
TOML = """
[targets]
python = ["3.12"]
platforms = ["manylinux_2_40_x86_64"]
[upstream.pypi]
url = "https://pypi.test/simple"
packages = ["pkg"]
"""


def doubts(info, packages=("pkg",), others=(), **options):
    index = {"pkg": {"1": info}, **{name: {"1": Info()} for name in ("lib", *others)}}
    w = walk(list(packages), index, **options)
    return w, [(d.kind, d.project) for d in w.doubts()]


@pytest.mark.parametrize(
    "marker",
    [
        "sys_platform ~= 'linux'",
        "sys_platform === 'linux'",
        "python_full_version ~= '3'",
        "extras == 'x'",
        "'x' in dependency_groups",
        "python_version >= platform_release",
        "platform_release == platform_version",
    ],
)
def test_a_condition_with_no_answer_is_followed_and_said(marker):
    """Most of these ended the whole sync, in an error that named no package."""
    w, found = doubts(Info([f"lib; {marker}"]))
    assert kept(w, "lib") == ["1"]
    assert found == [("undecided", "pypi/pkg")]


@pytest.mark.parametrize(
    "marker, said",
    [
        ("platform_release == '10'", True),
        ("platform_release == '10' and sys_platform == 'win32'", True),
        # that every client on Windows needs it says nothing about those on Linux
        ("sys_platform == 'win32' or platform_release == '7'", True),
        # what no target meets on any release, or every one on all of them, is not in doubt
        ("platform_release == '10' and sys_platform == 'darwin'", False),
        ("platform_release == '10' or os_name in 'posix nt'", False),
    ],
)
def test_a_dependency_for_some_releases_of_the_system_is_said(marker, said):
    _, found = doubts(Info([f"lib; {marker}"]), targets=BOTH)
    assert found == ([("system", "pypi/pkg")] if said else [])


def test_an_extra_in_use_settles_nothing_for_a_build():
    text = "lib; extra == 'fast' or platform_release == '7'"
    index = {"lib": {"1": Info()}, "pkg": {"pkg-1.tar.gz": Info(extras=["fast"], build=[text])}}
    assert [d.kind for d in walk(["pkg"], index).doubts()] == ["system"]


def test_an_extra_that_needs_a_dependency_everywhere_does_not_speak_for_a_plain_install():
    text = "lib; extra == 'fast' or platform_release == '10'"
    index = {"lib": {"1": Info()}, "pkg": {"1": Info([text], extras=["fast"])}}
    assert [(d.kind, d.versions) for d in walk(["pkg"], index).doubts()] == [("system", ("1",))]
    # nor does an extra that only another version has
    index["pkg"] = {"1": Info([text]), "2": Info(extras=["fast"])}
    assert [(d.kind, d.versions) for d in walk(["pkg"], index).doubts()] == [("system", ("1",))]
    # every client is sure of its own answer here, though they differ
    index["pkg"] = {"1": Info(["lib; extra == 'fast'"], extras=["fast"])}
    assert walk(["pkg"], index).doubts() == []


def test_a_name_that_no_target_has_is_undecided_with_every_packaging(monkeypatch):
    """packaging 25.0 and 26.0 raise KeyError here, and not an error of their own."""

    def evaluate(self, environment=None):
        raise KeyError("extras")

    monkeypatch.setattr("packaging.markers.Marker.evaluate", evaluate)
    w, found = doubts(Info(["lib; extras == 'x'"]))
    assert kept(w, "lib") == ["1"] and found == [("undecided", "pypi/pkg")]
    assert doubts(Info(["lib (<3.*); extras == 'x'"]))[1] == [("unparsed", "pypi/pkg")]


def test_a_dependency_at_an_address_is_said():
    w, found = doubts(Info(["lib @ https://example.test/lib.zip"]))
    assert kept(w, "lib") == ["1"] and found == [("address", "pypi/pkg")]


def test_a_dependency_that_cannot_be_parsed_is_said_where_it_matters():
    """gluonts 0.10.5 has such lines for extras, which most who need gluonts never ask for."""
    bad = "lib (<3.*,>=2.9.*) ; extra == 'r'"
    info = Info([bad], extras=["r"])
    w, found = doubts(info)
    assert found == [("unparsed", "pypi/pkg")] and bad in w.doubts()[0].detail
    assert doubts(info, skip_extras=frozenset({"r"}))[1] == []
    user = {"app": {"1": Info(["pkg"])}, "pkg": {"1": info}}
    assert walk(["app"], user).doubts() == []
    # with a condition that cannot be read either, nothing says that it does not matter
    assert doubts(Info(["lib (<3.*) ; nonsense"]))[1] == [("unparsed", "pypi/pkg")]


def test_an_extra_that_no_version_has_is_said():
    index = {"pkg": {"1": Info(["lib[fast,Old_Name]"])}}
    index["lib"] = {"1": Info(), "2": Info(extras=["old-name"])}
    (doubt,) = walk(["pkg"], index).doubts()
    assert (doubt.kind, doubt.project) == ("extra", "pypi/lib")
    assert doubt.detail == "[fast], asked for by pypi/pkg"
    # an extra left out by the configuration is known, and so is one only a condition names
    index["lib"]["1"] = Info(["dep; extra == 'fast'"])
    assert walk(["pkg"], index, skip_extras=frozenset({"old-name"})).doubts() == []
    # what is asked for in the configuration counts too
    (doubt,) = walk(["lib[typo]"], {"lib": {"1": Info()}}).doubts()
    assert doubt.detail == "[typo], asked for by the configuration"


def test_a_wheel_speaks_for_the_source_archive_of_its_version():
    unsure = Info(complete=False, doubts={"undeclared": "x", "build": "y"})
    index = {"pkg": {"pkg-1.tar.gz": unsure, "pkg-2.tar.gz": unsure}}
    index["pkg"]["pkg-2-cp312-cp312-win_amd64.whl"] = Info()
    found = walk(["pkg"], index, targets=BOTH).doubts()
    # the archive still has to be built where the wheel does not install
    assert [(d.kind, d.versions) for d in found] == [("build", ("1", "2")), ("undeclared", ("1",))]
    found = walk(["pkg"], index, targets=BOTH, build_tools=False).doubts()
    assert [d.kind for d in found] == ["undeclared"]


def test_a_tool_that_a_build_backend_adds_is_said_unless_it_is_mirrored():
    index = {"pkg": {"pkg-1.tar.gz": Info(backend="mesonpy")}, "ninja": {"1": Info()}}
    (doubt,) = walk(["pkg"], index).doubts()
    assert doubt.kind == "build" and "ninja and patchelf" in doubt.detail
    (doubt,) = walk(["pkg", "ninja"], index).doubts()
    assert "ninja" not in doubt.detail and "patchelf" in doubt.detail
    windows = build(["3.12"], ["windows-amd64"])
    assert walk(["pkg", "ninja"], index, targets=windows).doubts() == []
    # a tool for one system is none for the other, unless only the first has to build
    index |= {"ninja": {"ninja-1-py3-none-win_amd64.whl": Info()}, "patchelf": {"1": Info()}}
    named = ["pkg", "ninja", "patchelf"]
    (doubt,) = walk(named, index, targets=BOTH).doubts()
    assert "ninja" in doubt.detail and "patchelf" not in doubt.detail
    # nor is one that only later patch releases of the Python can install
    index["ninja"] = {"1": Info()}
    late = {"ninja-1-py3-none-any.whl": ">=3.12.5"}
    assert walk(named, index, targets=BOTH, python=late).doubts() == [doubt]
    assert walk(named, index, targets=BOTH).doubts() == []
    index["ninja"] = {"ninja-1-py3-none-win_amd64.whl": Info()}
    index["pkg"]["pkg-1-cp312-cp312-manylinux_2_17_x86_64.whl"] = Info()
    assert walk(named, index, targets=BOTH).doubts() == []


def test_a_withdrawn_tool_is_none_for_a_build():
    index = {"pkg": {"pkg-1.tar.gz": Info(backend="mesonpy")}, "patchelf": {"1": Info()}}
    index["ninja"] = {"1": Info()}
    named, gone = ["pkg", "patchelf", "ninja==1"], ["ninja-1-py3-none-any.whl"]
    assert walk(named, index).doubts() == []
    (doubt,) = walk(named, index, withdrawn=gone).doubts()
    assert doubt.kind == "build" and "ninja" in doubt.detail


def test_a_tool_has_to_be_on_each_index_a_client_can_have():
    """Two indexes that own a name are alternatives, such as two CUDA builds."""
    pypi = {"pkg": {"pkg-1.tar.gz": Info(backend="mesonpy")}, "patchelf": {"1": Info()}}
    index = {"pypi": pypi, "one": {"ninja": {"1": Info()}}, "two": {"ninja": {"1": Info()}}}
    owns = frozenset({"ninja"})
    one, two = (Upstream(name, f"https://{name}/", ("ninja",), owns) for name in ("one", "two"))
    named = ["pkg", "patchelf"]
    assert walk(named, index, extra_upstreams=(one, two)).doubts() == []
    two = Upstream("two", "https://two/", (), owns)
    (doubt,) = walk(named, index, extra_upstreams=(one, two)).doubts()
    assert doubt.kind == "build" and "ninja" in doubt.detail


def test_a_withdrawn_wheel_does_not_speak_for_an_archive_that_stands():
    files = {"pkg-1.tar.gz": Info(doubts={"hidden": "x"}), "pkg-1-py3-none-any.whl": Info()}
    index, wheel_, both = {"pkg": files}, ["pkg-1-py3-none-any.whl"], list(files)
    assert walk(["pkg"], index).doubts() == []
    assert [d.kind for d in walk(["pkg"], index, withdrawn=wheel_).doubts()] == ["hidden"]
    assert walk(["pkg==1"], index, withdrawn=both, sdists="always").doubts() == []


@pytest.mark.parametrize(
    "info, script, project, kinds",
    [
        (OLD, "setup(name='core')", "", {"undeclared"}),
        # as in requests 1.2.3
        (OLD, "requires = []\nsetup(install_requires=requires)", "", {"hidden"}),
        (OLD, "setup(install_requires=[], extras_require={})", "", {"undeclared"}),
        (OLD, "setup(**{'install_requires': ['leaf']})", "", {"hidden"}),
        (OLD + "Requires-Dist: leaf\n", "setup(install_requires=['leaf'])", "", set()),
        (
            OLD + "Requires-Dist: leaf\n",
            "if sys.platform == 'win32': r.append('x')\nsetup(install_requires=r)",
            "",
            {"conditional"},
        ),
        # what a build may not change is settled, whatever the script looks at
        (
            OLD.replace("2.1", "2.3") + "Requires-Dist: leaf\n",
            "if sys.platform == 'win32': r.append('x')\nsetup(install_requires=r)",
            "",
            set(),
        ),
        (
            OLD + "Requires-Dist: leaf\n",
            "sys.platform\nsetup(install_requires=r)",
            "[project]\nname = 'core'\nversion = '1'\ndependencies = ['leaf']",
            set(),
        ),
        (
            OLD + "Requires-Dist: leaf\n",
            "setup(setup_requires=['pbr'])",
            "",
            {"build"},
        ),
        (OLD + "Requires-Dist: leaf\n", "setup(setup_requires=[])", "", set()),
        (OLD + "Requires-Dist: leaf\n", "", "[project", {"build"}),
    ],
)
def test_what_a_build_script_gives_away(tmp_path, info, script, project, kinds):
    files = {"PKG-INFO": info, "setup.py": script, "pyproject.toml": project}
    name, data = sdist("core", "1", files)
    (tmp_path / name).write_bytes(data)
    assert set(read_sdist(tmp_path / name).doubts) == kinds


def test_doubts_do_not_depend_on_the_order_of_the_answers():
    """They are published, and a sync that finds nothing new must make no generation."""
    texts = ["lib[a]", "lib[b]; platform_release == '1'", "lib (>=1.0", "lib[a]; os_name ~= 'x'"]
    index = {
        "pkg": {str(v): Info(texts[v % 3 :], extras=["e"]) for v in range(1, 6)},
        "app": {"1": Info(["pkg[e]", "lib[a]"])},
        "lib": {"1": Info(["pkg[z]"]), "2": Info()},
    }
    one, other = (walk(["app", "pkg"], index, flip=flip).doubts() for flip in (False, True))
    assert one == other and {d.kind for d in one} == {"unparsed", "extra", "undecided", "system"}


def test_a_long_run_of_versions_is_shortened_for_reading_only():
    doubt = Doubt("pypi/pkg", "undeclared", "why", tuple("123456"))
    assert str(doubt) == "pypi/pkg 1 to 6 (6 versions): why"
    assert doubt.entry()["versions"] == list("123456")


def uncertain_index():
    index = Index("pypi.test")
    index.add("pkg", wheel("pkg", "1", ["core", "lib; platform_release in '7'"]))
    index.add("core", sdist("core", "1", {"PKG-INFO": OLD, "setup.py": "install_requires=x"}))
    for name in ("setuptools", "wheel"):
        index.add(name, wheel(name, "70"))
    return index


def test_a_sync_publishes_its_doubts_and_goes_on(run, tmp_path):
    index = uncertain_index()
    index.add("lib", wheel("lib", "1"))
    done = run("sync", toml=TOML, index=index)
    assert done.exit_code == 0 and "Switched to generation" in done.stdout
    assert "Uncertain dependencies: 1 hidden, 1 system. See uncertain.json" in done.stdout
    assert KINDS["hidden"] in done.stdout
    written = json.loads((run.mirror / "current/pypi/uncertain.json").read_bytes())
    assert [(e["kind"], e["project"], e["versions"]) for e in written] == [
        ("hidden", "core", ["1"]),
        ("system", "pkg", ["1"]),
    ]
    planned = json.loads(run("plan", "--json", toml=TOML).stdout)["uncertain"]
    assert [e | {"project": e["project"].partition("/")[2]} for e in planned] == written
    store = Store(load(tmp_path / "castorwheel.toml").mirror, "pypi")
    assert [d.entry() for d in store.uncertain()] == written
    assert "Nothing changed" in run("sync", toml=TOML).stdout


def test_a_mirror_made_before_doubts_were_kept_has_none(run):
    assert run("sync").exit_code == 0
    where = run.mirror / "current/pypi/uncertain.json"
    assert json.loads(where.read_bytes()) == []
    where.unlink()
    assert Store(run.mirror, "pypi").uncertain() == []


@needs_uv
@pytest.mark.parametrize("there", [True, False])
def test_verify_says_what_uv_could_not_be_asked(run, there):
    """Issue 39. uv takes the release to be empty, and the empty text is in every other."""
    index = Index("pypi.test")
    index.add("pkg", wheel("pkg", "1", ["lib; platform_release in '7'"]))
    if there:
        index.add("lib", wheel("lib", "1"))
    assert run("sync", toml=TOML, index=index).exit_code == 0
    result = run("verify", "--resolve", toml=TOML)
    assert "Not checked, as uv takes the release of the system to be empty (1):" in result.stdout
    assert result.exit_code == (0 if there else 1)  # what is said changes no verdict
    assert ("This may be no fault of the mirror" in result.stdout) is not there


SYSTEM = "lib; platform_release == '10'"


def recorded(run):
    return [(d.kind, d.project, d.versions) for d in Store(run.mirror, "pypi").uncertain()]


def stale(tmp_path):
    for p in tmp_path.rglob("cache/pages/**/*"):
        os.utime(p, (0, 0))


def later(run, tmp_path, toml=TOML):
    """Sync again, once the pages kept from the sync before have gone stale."""
    stale(tmp_path)
    done = run("sync", toml=toml)
    assert done.exit_code == 0, done.output
    return done.output


def retained(run, tmp_path):
    """A mirror that lists pkg 1, whose need for lib is uncertain, after upstream dropped it."""
    index = Index("pypi.test")
    index.add("pkg", wheel("pkg", "1", [SYSTEM]), wheel("pkg", "2"))
    index.add("lib", wheel("lib", "1"))
    assert run("sync", toml=TOML, index=index).exit_code == 0
    assert recorded(run) == [("system", "pkg", ("1",))]
    del index.projects["pkg"]["pkg-1-py3-none-any.whl"]
    return index, later(run, tmp_path)


def test_a_doubt_stays_while_the_mirror_lists_the_release(run, tmp_path):
    index, said = retained(run, tmp_path)
    assert "Kept, though no longer upstream" in said and "Uncertain dependencies: 1 system" in said
    assert recorded(run) == [("system", "pkg", ("1",))]
    assert "Nothing changed" in later(run, tmp_path)
    # it joins what is found now, and stays when the package is no longer asked for
    index.add("pkg", wheel("pkg", "3", [SYSTEM]))
    later(run, tmp_path)
    assert recorded(run) == [("system", "pkg", ("1", "3"))]
    later(run, tmp_path, TOML.replace('"pkg"', '"lib"'))
    assert recorded(run) == [("system", "pkg", ("1", "3"))]


@needs_uv
def test_verify_still_says_what_it_did_not_check_of_a_release_gone_upstream(run, tmp_path):
    retained(run, tmp_path)
    result = run("verify", "--resolve", "--every-version", toml=TOML)
    assert result.exit_code == 0 and "3 checks, 0 failed" in result.stdout
    assert "to be empty (1):" in result.stdout and "pypi/pkg 1: " in result.stdout


def test_a_doubt_goes_when_a_prune_takes_the_release_off_the_pages(run, tmp_path):
    both = TOML.replace('["3.12"]', '["3.11", "3.12"]')
    index = Index("pypi.test")
    index.add("pkg", *(wheel("pkg", v, [SYSTEM], tag=f"cp31{v}-none-any") for v in "12"))
    index.add("old", wheel("old", "1", [SYSTEM], tag="cp311-none-any"))
    index.add("lib", wheel("lib", "1"))
    both = both.replace('"pkg"', '"pkg", "old"')
    assert run("sync", toml=both, index=index).exit_code == 0
    assert recorded(run) == [("system", "old", ("1",)), ("system", "pkg", ("1", "2"))]
    assert run("prune", "--delete", toml=TOML).exit_code == 0
    assert recorded(run) == [("system", "pkg", ("2",))]
    later(run, tmp_path)
    assert recorded(run) == [("system", "pkg", ("2",))]


def test_a_wheel_that_comes_later_settles_the_doubts_of_an_archive(run, tmp_path):
    index = uncertain_index()
    script = "setup(install_requires=x, setup_requires=y)"
    index.add("core", sdist("core", "1", {"PKG-INFO": OLD, "setup.py": script}))
    assert run("sync", toml=TOML, index=index).exit_code == 0
    assert {kind for kind, *_ in recorded(run)} == {"hidden", "build", "system"}
    index.add("core", wheel("core", "1"))
    later(run, tmp_path)
    assert len(Store(run.mirror, "pypi").entries("core")) == 2
    assert recorded(run) == [("system", "pkg", ("1",))]


def test_a_wheel_settles_nothing_until_it_is_published(run, tmp_path):
    """A partial sync publishes without the files it could not fetch."""
    index = uncertain_index()
    script = "setup(install_requires=x, setup_requires=y)"
    index.add("core", sdist("core", "1", {"PKG-INFO": OLD, "setup.py": script}))
    assert run("sync", toml=TOML, index=index).exit_code == 0
    before = recorded(run)
    index.add("core", wheel("core", "1"))
    index.add("pkg", wheel("pkg", "2", ["lib; platform_release in '7'", "core[no]"]))
    index.refuse |= {"core-1-py3-none-any.whl": 99, "pkg-2-py3-none-any.whl": 99}
    stale(tmp_path)
    done = run("sync", "--partial", toml=TOML)
    assert done.exit_code == 1 and len(Store(run.mirror, "pypi").entries("core")) == 1
    # nor is anything said of pkg 2, or of the extra it asks for, as it is not there
    assert recorded(run) == before
    index.refuse.clear()
    later(run, tmp_path)
    assert recorded(run) == [("extra", "core", ()), ("system", "pkg", ("1", "2"))]


@pytest.mark.parametrize("extras", [["fast"], []])
def test_an_extra_that_a_condition_names_counts_once_its_file_is_published(run, tmp_path, extras):
    index = Index("pypi.test")
    index.add("pkg", wheel("pkg", "1", ["lib[fast]"]))
    index.add("lib", wheel("lib", "1"))
    index.add("opt", wheel("opt", "1"))
    assert run("sync", toml=TOML, index=index).exit_code == 0
    assert recorded(run) == [("extra", "lib", ())]
    index.add("lib", wheel("lib", "2", ["opt; extra == 'fast'"], extras=extras))
    index.refuse["lib-2-py3-none-any.whl"] = 99
    stale(tmp_path)
    assert run("sync", "--partial", toml=TOML).exit_code == 1
    assert recorded(run) == [("extra", "lib", ())]
    index.refuse.clear()
    later(run, tmp_path)
    assert recorded(run) == []
    # and goes on counting when only the mirror still has that file
    del index.projects["lib"]["lib-2-py3-none-any.whl"]
    later(run, tmp_path)
    assert recorded(run) == []


def test_an_extra_that_only_a_kept_source_archive_has_is_there(run, tmp_path):
    index = Index("pypi.test")
    info = "Metadata-Version: 2.2\nName: lib\nVersion: 1\nProvides-Extra: fast\n"
    index.add("pkg", wheel("pkg", "1", ["lib[fast]"]))
    index.add("lib", sdist("lib", "1", {"PKG-INFO": info}))
    for name in ("setuptools", "wheel"):
        index.add(name, wheel(name, "70"))
    assert run("sync", toml=TOML, index=index).exit_code == 0
    assert recorded(run) == []
    index.projects["lib"].clear()
    index.add("lib", wheel("lib", "2"))
    later(run, tmp_path)
    assert recorded(run) == []


def test_a_withdrawn_wheel_does_not_speak_for_an_archive_the_mirror_kept(run, tmp_path):
    index = uncertain_index()
    assert run("sync", toml=TOML, index=index).exit_code == 0
    before = recorded(run)
    assert ("hidden", "core", ("1",)) in before
    index.projects["core"].clear()
    index.add("core", wheel("core", "1"))
    index.yanked.add("core-1-py3-none-any.whl")
    later(run, tmp_path)
    assert len(Store(run.mirror, "pypi").entries("core")) == 2
    assert recorded(run) == before


def test_what_the_mirror_kept_counts_for_what_is_found_now(run, tmp_path):
    index = Index("pypi.test")
    index.add("pkg", wheel("pkg", "1", ["lib[fast]", "core"]))
    index.add("lib", wheel("lib", "1", extras=["Fast"]), wheel("lib", "2"))
    index.add("core", wheel("core", "1"))
    assert run("sync", toml=TOML, index=index).exit_code == 0
    assert recorded(run) == []
    # the extra is one that a kept release has, and the kept wheel speaks for the new archive
    del index.projects["lib"]["lib-1-py3-none-any.whl"]
    del index.projects["core"]["core-1-py3-none-any.whl"]
    index.add("core", sdist("core", "1", {"PKG-INFO": OLD, "setup.py": "install_requires=x"}))
    for name in ("setuptools", "wheel"):
        index.add(name, wheel(name, "70"))
    later(run, tmp_path)
    assert recorded(run) == []


BAD = ["[{}]", "{}", "[1]", "nonsense", '[{"project":"a","kind":"b","detail":"c","versions":[]}]']


@needs_uv
@pytest.mark.parametrize("text", BAD)
def test_a_record_that_cannot_be_read_ends_nothing(run, tmp_path, text):
    retained(run, tmp_path)
    where = run.mirror / "current/pypi/uncertain.json"
    where.unlink()  # it can share its content with the generation before
    where.write_text(text)
    result = run("verify", "--resolve", toml=TOML)
    assert result.exit_code == 0 and "1 checks, 0 failed" in result.stdout
    named = "pypi/uncertain.json does not hold a list of uncertain dependencies"
    assert "as the record of it cannot be read (1):" in result.stdout and named in result.stdout
    # the next sync writes a sound one, and says that something is lost
    assert f"{named}. What it said of files no longer upstream is lost" in later(run, tmp_path)
    assert recorded(run) == []
