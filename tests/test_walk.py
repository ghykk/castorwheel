# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The rules for what gets mirrored.

Plain values in and out: nothing here touches a network or a disk.
"""

import functools
import itertools
import random
from datetime import date

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag
from packaging.version import InvalidVersion, Version

from castorwheel.dists import Info
from castorwheel.pages import File, Page
from castorwheel.systems import systems
from castorwheel.targets import Platform, Target, build, supported
from castorwheel.walk import (
    EVERY,
    Key,
    Upstream,
    Walk,
    WantPage,
    accepts,
    builds,
    fits,
    limits_on,
    select,
    spans,
)

LINUX = build(["3.12", "3.13"], ["ubuntu-24.04-x86_64"])


def run(
    packages,
    index,
    targets=LINUX,
    extra_upstreams=(),
    flip=False,
    python=None,
    withdrawn=(),
    **options,
):
    """index: {upstream: {project: {version or filename: Info}}}.

    A bare version means a pure Python wheel. `python` is the Requires-Python that the
    page gives for a file, by filename. `withdrawn` names the files that are.
    """
    python = python or {}
    index = index if "pypi" in index else {"pypi": index}

    def files(project, versions):
        return {
            (
                v
                if v.endswith((".whl", ".tar.gz"))
                else f"{project.replace('-', '_')}-{v}-py3-none-any.whl"
            ): i
            for v, i in versions.items()
        }

    walk = Walk(
        targets, [Upstream("pypi", "https://p/", tuple(packages)), *extra_upstreams], **options
    )
    while questions := list(walk.questions()):
        for q in reversed(questions) if flip else questions:
            known = index[q.key.upstream].get(q.key.name)
            if isinstance(q, WantPage):
                walk.feed_page(
                    q.key,
                    Page(
                        q.key.name,
                        [
                            File(
                                n,
                                f"https://f/{n}",
                                requires_python=python.get(n),
                                yanked=n in withdrawn,
                            )
                            for n in files(q.key.name, known)
                        ],
                    )
                    if known
                    else None,
                )
            else:
                walk.feed_info(q.key, q.filename, files(q.key.name, known)[q.filename])
    return walk


def kept(walk, name, upstream="pypi"):
    p = walk.projects.get(Key(upstream, name))
    return [str(v) for v in sorted(p.kept)] if p else None


def test_dependency_is_mirrored_from_the_oldest_version_anyone_accepts_upwards():
    walk = run(
        ["a", "b"],
        {
            "a": {"1": Info(["lib>=3"])},
            "b": {"1": Info(["lib>=2,<4"])},
            "lib": {"1": Info(), "2": Info(), "3": Info(), "4": Info()},
        },
    )
    assert kept(walk, "lib") == ["2", "3", "4"]


def test_lowest_version_drops_when_a_later_find_needs_older():
    walk = run(
        ["a"],
        {
            "a": {"1": Info(["lib>=3", "deep"])},
            "deep": {"1": Info(["lib==1"])},
            "lib": {"1": Info(["old-only"]), "2": Info(), "3": Info()},
            "old-only": {"5": Info()},
        },
    )
    assert kept(walk, "lib") == ["1", "2", "3"]
    assert kept(walk, "old-only") == ["5"]


def test_a_requirement_without_a_lower_limit_brings_every_version_it_accepts():
    """Decision on #37. Which version a client takes depends on all that it installs, so
    none is left out for another requirement to have settled on a newer one."""
    index = {
        "a": {"1": Info(["lib", "lib!=4"])},
        "b": {"1": Info(["c"])},
        "c": {"1": Info(["lib>=3"])},
        "lib": {"1": Info(["relic"]), **{str(v): Info() for v in range(2, 6)}},
        "relic": {"1": Info()},
    }
    walk = run(["a", "b"], index)
    assert kept(walk, "lib") == ["1", "2", "3", "4", "5"]
    assert kept(walk, "relic") == ["1"]  # and what the oldest of them needs is followed
    assert kept(run(["b"], index), "lib") == ["3", "4", "5"]
    index["a"] = {"1": Info(["lib!=1"])}
    assert kept(run(["a", "b"], index), "lib") == ["2", "3", "4", "5"]


def test_an_upper_limit_that_nothing_kept_satisfies_still_counts():
    walk = run(
        ["a"], {"a": {"1": Info(["lib>=3", "lib<2"])}, "lib": {str(v): Info() for v in range(1, 5)}}
    )
    assert kept(walk, "lib") == ["1", "2", "3", "4"] and not walk.gaps()


def test_a_release_that_would_have_to_be_compiled_is_not_passed_over_for_a_newer_wheel():
    """Decision on #37. A newer wheel does not raise the lowest version that is asked for."""
    lib = {"lib-1.tar.gz": Info(), "lib-2-py3-none-any.whl": Info(), "lib-3.tar.gz": Info()}
    index = {"a": {"1": Info(["lib>=0"])}, "lib": lib}
    assert kept(run(["a"], index, build_tools=False), "lib") == ["1", "2", "3"]
    assert kept(run(["lib"], index, build_tools=False), "lib") == ["1", "2", "3"]
    # Unless source archives are not mirrored at all.
    assert kept(run(["a"], index, build_tools=False, sdists="never"), "lib") == ["2"]
    # A wheel for some patch releases of the one Python leaves the others the archive before.
    middle = {"lib-2-py3-none-any.whl": ">=3.13.1,<3.13.4"}
    walk = run(["a"], index, targets=LINUX[1:], build_tools=False, python=middle)
    assert LINUX[1].python == "3.13" and kept(walk, "lib") == ["1", "2", "3"]


def test_the_result_does_not_depend_on_the_order_of_answers():
    index = {
        "a": {"1": Info(["b", "c<9", "d>=2"]), "2": Info(["c>=5"])},
        "b": {str(v): Info([f"d>={v}", "c"]) for v in range(1, 9)},
        "c": {str(v): Info(["d"]) for v in range(1, 9)},
        "d": {str(v): Info(["b>=4"]) for v in range(1, 9)},
    }
    seen = set()
    for flip in (False, True):
        walk = run(["a"], index, flip=flip)
        seen.add(str({str(k): kept(walk, k.name) for k in sorted(walk.projects, key=str)}))
    assert len(seen) == 1


def test_old_versions_of_named_packages_are_neither_kept_nor_followed():
    walk = run(
        ["a>=2"],
        {
            "a": {"1": Info(["relic"]), "2": Info(["lib"])},
            "lib": {"1": Info()},
            "relic": {"1": Info()},
        },
    )
    assert kept(walk, "a") == ["2"]
    assert kept(walk, "relic") is None


def test_a_minimum_is_never_lowered_by_a_dependency_and_the_gap_is_reported():
    walk = run(
        ["torch>=2", "old"], {"torch": {"1": Info(), "2": Info()}, "old": {"1": Info(["torch<2"])}}
    )
    assert kept(walk, "torch") == ["2"]
    assert [(str(k), spec) for k, spec, _ in walk.gaps()] == [("pypi/torch", "<2")]


def test_a_named_package_the_index_does_not_have_yet_is_reported_and_the_rest_goes_on():
    walk = run(["torch>=2", "audio>=2"], {"torch": {"2": Info()}, "audio": {"1": Info()}})
    assert kept(walk, "torch") == ["2"] and not kept(walk, "audio")
    assert [(str(k), spec, why) for k, spec, why in walk.gaps()] == [
        ("pypi/audio", ">=2", "the configuration")
    ]


def test_a_client_has_one_of_the_indexes_that_own_the_same_names_and_all_of_the_others():
    def owner(name, *owns):
        return Upstream(name, f"https://{name}/", owns=frozenset(owns))

    pypi = Upstream("pypi", "https://p/")
    assert builds([pypi], "pypi") == [()]
    cuda = [owner("cu1", "torch", "vision"), owner("cu2", "torch", "vision")]
    assert builds([pypi, *cuda], "pypi") == [("cu1",), ("cu2",)]
    assert builds([pypi, *cuda], "cu2") == [("cu2",)]
    other = owner("corp", "internal")
    assert builds([pypi, *cuda, other], "pypi") == [("corp", "cu1"), ("corp", "cu2")]
    assert builds([pypi, *cuda, other], "cu1") == [("corp", "cu1")]
    assert builds([pypi, *cuda, other], "corp") == [("corp", "cu1"), ("corp", "cu2")]
    # b shares a name with a and another with c, which does not make a and c alternatives
    chain = [owner("a", "alpha"), owner("b", "alpha", "beta"), owner("c", "beta")]
    assert builds([pypi, *chain], "a") == [("a", "c")]
    assert builds([pypi, *chain], "b") == [("b",)]
    assert builds([pypi, *chain], "pypi") == [("a", "c"), ("b",)]


def test_the_ways_to_combine_indexes_are_every_maximal_set_and_found_without_trying_all():
    def owner(name, *owns):
        return Upstream(name, f"https://{name}/", owns=frozenset(owns))

    pypi = Upstream("pypi", "https://p/")
    # Sixty indexes that share nothing make one combination. Trying each subset of them
    # would not end, so that this returns at all is the test.
    apart = [owner(f"i{n:02}", f"p{n}") for n in range(60)]
    assert builds([pypi, *apart], "pypi") == [tuple(u.name for u in apart)]
    cuda = [owner(f"cu{n}", "torch") for n in range(3)]
    assert builds([pypi, *apart, *cuda], "pypi") == [
        tuple(sorted([*(u.name for u in apart), c.name])) for c in cuda
    ]
    # against the definition, on every way seven indexes can share four names
    chooser = random.Random(7)
    for _ in range(300):
        some = [
            owner(f"x{n}", *chooser.sample("abcd", chooser.randint(1, 3)))
            for n in range(chooser.randint(1, 7))
        ]
        apart_sets = [
            c
            for size in range(len(some) + 1)
            for c in itertools.combinations(some, size)
            if all(not a.owns & b.owns for a, b in itertools.combinations(c, 2))
        ]
        maximal = [c for c in apart_sets if not any(set(c) < set(d) for d in apart_sets)]
        assert builds([pypi, *some], "pypi") == sorted(tuple(u.name for u in c) for c in maximal)
        asking = some[0]
        assert builds([pypi, *some], asking.name) == sorted(
            tuple(u.name for u in c) for c in maximal if asking in c
        )


BY_PYTHON = ["lib<2; python_version < '3.13'", "lib>=2; python_version >= '3.13'"]


def test_configured_requirements_limit_a_package_only_where_their_markers_apply():
    walk = run(BY_PYTHON, {"lib": {"1": Info(), "2": Info(), "3": Info()}})
    assert kept(walk, "lib") == ["1", "2", "3"] and not walk.gaps() and not walk.idle


def test_a_file_only_a_target_shut_out_by_the_configuration_could_use_is_left_out():
    old, new = (f"lib-2-cp{v}-cp{v}-manylinux_2_28_x86_64.whl" for v in ("312", "313"))
    walk = run(BY_PYTHON, {"lib": {"1": Info(), old: Info(), new: Info()}})
    assert [f.filename for f in walk.projects[Key("pypi", "lib")].kept[Version("2")]] == [new]


def test_a_dependency_cannot_bring_back_what_the_configuration_shuts_out_on_every_target():
    walk = run(
        ["lib>=2; python_version < '3.13'", "lib>=3; python_version >= '3.13'", "a"],
        {"a": {"1": Info(["lib<2"])}, "lib": {"1": Info(), "2": Info(), "3": Info()}},
    )
    assert kept(walk, "lib") == ["2", "3"]
    assert [(str(k), spec) for k, spec, _ in walk.gaps()] == [("pypi/lib", "<2")]


def test_a_requirement_whose_marker_fits_no_target_is_set_aside_and_said():
    for_windows = "winonly>=2; sys_platform == 'win32'"
    index = {"a": {"1": Info()}, "winonly": {"1": Info(), "2": Info()}}
    walk = run([for_windows, "a"], index)
    assert kept(walk, "winonly") is None and not walk.gaps()
    assert walk.idle == [("pypi", for_windows)] and walk.unavailable() == {"pypi": {}}
    # reached some other way, the package is not held to a limit meant for Windows
    index["a"]["1"] = Info(["winonly"])
    assert kept(run([for_windows, "a"], index), "winonly") == ["1", "2"]


def test_requirements_that_contradict_each_other_on_one_target_are_reported():
    index = {"lib": {"1": Info(), "2": Info()}}
    walk = run(["lib<2", "lib>=2"], index)
    assert not kept(walk, "lib")
    assert [(str(k), s, why) for k, s, why in walk.gaps()] == [
        ("pypi/lib", "<2,>=2", "the configuration")
    ]
    walk = run(["lib<2", "lib>=2; python_version >= '3.13'"], index)
    assert kept(walk, "lib") == ["1"]  # what Python 3.12 was promised still arrives
    assert [(str(k), s, why) for k, s, why in walk.gaps()] == [
        ("pypi/lib", "<2,>=2", "the configuration for python 3.13 on ubuntu-24.04-x86_64")
    ]


MIDDLE = "python_full_version >= '3.13.1' and python_full_version < '3.13.4'"


def test_a_marker_that_holds_only_between_two_patch_releases_is_not_passed_over():
    """Issue 31. Neither 3.13.0 nor the last 3.13 meets it, and 3.13.1 to 3.13.3 do."""
    walk = run([f"lib; {MIDDLE}"], {"lib": {"1": Info()}})
    assert kept(walk, "lib") == ["1"] and not walk.idle and not walk.gaps()
    walk = run(["a"], {"a": {"1": Info([f"lib; {MIDDLE}"])}, "lib": {"1": Info()}})
    assert kept(walk, "lib") == ["1"]
    # A Python that is no target is still none, whichever of its patch releases is named.
    elsewhere = "lib; python_full_version >= '3.11.1' and python_full_version < '3.11.4'"
    walk = run([elsewhere], {"lib": {"1": Info()}})
    assert kept(walk, "lib") is None and walk.idle == [("pypi", elsewhere)]


@pytest.mark.parametrize(
    "marker, patches",
    [
        ("python_version >= '3.12'", (0, 99)),
        # 3.13 is 3.13.0, so a bound written with two numbers is one at the first release
        ("python_full_version > '3.13'", (0, 1, 99)),
        ("python_full_version > '3.13.0'", (0, 1, 99)),
        ("python_full_version != '3.13.*'", (0, 1, 99)),
        ("python_full_version >= '3.12.5'", (0, 99)),  # of another Python: nothing to tell apart
        ("python_full_version == '3.13.0'", (0, 1, 99)),
        (MIDDLE, (0, 1, 2, 3, 4, 5, 99)),
        ("python_full_version == '3.13.99'", (0, 98, 99, 100)),
        ("platform_release >= '6.13.7'", (0, 99)),
    ],
)
def test_a_marker_is_tried_around_each_patch_release_it_names(marker, patches):
    (target,) = build(["3.13"], ["windows-amd64"])
    assert target.patches(marker) == patches
    assert target.environment(4)["python_full_version"] == "3.13.4"
    assert target.environments == [target.environment(0), target.environment(99)]


def limits(target, *requirements):
    return [str(limit) for limit in limits_on(map(Requirement, requirements), target)]


def test_requirements_are_held_together_only_on_the_patch_releases_they_share():
    """Issue 31. A client runs one patch release, and meets what applies to that one."""
    old, new = LINUX
    split = ["lib==1; python_full_version < '3.13.2'", "lib==2; python_full_version >= '3.13.2'"]
    assert limits(old, *split) == ["==1"]
    assert limits(new, *split) == ["==1", "==2"]
    walk = run(split, {"lib": {"1": Info(), "2": Info(), "3": Info()}})
    assert kept(walk, "lib") == ["1", "2"] and not walk.gaps()
    # Where two do share patch releases, they must both hold on those, and only on those.
    shared = ["lib<3; python_full_version < '3.13.5'", "lib>=2; python_full_version >= '3.13.2'"]
    assert limits(new, *shared) == ["<3", "<3,>=2", ">=2"]
    assert limits(new, "lib<3", "lib>=2", "lib!=2.5; sys_platform == 'win32'") == ["<3,>=2"]
    assert limits(new, "lib<3; python_version < '3.13'") == []
    clash = ["lib<2; python_full_version < '3.13.5'", "lib>=2; python_full_version >= '3.13.2'"]
    walk = run(clash, {"lib": {"1": Info(), "2": Info()}})
    assert kept(walk, "lib") == ["1", "2"]  # each is still met where it applies alone
    assert [(str(k), s, why) for k, s, why in walk.gaps()] == [
        ("pypi/lib", "<2,>=2", "the configuration for python 3.13 on ubuntu-24.04-x86_64")
    ]


def test_a_marker_that_looks_for_the_release_in_a_text_is_tried_on_every_patch_release():
    """Review of #37. `in` compares as text, so `in '3.13.10'` holds on 3.13.1 as well, a
    release that the marker does not name and that is not beside one it names."""
    _, new = LINUX
    assert new.patches("python_full_version in '3.13.10'") == tuple(range(100))
    assert new.patches("'13.1' not in python_full_version") == tuple(range(100))
    assert new.patches("sys_platform in 'linux' and python_full_version > '3.13.2'") == (
        *(0, 1, 2, 3),
        99,
    )
    clash = ["lib==1; python_full_version in '3.13.10'", "lib==2; python_full_version in '3.13.12'"]
    assert limits(new, *clash) == ["==1,==2", "==1", "==2"]  # on 3.13.1, 3.13.10 and 3.13.12
    walk = run(clash, {"lib": {"1": Info(), "2": Info()}})
    assert [(str(k), s, why) for k, s, why in walk.gaps()] == [
        ("pypi/lib", "==1,==2", "the configuration for python 3.13 on ubuntu-24.04-x86_64")
    ]
    # A dependency's marker is read the same way.
    index = {"a": {"1": Info(["lib; '13.1' in python_full_version"])}, "lib": {"1": Info()}}
    assert kept(run(["a"], index), "lib") == ["1"]


WINDOWS = build(["3.13"], ["windows-amd64"])


@pytest.mark.parametrize(
    "marker, wanted",
    [
        ("platform_release == '10'", True),
        ("'10' == platform_release", True),
        ("platform_release not in '10 11'", True),
        ("platform_release ~= '10.0'", True),
        ("platform_version < '10.0.19045' and platform_version >= '10'", True),
        # Both at once is what a kernel of WSL is, and no version number can be.
        ("platform_release >= '5.15' and 'microsoft' in platform_release", True),
        ("platform_release == '10' and sys_platform == 'win32'", True),
        ("platform_release == '10' and sys_platform == 'darwin'", False),
        ("sys_platform == 'linux' and (platform_release > '5' or os_name == 'nt')", False),
        ("platform_release == '10' and extra == 'fast'", False),  # nobody asked for the extra
    ],
)
def test_a_marker_on_the_release_of_the_system_is_judged_by_the_rest_of_it(marker, wanted):
    """Issue 39. A target does not name the release, so a client can run any."""
    index = {"a": {"1": Info([f"lib; {marker}"])}, "lib": {"1": Info()}}
    assert kept(run(["a"], index, WINDOWS), "lib") == (["1"] if wanted else None)
    walk = run([f"lib; {marker}"], index, WINDOWS)
    assert (kept(walk, "lib"), walk.idle) == (
        (["1"], []) if wanted else (None, [("pypi", f"lib; {marker}")])
    )


@pytest.mark.parametrize(
    "requirements, expected",
    [
        (["lib==1; platform_release == '10'", "lib==2; platform_release == '11'"], ["==1", "==2"]),
        (["lib==1; platform_release < '11'", "lib==2; platform_release >= '11'"], ["==1", "==2"]),
        (
            ["lib==1; '10' in platform_release", "lib==2; '10' not in platform_release"],
            ["==1", "==2"],
        ),
        (["lib<3; platform_release >= '10'", "lib>=2; platform_release >= '11'"], ["<3", "<3,>=2"]),
        (["lib<3; platform_release < '10.0'", "lib>=2; platform_release == '10'"], ["<3", ">=2"]),
        # The release says nothing about the version, so these two can meet.
        (
            ["lib<3; platform_release == '10'", "lib>=2; platform_version >= '10.0.2'"],
            ["<3", "<3,>=2", ">=2"],
        ),
        # 10 is one of the releases that the text names, and 10.0 equals 10 and is not.
        (
            ["lib<3; platform_release in '10 11'", "lib>=2; platform_release == '10'"],
            ["<3", "<3,>=2", ">=2"],
        ),
        # 10 and 11 again, by the first number only.
        (
            ["lib==1; platform_release == '10.*'", "lib==2; platform_release == '11.*'"],
            ["==1", "==2"],
        ),
        (
            ["lib==1; platform_release == '10.*'", "lib==2; platform_release != '10.*'"],
            ["==1", "==2"],
        ),
        (
            ["lib==1; platform_release ~= '10.0'", "lib==2; platform_release >= '11'"],
            ["==1", "==2"],
        ),
        (
            ["lib==1; platform_release ~= '10.2'", "lib==2; platform_release < '10.2'"],
            ["==1", "==2"],
        ),
        (
            ["lib<3; platform_release == '10.*'", "lib>=2; platform_release == '10.5'"],
            ["<3", "<3,>=2"],
        ),
        (
            ["lib<3; platform_release == '10.*'", "lib>=2; platform_release ~= '10.2'"],
            ["<3", "<3,>=2"],
        ),
        # `===` goes by the text, where `==` has 10 and 10.0 for one version.
        (
            ["lib==1; platform_release === '10'", "lib==2; platform_release === '10.0'"],
            ["==1", "==2"],
        ),
        (["lib<3; platform_release == '10'", "lib>=2; platform_release == '10.0'"], ["<3,>=2"]),
        (
            ["lib<3; platform_release == '10'", "lib>=2; platform_release === '10.0'"],
            ["<3", "<3,>=2"],
        ),
        (
            ["lib<3; platform_release === '10'", "lib>=2; platform_release == '10.0'"],
            ["<3,>=2", ">=2"],
        ),
        # An order between versions leaves out what comes just before or after a release.
        (
            ["lib==1; platform_release < '11'", "lib==2; platform_release == '11rc1'"],
            ["==1", "==2"],
        ),
        (
            ["lib==1; platform_release > '10'", "lib==2; platform_release == '10.post1'"],
            ["==1", "==2"],
        ),
        (
            ["lib==1; platform_release < '11'", "lib==2; platform_release >= '11rc1'"],
            ["==1", "==2"],
        ),
        # What holds the longer text holds the shorter one as well.
        (
            [
                "lib==1; 'microsoft-standard' in platform_release",
                "lib==2; 'microsoft' not in platform_release",
            ],
            ["==1", "==2"],
        ),
        (
            ["lib==1; platform_release in '10 11'", "lib==2; platform_release not in '9 10 11'"],
            ["==1", "==2"],
        ),
        (
            ["lib==1; 'WSL' in platform_release", "lib==2; platform_release in '10 11'"],
            ["==1", "==2"],
        ),
        (["lib<3; platform_release > '10rc1' and platform_release < '10rc3'"], ["<3"]),
        # Nothing that is in the text is 12 or above.
        (
            ["lib==1; platform_release in '10 11'", "lib==2; platform_release >= '12'"],
            ["==1", "==2"],
        ),
        (
            ["lib<3; platform_release in '10 11'", "lib>=2; platform_release >= '11'"],
            ["<3", "<3,>=2", ">=2"],
        ),
        # 5.15+microsoft is the version 5.15 is.
        (["lib; platform_release == '5.15' and 'microsoft' in platform_release"], [""]),
        (["lib; platform_release == '5.15' and '-microsoft' in platform_release"], [""]),
    ],
)
def test_requirements_are_held_together_only_on_the_systems_they_share(requirements, expected):
    """Issue 39. No client runs release 10 and release 11, so pins for the two do not clash."""
    (target,) = WINDOWS
    assert sorted(limits(target, *requirements)) == sorted(expected)
    parsed = list(map(Requirement, requirements))
    assert spans(parsed, target) == dict.fromkeys(limits_on(parsed, target), EVERY)
    walk = run(requirements, {"lib": {"1": Info(), "2": Info(), "3": Info()}}, WINDOWS)
    assert not walk.gaps()


def test_the_kinds_of_system_are_those_that_some_release_is():
    """Issue 39. Every combination of answers that a release gives is found, and no other."""
    texts = ("10", "10.0", "10.2", "11", "10rc1", "10rc3", "11rc1", "11a2", "10.post1", "10.post3")
    texts += ("10.dev2", "10.dev4")
    markers = [f"platform_release {op} '{t}'" for op in ("==", "!=", "===") for t in texts]
    markers += [f"platform_release {op} '{t}'" for op in ("<", "<=", ">", ">=") for t in texts]
    markers += [f"platform_release {op}" for op in ("== '10.*'", "!= '11.*'", "~= '10.2'")]
    within = ("10 11", "10.2,11rc1", "9 10 10.0")
    markers += [f"platform_release {op} '{text}'" for op in ("in", "not in") for text in within]
    held = ("microsoft", "microsoft-standard", "-standard")
    markers += [f"'{text}' {op} platform_release" for op in ("in", "not in") for text in held]
    marks = ["", ".0", ".0.0", ".0.0.0.1", *(f".dev{n}" for n in (0, 2, 3, 4, 5))]
    marks += [f"{kind}{n}" for kind in ("a", "rc", ".post") for n in (0, 1, 2, 3, 4, 99)]
    marks += [f"{kind}{n}.dev0" for kind in ("a", "rc", ".post") for n in (1, 2, 3, 4)]
    numbers = ("0", "9", "10", "10.1", "10.2", "10.2.5", "10.3", "10.9", "11", "11.1", "12")
    real = [f"{number}{mark}" for number in numbers for mark in marks]
    local = ("microsoft", "microsoft-standard", "my-standard", "microsoft.my-standard")
    real += [f"{release}+{part}" for release in real for part in local]
    real += ["6.8.0-45-generic", *(f"6.8.0-45-{part}" for part in local)]
    pieces = {t[i:j] for t in within for i in range(len(t)) for j in range(i + 1, len(t) + 1)}
    real += [piece for piece in pieces if piece == piece.strip()]

    @functools.cache
    def holds(marker: Marker, release: str) -> bool:
        try:
            return marker.evaluate({"platform_release": release})
        except InvalidVersion:  # packaging 24.2 has no answer for what is not a version
            return False

    pick = random.Random(39)
    for _ in range(300):
        asked = [Marker(m) for m in pick.sample(markers, pick.choice((2, 3)))]
        found = {tuple(kind[str(m)] for m in asked) for kind in systems(asked)}
        given = {tuple(holds(m, r) for m in asked) for r in real}
        assert found == given, list(map(str, asked))


def test_patch_releases_that_nothing_is_configured_for_take_what_a_dependency_needs():
    """Review of #37. `lib==2` is for releases before 3.13.2. Later ones are free, and are
    not a reason to start from the oldest version there is."""
    pin = "lib==2; python_full_version < '3.13.2'"
    index = {"lib": {"1": Info(), "2": Info(), "3": Info()}, "a": {"1": Info(["lib<2"])}}
    walk = run([pin], index)
    assert kept(walk, "lib") == ["2", "3"] and not walk.gaps()
    walk = run([pin, "a"], index)
    assert kept(walk, "lib") == ["1", "2", "3"] and not walk.gaps()
    # Python 3.12 is held to the pin on every patch release, and has no part in the rest.
    old, new = (f"lib-1-cp{v}-cp{v}-manylinux_2_28_x86_64.whl" for v in ("312", "313"))
    walk = run([pin, "a"], index | {"lib": {old: Info(), new: Info(), "2": Info()}})
    assert [f.filename for f in walk.projects[Key("pypi", "lib")].kept[Version("1")]] == [new]
    # A target with no requirement at all is open in the same way, and starts nothing either.
    by_python = "lib>=2; python_version < '3.13'"
    assert kept(run([by_python], index), "lib") == ["2", "3"]
    assert kept(run([by_python, "a"], index), "lib") == ["1", "2", "3"]


def test_a_requirement_nothing_meets_does_not_start_a_package_at_its_oldest_release():
    """Review of #37. The versions are only there for the patch releases the marker leaves
    out, and nobody has asked for one of them."""
    index = {
        "lib": {"1": Info(["legacy"]), "2": Info(), "3": Info()},
        "legacy": {"1": Info()},
        "a": {"1": Info(["lib>=2"])},
    }
    for absent in (
        "lib==99; python_full_version == '3.13.2'",
        "lib==99; python_version >= '3.13'",
        "lib==99",
    ):
        walk = run([absent], index)
        assert not kept(walk, "lib") and kept(walk, "legacy") is None
        assert [(str(k), spec) for k, spec, _ in walk.gaps()] == [("pypi/lib", "==99")]
    # Once something does ask, it starts from there, as for any package.
    walk = run(["lib==99; python_full_version == '3.13.2'", "a"], index)
    assert kept(walk, "lib") == ["2", "3"] and kept(walk, "legacy") is None


def test_a_requirement_is_met_on_a_target_that_the_newest_version_has_no_file_for():
    """Review of #37. `lib` 2 is kept for `a` and only Python 3.12 can install it, so what
    `b` finds on 3.13 is a release before. Every one that it accepts is there."""
    old, mid, new = (
        f"lib-{version}-cp{python}-cp{python}-manylinux_2_28_x86_64.whl"
        for version, python in ((0, 313), (1, 313), (2, 312))
    )
    lib = {old: Info(), mid: Info(), new: Info()}
    for unpinned, lowest in (("lib", "0"), ("lib<3", "0"), ("lib!=0", "1")):
        index = {"lib": lib, "a": {"1": Info(["lib>=2"])}, "b": {"1": Info([unpinned])}}
        assert kept(run(["a"], index), "lib") == ["2"]
        walk = run(["a", "b"], index)
        assert kept(walk, "lib")[0] == lowest and not walk.gaps()
    # A pre-release is a version like any other here: the client decides whether it takes one.
    early = {"lib": {"1rc1": Info(), "2": Info()}, "a": {"1": Info(["lib"])}}
    assert kept(run(["a"], early), "lib") == ["1rc1", "2"]
    # A release that has to be compiled is kept for a requirement that accepts it.
    source = {"lib": {"lib-1.tar.gz": Info(), new: Info()}, "a": {"1": Info(["lib>=1"])}}
    assert kept(run(["a"], source), "lib") == ["1", "2"]
    assert kept(run(["a"], source | {"lib": {"lib-1.tar.gz": Info(), "2": Info()}}), "lib") == [
        "1",
        "2",
    ]


def test_a_requirement_brings_all_it_accepts_of_a_named_package_that_the_configuration_allows():
    """Review of #37. `lib` is configured for 3.13 alone, and starts where that line does.
    What asks for `lib` has every version to choose from that the configuration leaves
    open, as which one it takes is not for one requirement to say."""
    by_python = "lib>=2; python_version >= '3.13'"
    lib = {"lib": {str(v): Info() for v in range(4)}}

    def asked(*requirements, **more):
        index = lib | {"client": {"1": Info(list(requirements))}} | more
        walk = run([by_python, "client"], index)
        assert not walk.gaps()
        return kept(walk, "lib")

    assert kept(run([by_python], lib), "lib") == ["2", "3"]  # nothing asks, nothing comes
    assert asked("lib") == asked("lib<3") == ["0", "1", "2", "3"]
    assert asked("lib!=0") == asked("lib>=1") == ["1", "2", "3"]
    # Two that a client has at once: 2 meets the first and 3 the second, and only 1 both.
    assert asked("lib<3", "lib!=2; python_version == '3.12'")[1] == "1"
    assert asked("lib<3", "plugin", plugin={"1": Info(["lib!=2"])})[1] == "1"
    # A release that has to be compiled is one of them.
    assert asked("lib>=1", lib={"lib-1.tar.gz": Info(), "2": Info(), "3": Info()})[0] == "1"
    # Where the configuration speaks for every target, nothing below its limit is to be had.
    everywhere = run(["lib>=2", "client"], lib | {"client": {"1": Info(["lib"])}})
    assert kept(everywhere, "lib") == ["2", "3"] and not everywhere.gaps()


def test_a_python_limit_that_only_the_wheel_gives_is_kept_with_the_file():
    """Review of #37. PyTorch's pages give no Requires-Python. What the wheel says of itself
    is then what the mirror's page says, whatever is read first."""
    index = {
        "lib": {"1": Info(), "2": Info(requires_python=">=3.13")},
        "a": {"1": Info(["lib>=2"])},
    }
    for flip in (False, True):
        (wheel,) = run(["a"], index, flip=flip).projects[Key("pypi", "lib")].kept[Version("2")]
        assert wheel.requires_python == ">=3.13"


def test_minimums_apply_to_packages_that_are_not_named():
    walk = run(
        ["a"],
        {
            "a": {"1": Info(["lib"])},
            "lib": {"1": Info(["relic"]), "2": Info()},
            "relic": {"1": Info()},
        },
        minimums={"Lib": "2"},
    )
    assert kept(walk, "lib") == ["2"] and kept(walk, "relic") is None


def test_named_packages_bring_every_extra_but_dependencies_only_the_ones_asked_for():
    walk = run(
        ["a"],
        {
            "a": {"1": Info(["fast; extra == 'speed'", "lib[x]"], ["speed"])},
            "fast": {"1": Info()},
            "lib": {"1": Info(["wanted; extra == 'x'", "unwanted; extra == 'y'"], ["x", "y"])},
            "wanted": {"1": Info()},
            "unwanted": {"1": Info()},
        },
    )
    assert (
        kept(walk, "fast") == ["1"]
        and kept(walk, "wanted") == ["1"]
        and kept(walk, "unwanted") is None
    )


def test_an_extra_asked_for_later_reopens_requirements_already_seen():
    walk = run(
        ["a"],
        {
            "a": {"1": Info(["lib", "late"])},
            "late": {"1": Info(["later"])},
            "later": {"1": Info(["lib[x]"])},
            "lib": {"1": Info(["wanted; extra == 'x'"], ["x"])},
            "wanted": {"1": Info()},
        },
    )
    assert kept(walk, "wanted") == ["1"]


def test_an_extra_spelled_differently_still_matches():
    walk = run(
        ["a[Fast_Io]"],
        {"a": {"1": Info(["lib; extra == 'fast-io'"], ["fast_io"])}, "lib": {"1": Info()}},
    )
    assert kept(walk, "lib") == ["1"]


@pytest.mark.parametrize("marker", ["extra == 'fast'", "'fast' in extra"])
def test_an_extra_is_followed_however_its_marker_asks_about_it(marker):
    """Issue 32. `'fast' in extra` holds for the extra `fast` as `extra == 'fast'` does."""
    index = {
        "a": {"1": Info(["b"])},
        "c": {"1": Info(["b[fast]"])},
        "b": {"1": Info([f"lib; {marker}"], ["fast", "slow"])},
        "lib": {"1": Info()},
    }
    assert kept(run(["a"], index), "lib") is None
    assert kept(run(["a"], index | {"a": {"1": Info(["b[slow]"])}}), "lib") is None
    assert kept(run(["a"], index | {"a": {"1": Info(["b[fast]"])}}), "lib") == ["1"]
    # asked for later, by another package, when the requirement has been judged once
    assert kept(run(["a", "c"], index), "lib") == ["1"]
    assert kept(run(["a", "c"], index, flip=True), "lib") == ["1"]
    assert kept(run(["b"], index), "lib") == ["1"]  # named, so with every extra it declares


def test_skipped_extras_are_not_followed():
    walk = run(
        ["a"],
        {"a": {"1": Info(["pytest; extra == 'test'"], ["test"])}, "pytest": {"1": Info()}},
        skip_extras=frozenset({"test"}),
    )
    assert kept(walk, "pytest") is None


@pytest.mark.parametrize(
    "marker, wanted",
    [
        ("sys_platform == 'win32'", True),
        ("sys_platform == 'darwin'", False),
        ("platform_machine == 'aarch64'", True),
        ("python_version < '3.12'", False),
        ("python_full_version <= '3.12.2'", True),
        ("python_full_version >= '3.12.5'", True),
        ("implementation_name == 'pypy'", False),
    ],
)
def test_markers_are_judged_against_every_target(marker, wanted):
    targets = build(["3.12"], ["windows-amd64", "ubuntu-24.04-x86_64", "ubuntu-24.04-aarch64"])
    walk = run(["a"], {"a": {"1": Info([f"lib; {marker}"])}, "lib": {"1": Info()}}, targets)
    assert (kept(walk, "lib") is not None) is wanted


def test_source_archive_is_kept_only_when_a_target_has_no_wheel():
    both = {
        "lib-1-cp312-cp312-manylinux_2_28_x86_64.whl": Info(),
        "lib-1.tar.gz": Info(build=["hatchling"]),
    }
    full = both | {"lib-1-cp313-cp313-manylinux_2_28_x86_64.whl": Info()}
    index = {"hatchling": {"1": Info()}}
    partial, complete = run(["lib"], {**index, "lib": both}), run(["lib"], {**index, "lib": full})
    assert kept(partial, "hatchling") == ["1"]
    assert kept(complete, "hatchling") is None
    assert kept(run(["lib"], {**index, "lib": both}, build_tools=False), "hatchling") is None


def test_a_withdrawn_wheel_does_not_stand_in_for_a_source_archive():
    """Issue 30. A client passes a withdrawn wheel over unless its very version is asked
    for, so a target with no other wheel still needs the archive."""
    old, new, archive = (
        "lib-1-cp312-cp312-manylinux_2_28_x86_64.whl",
        "lib-1-cp313-cp313-manylinux_2_28_x86_64.whl",
        "lib-1.tar.gz",
    )

    def chosen(withdrawn, sdists="missing"):
        files = [File(n, f"https://f/{n}", yanked=n in withdrawn) for n in (old, new, archive)]
        found = select(Page("lib", files), LINUX, sdists)
        return [f.filename for f in found[Version("1")]]

    assert chosen([]) == [old, new]
    assert chosen([new]) == [old, new, archive]  # the wheel stays, for whoever pins 1
    assert chosen([old, new]) == [old, new, archive]
    assert chosen([new], "never") == [old, new]
    # A withdrawn archive is read by a pin alone, and that pin has the withdrawn wheel.
    assert chosen([new, archive]) == [old, new]
    assert chosen([archive]) == [old, new]


def test_a_wheel_for_some_patch_releases_leaves_the_source_archive_to_the_others():
    """Review of #37. The wheel is for 3.13.1 to 3.13.3. A client on 3.13.0 or 3.13.4 has
    the archive alone, so it is kept, unless the wheels have every release it is for."""
    middle, plain, built, archive = (
        ">=3.13.1,<3.13.4",
        "lib-1-py3-none-any.whl",
        "lib-1-cp313-cp313-manylinux_2_28_x86_64.whl",
        "lib-1.tar.gz",
    )

    def chosen(bounds, sdists="missing"):
        files = [File(n, f"https://f/{n}", requires_python=b) for n, b in bounds.items()]
        found = select(Page("lib", files), LINUX[1:], sdists)
        return [f.filename for f in found[Version("1")]]

    assert chosen({plain: middle, archive: None}) == [plain, archive]
    assert chosen({plain: middle, archive: ">=3.13"}) == [plain, archive]
    assert chosen({plain: middle, archive: None}, "never") == [plain]
    assert chosen({plain: middle, archive: middle}) == [plain]
    assert chosen({plain: middle, archive: "==3.13.2"}) == [plain]
    assert chosen({plain: ">=3.13", archive: None}) == [plain]
    # Two wheels can have every release between them.
    assert chosen({plain: "<3.13.2", built: ">=3.13.2", archive: None}) == [built, plain]
    assert chosen({plain: "<3.13.2", built: ">=3.13.3", archive: None}) == [built, plain, archive]


def test_names_owned_by_an_index_are_only_ever_served_from_it():
    """This stops pip's --extra-index-url from picking PyPI's torch: PyPI's mirror has none."""
    cu1, cu2 = (
        Upstream(n, f"https://{n}/", ("torch>=2",), frozenset({"torch", "triton"}))
        for n in ("cu1", "cu2")
    )
    pt = {
        "torch": {"torch-2-py3-none-any.whl": Info(["triton==1", "numpy"])},
        "triton": {"1": Info()},
        "numpy": {"9": Info()},
    }
    walk = run(
        ["trainer"],
        {
            "pypi": {
                "trainer": {"1": Info(["torch"])},
                "numpy": {"1": Info()},
                "torch": {"3": Info()},
            },
            "cu1": pt,
            "cu2": pt,
        },
        extra_upstreams=(cu1, cu2),
    )
    assert {str(k) for k, p in walk.projects.items() if p.kept} == {
        "pypi/trainer",
        "pypi/numpy",
        "cu1/torch",
        "cu2/torch",
        "cu1/triton",
        "cu2/triton",
    }


def test_naming_an_owned_package_under_the_wrong_index_is_an_error():
    with pytest.raises(ValueError, match="torch is listed under pypi"):
        run(
            ["torch"],
            {"pypi": {}},
            extra_upstreams=(Upstream("cu1", "https://c/", (), frozenset({"torch"})),),
        )


def test_missing_projects_and_unparsable_requirements_are_reported_not_fatal():
    walk = run(
        ["a"], {"a": {"1": Info(["requestes>=0.0.1", "lib (>=1.0", "ok"])}, "ok": {"1": Info()}}
    )
    assert [str(k) for k, *_ in walk.gaps()] == ["pypi/requestes"]
    assert [d.kind for d in walk.doubts()] == ["unparsed"] and kept(walk, "ok") == ["1"]


def test_circular_dependencies_end():
    walk = run(["a"], {"a": {"1": Info(["b"])}, "b": {"1": Info(["a", "b[x]"])}})
    assert kept(walk, "a") == ["1"] and kept(walk, "b") == ["1"]


@pytest.mark.parametrize(
    "name, platforms",
    [
        (
            "x-1-py3-none-any.whl",
            {"windows-amd64", "ubuntu-24.04-x86_64", "debian-13-x86_64", "ubuntu-24.04-aarch64"},
        ),
        ("x-1-cp38-abi3-win_amd64.whl", {"windows-amd64"}),
        ("x-1-cp313-cp313-manylinux_2_41_x86_64.whl", {"debian-13-x86_64"}),
        (
            "x-1-cp313-cp313-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            {"ubuntu-24.04-aarch64"},
        ),
        ("x-1-cp313-cp313t-manylinux_2_28_x86_64.whl", set()),
        ("x-1-cp313-cp313-macosx_11_0_arm64.whl", set()),
        ("x-1-cp312-cp312-win_amd64.whl", set()),
        ("x-1-cp313-cp313-musllinux_1_2_x86_64.whl", set()),
        ("x-1-1-cp313-cp313-win_amd64.whl", {"windows-amd64"}),
    ],
)
def test_wheels_are_matched_by_exact_tags(name, platforms):
    targets = build(
        ["3.13"],
        ["windows-amd64", "debian-13-x86_64", "ubuntu-24.04-x86_64", "ubuntu-24.04-aarch64"],
    )
    assert {t.platform.name for t in fits(File(name, ""), targets)} == platforms


def test_files_for_retired_pythons_are_left_out():
    assert not fits(File("x-1-py3-none-any.whl", "", requires_python="<3.11"), LINUX)
    assert fits(File("x-1-py3-none-any.whl", "", requires_python=">=3.13.4"), LINUX)
    assert fits(File("x-1-py3-none-any.whl", "", requires_python="not a version"), LINUX)


def test_a_file_that_only_some_patch_releases_of_a_python_can_install_is_one_it_can():
    """Review of #37. Neither 3.13.0 nor the last 3.13 meets the bound, and 3.13.2 does."""
    old, new = LINUX
    middle = File("x-1-py3-none-any.whl", "", requires_python=">=3.13.1,<3.13.4")
    assert fits(middle, LINUX) == {new}
    assert fits(File("x-1.tar.gz", "", requires_python="==3.12.7"), LINUX) == {old}
    assert not fits(File("x-1-py3-none-any.whl", "", requires_python=">=3.12,<3.12.0"), LINUX)


def test_platforms_have_names_uv_knows():
    names = [
        t.platform.uv_name
        for t in build(["3.13"], ["windows-amd64", "ubuntu-24.04-aarch64", "ubuntu-26.10-x86_64"])
    ]
    assert names == ["x86_64-pc-windows-msvc", "aarch64-manylinux_2_39", "x86_64-manylinux_2_40"]


def test_a_wheel_for_a_glibc_uv_cannot_name_is_renamed_only_where_the_platform_installs_it():
    debian, older, newest = (
        Platform.parse(name)
        for name in ("debian-13-x86_64", "ubuntu-24.04-x86_64", "ubuntu-26.04-x86_64")
    )
    for_241 = "uhd-4.11.0.0+3-cp313-cp313-manylinux_2_41_x86_64.whl"
    as_240 = "uhd-4.11.0.0+3-cp313-cp313-manylinux_2_40_x86_64.whl"
    for_242 = "uhd-4.9.0.1+1-cp313-cp313-manylinux_2_42_x86_64.whl"
    assert debian.uv_filename(for_241) == as_240 == newest.uv_filename(for_241)
    assert debian.uv_filename(for_242) == for_242  # glibc 2.41 cannot install it, so uv must not
    assert newest.uv_filename(for_242) == "uhd-4.9.0.1+1-cp313-cp313-manylinux_2_40_x86_64.whl"
    assert older.uv_filename(for_241) == for_241  # uv can be asked about glibc 2.39 as it is
    assert Platform.parse("windows-amd64").uv_filename(for_241) == for_241
    # another architecture, a glibc uv can name, and a source archive are left alone
    for name in (
        "uhd-4.11.0.0+3-cp313-cp313-manylinux_2_41_aarch64.whl",
        "numpy-2.4.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "manylinux_2_41_x86_64-1.0.tar.gz",
    ):
        assert newest.uv_filename(name) == name
    both = "x-1-cp313-cp313-manylinux_2_41_x86_64.manylinux_2_42_x86_64.whl"
    assert debian.uv_filename(both) == (
        "x-1-cp313-cp313-manylinux_2_40_x86_64.manylinux_2_42_x86_64.whl"
    )
    assert newest.uv_filename(both) == "x-1-cp313-cp313-manylinux_2_40_x86_64.whl"


def test_a_target_looks_for_its_own_kind_of_python_first_and_then_the_newest_glibc_it_has():
    target = Target("3.13", Platform.parse("ubuntu-26.04-x86_64"))  # glibc 2.43

    def place(tag):
        (found,) = parse_tag(tag)
        return target.order.get(found)

    own = [place(f"cp313-cp313-manylinux_2_{minor}_x86_64") for minor in (43, 42, 41, 28)]
    assert own == sorted(own) and own[0] == 0
    assert place("cp313-cp313-manylinux_2_28_x86_64") < place("cp39-abi3-manylinux_2_43_x86_64")
    assert place("cp39-abi3-manylinux_2_28_x86_64") < place("py3-none-manylinux_2_43_x86_64")
    assert place("py3-none-manylinux_2_28_x86_64") < place("py3-none-any")
    assert place("cp313-cp313-manylinux_2_44_x86_64") is None  # newer than the system has
    assert place("cp312-cp312-manylinux_2_28_x86_64") is None
    assert target.tags == frozenset(target.order)


def test_an_older_name_for_a_glibc_comes_right_after_the_newer_name_for_the_same_one():
    """manylinux2014 is glibc 2.17, manylinux2010 is 2.12 and manylinux1 is 2.5. A client
    takes a manylinux2014 wheel before one for glibc 2.16 or 2.12."""
    target = Target("3.13", Platform.parse("debian-13-x86_64"))

    def place(platform):
        (found,) = parse_tag(f"cp313-cp313-{platform}_x86_64")
        return target.order[found]

    names = ["manylinux_2_18", "manylinux_2_17", "manylinux2014", "manylinux_2_16"]
    names += ["manylinux_2_12", "manylinux2010", "manylinux_2_11"]
    names += ["manylinux_2_5", "manylinux1", "linux"]
    assert sorted(names, key=place) == names
    arm = Platform.parse("ubuntu-24.04-aarch64").tags
    assert arm.index("manylinux2014_aarch64") == arm.index("manylinux_2_17_aarch64") + 1
    assert "manylinux2010_aarch64" not in arm and "manylinux1_aarch64" not in arm


def test_supported_pythons_follow_the_calendar():
    assert supported(date(2026, 12, 24)) == ["3.11", "3.12", "3.13", "3.14", "3.15"]
    assert supported(date(2027, 11, 1)) == ["3.12", "3.13", "3.14", "3.15"]
    assert [t.python for t in build("supported", ["windows-amd64"], date(2026, 10, 1))] == [
        "3.11",
        "3.12",
        "3.13",
        "3.14",
    ]
    with pytest.raises(ValueError, match="supported"):
        build("3.13", ["windows-amd64"])


@pytest.mark.parametrize(
    ("specifier", "version", "taken"),
    [
        ("===1.0", "1.0", True),  # pip and uv
        ("===1.0.0", "1.0", True),  # uv alone: the same version, spelled another way
        ("===1", "1.0", True),
        ("===v1.0", "1.0", True),
        ("===1.0+CU1", "1.0+cu1", True),
        ("===1.0-rc.1", "1.0rc1", True),
        ("===1.0", "1.0+cu1", False),  # neither: `===` is no `==`
        ("===1.0", "1.0.post0", False),
        ("===1.0", "1.1", False),
        ("===foobar", "1.0", False),
        ("===1.0.0,>=0.5", "1.0", True),  # every part has to hold
        ("===1.0.0,>=2", "1.0", False),
        ("===1.0.0,!=1.0", "1.0", False),
        ("==1.0.0", "1.0", True),
        ("==1.0", "1.0+cu1", True),
        (">=1,<2", "1.5", True),
        (">=1,<2", "2.0", False),
        (">=1", "2.0rc1", True),
        ("", "0.1.dev1", True),
    ],
)
def test_a_version_either_client_would_take_is_one_the_specifier_accepts(specifier, version, taken):
    assert accepts(SpecifierSet(specifier), Version(version)) == taken
