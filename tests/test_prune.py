# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""What prune takes for a file that no target can install. It removes files, so it must err
towards keeping them."""

from castorwheel.prune import installable
from castorwheel.targets import build

TARGETS = build(["3.13"], ["ubuntu-24.04-x86_64"])


def entry(filename, python=None):
    return {"filename": filename} | ({"requires-python": python} if python else {})


def test_a_wheel_is_judged_by_its_tags_and_by_what_python_it_requires():
    assert installable(entry("a-1-py3-none-any.whl"), TARGETS)
    assert installable(entry("a-1-cp313-cp313-manylinux_2_28_x86_64.whl"), TARGETS)
    assert installable(entry("a-1-cp312-abi3-manylinux_2_28_x86_64.whl"), TARGETS)
    assert not installable(entry("a-1-cp312-cp312-manylinux_2_28_x86_64.whl"), TARGETS)
    assert not installable(entry("a-1-cp313-cp313-win_amd64.whl"), TARGETS)
    assert not installable(entry("a-1-py3-none-any.whl", "<3.13"), TARGETS)
    assert installable(entry("a-1.tar.gz", ">=3.9"), TARGETS)
    assert not installable(entry("a-1.tar.gz", "<3.13"), TARGETS)


def test_a_file_stays_when_any_patch_release_of_a_target_could_install_it():
    # 3.13.0 and 3.13.99 are both shut out here, and 3.13.1 to 3.13.4 are not
    assert installable(entry("a-1-py3-none-any.whl", ">=3.12,!=3.13.0,<3.13.5"), TARGETS)
    assert installable(entry("a-1.tar.gz", ">=3.13.2,<3.13.40"), TARGETS)
    assert installable(entry("a-1-py3-none-any.whl", "==3.13.7"), TARGETS)
    assert not installable(entry("a-1-py3-none-any.whl", ">=3.12,<3.13.0"), TARGETS)


def test_what_cannot_be_read_is_no_ground_for_removing_a_file():
    assert installable(entry("a-1-py3-none-any.whl", "not a bound"), TARGETS)
    assert installable(entry("not a wheel name.whl"), TARGETS)
    assert installable(entry("a-1-py3-none-any.whl", ""), TARGETS)
