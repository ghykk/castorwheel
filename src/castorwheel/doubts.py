# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""What a sync could not be sure of when it worked out what a package needs.

A dependency that is missed leaves no trace in the mirror by itself: a client is only seen
to choose an older version, or to fail, once it is on the other side. So wherever the rules
have to assume something, that is kept as a `Doubt`. A doubt is a report and nothing more.
It never keeps a sync from publishing, nor changes an exit status.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from packaging.version import Version

# Each kind of doubt with its heading, in the order they are shown: what most likely left
# something out comes first. With the last two, nothing is left out: the dependency is mirrored.
KINDS = {
    "unreadable": "Files whose dependencies could not be read",
    "hidden": "Source-only releases whose build script names dependencies that were not found",
    "unparsed": "Dependencies written in a form that cannot be parsed",
    "address": "Dependencies at an address of their own, which is not mirrored",
    "extra": "Extras asked for that no mirrored version has",
    "build": "Source archives that may need more to be built than they declare",
    "conditional": "Source-only releases whose build script looks at the system, "
    "and may need more on another one",
    "undeclared": "Source-only releases that may need more than they declare",
    "undecided": "Dependencies mirrored though their condition cannot be worked out",
    "system": "Dependencies mirrored because some release of the system may need them",
}

# What a build backend asks for by itself where the machine has none of its own, which no
# archive declares: read from meson-python 0.22, scikit-build-core 1.2 and maturin 1.17.
BACKENDS = {
    "mesonpy": ("ninja", "patchelf"),
    "scikit_build_core": ("cmake", "ninja"),
    "maturin": ("puccinialin",),
}
# The kinds that go by a source archive's build script, which a wheel settles.
OF_SCRIPT = frozenset({"hidden", "conditional", "undeclared"})
LINUX_ONLY = frozenset({"patchelf"})

_NOTHING = r"""(?:\[\s*\]|\(\s*\)|\{\s*\}|None\b|["']{2})"""
_NAMES = re.compile(rf"\b(?:install_requires|extras_require)\b(?![\"']?\s*[=:]\s*{_NOTHING})")
_SETUP = re.compile(rf"\bsetup_requires\b(?![\"']?\s*[=:]\s*{_NOTHING})")
_SYSTEM = re.compile(
    r"\bsys\.(?:platform|version|version_info|implementation)\b|\bos\.name\b"
    r"|\bplatform\.(?:system|machine|release|version|python_\w+)\b"
)


@dataclass(frozen=True, order=True)
class Doubt:
    project: str
    kind: str  # one of KINDS
    detail: str
    versions: tuple[str, ...] = ()  # the mirrored versions it is about, oldest first

    def __str__(self) -> str:
        about = ", ".join(self.versions)
        if len(self.versions) > 4:
            about = f"{self.versions[0]} to {self.versions[-1]} ({len(self.versions)} versions)"
        return f"{self.project}{' ' if about else ''}{about}: {self.detail}"

    def entry(self) -> dict[str, Any]:
        """As it stands in `uncertain.json` and in `plan --json`."""
        return {
            "project": self.project,
            "kind": self.kind,
            "detail": self.detail,
            "versions": list(self.versions),
        }


class BadRecord(ValueError):
    """An `uncertain.json` that cannot be read. The message names it."""


def dump(doubts: Iterable[Doubt]) -> bytes:
    """`uncertain.json`, with the same bytes for the same doubts."""
    return json.dumps([d.entry() for d in doubts], indent=1, sort_keys=True).encode() + b"\n"


def load(data: bytes) -> list[Doubt]:
    """What `dump` wrote. Raises ValueError, KeyError or TypeError for anything else."""
    entries, out = json.loads(data), []
    if not isinstance(entries, list):
        raise TypeError("not a list")
    for e in entries:
        project, kind, detail, versions = e["project"], e["kind"], e["detail"], e["versions"]
        if not isinstance(versions, list) or kind not in KINDS:
            raise TypeError("not an uncertain dependency")
        if not all(isinstance(text, str) for text in (project, detail, *versions)):
            raise TypeError("not text")
        for text in versions:
            Version(text)
        out.append(Doubt(project, kind, detail, tuple(versions)))
    return out


def of_script(script: str, *, complete: bool, static: bool) -> dict[str, str]:
    """The doubts that the build script of a source archive raises, by kind.

    `script` is its setup.py and setup.cfg. They are only looked through for words, and
    never run, so this finds signs and proves nothing. `complete` is whether the archive
    states dependencies at all, and `static` whether a build must keep to them.
    """
    found = {}
    names = _NAMES.search(script)
    if not complete:
        if names:
            found["hidden"] = f"{names[0]} is in the build script, and nothing states its value"
        else:
            found["undeclared"] = "states no dependencies, and only a build can tell"
    elif not static and names and _SYSTEM.search(script):
        found["conditional"] = "its dependencies are as found on the machine that packed it"
    if _SETUP.search(script):
        found["build"] = "setup_requires in the build script is only read by a build"
    return found
