# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Which machines the mirror must serve: Python versions crossed with platforms."""

import re
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from typing import Self

from packaging.tags import Tag, compatible_tags, cpython_tags

# name -> (architecture, glibc version). Windows has no glibc.
PRESETS = {
    "windows-amd64": ("win_amd64", None),
    "debian-13-x86_64": ("x86_64", (2, 41)),
    "ubuntu-24.04-x86_64": ("x86_64", (2, 39)),
    "ubuntu-24.04-aarch64": ("aarch64", (2, 39)),
    "ubuntu-26.04-x86_64": ("x86_64", (2, 43)),
    "ubuntu-26.10-x86_64": ("x86_64", (2, 44)),
    "ubuntu-26.04-aarch64": ("aarch64", (2, 43)),
}
# First release and scheduled end of life, as of December 2026.
# From https://devguide.python.org/versions/
# A version joins this table once it is released: before that it has no wheels, and every package
# would look as if it had to be built from source.
PYTHONS = {
    "3.11": (date(2022, 10, 24), date(2027, 10, 31)),
    "3.12": (date(2023, 10, 2), date(2028, 10, 31)),
    "3.13": (date(2024, 10, 7), date(2029, 10, 31)),
    "3.14": (date(2025, 10, 7), date(2030, 10, 31)),
    "3.15": (date(2026, 10, 9), date(2031, 10, 31)),
}
# The older name for a glibc 2 release, by its minor version, and which of those names each
# architecture has.
LEGACY = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
NAMED = {"x86_64": {17, 12, 5}, "aarch64": {17}}
# The newest glibc that uv has a platform name for, as of uv 0.14. Raise it when uv adds one.
UV_GLIBC = (2, 40)
MANYLINUX = re.compile(r"manylinux_(\d+)_(\d+)_(\w+)")
# A version with a patch number, as a marker writes it for `python_full_version`. And a
# version with or without one: 3.13 is 3.13.0, so `> "3.13"` is a bound at the first release.
PATCH = re.compile(r"(?<![\d.])(\d+)\.(\d+)\.(\d+)")
BOUND = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?:\.(\d+))?")
# `in` looks for one side in the other as text, so "3.13.1" is in "3.13.10".
WITHIN = re.compile(
    r"(?:python_full|implementation)_version\s+(?:not\s+)?in\b"
    r"|\bin\s+(?:python_full|implementation)_version\b"
)
LAST = 99  # stands for a late patch release of a Python: later than any that has been made


@dataclass(frozen=True)
class Platform:
    name: str
    arch: str
    glibc: tuple[int, int] | None

    @classmethod
    def parse(cls, name: str) -> Self:
        if name in PRESETS:
            return cls(name, *PRESETS[name])
        if m := re.fullmatch(r"manylinux_(\d+)_(\d+)_(x86_64|aarch64)", name):
            return cls(name, m[3], (int(m[1]), int(m[2])))
        raise ValueError(
            f"unknown platform {name!r}. Use one of {', '.join(PRESETS)}, or manylinux_2_39_x86_64"
        )

    @cached_property
    def tags(self) -> list[str]:
        if self.glibc is None:
            return [self.arch]
        major, minor = self.glibc
        out = []
        for m in range(minor, 4, -1):
            out.append(f"manylinux_{major}_{m}_{self.arch}")
            if m in NAMED[self.arch]:  # right after the newer name for the same glibc
                out.append(f"{LEGACY[m]}_{self.arch}")
        return [*out, f"linux_{self.arch}"]

    @property
    def uv_name(self) -> str:
        if self.glibc is None:
            return "x86_64-pc-windows-msvc"
        # A newer system is asked for as the newest one uv can name. By itself that is stricter,
        # never more lenient, and `uv_filename` makes up the difference.
        major, minor = min(self.glibc, UV_GLIBC)
        return f"{self.arch}-manylinux_{major}_{minor}"

    def uv_filename(self, filename: str, below: bool = False) -> str:
        """A name under which uv, asked as `uv_name`, takes a wheel exactly when this platform does.

        Asked as glibc 2.40, uv refuses a wheel built for 2.41, which a system with 2.41
        installs. Such a wheel gets the tag of 2.40 here. A wheel built for a glibc newer than
        this platform's keeps its name, so uv still refuses it, as the platform would.

        With `below` the wheel gets the tag of 2.39 in place of every tag above that, for a
        wheel that uv has to take and must not prefer to one named as for 2.40.
        """
        if self.glibc is None or self.glibc <= UV_GLIBC or not filename.endswith(".whl"):
            return filename
        named = (UV_GLIBC[0], UV_GLIBC[1] - 1) if below else UV_GLIBC
        stem, _, platform = filename.removesuffix(".whl").rpartition("-")
        tags = []
        for tag in platform.split("."):
            m = MANYLINUX.fullmatch(tag)
            if m and m[3] == self.arch and named < (int(m[1]), int(m[2])) <= self.glibc:
                tag = f"manylinux_{named[0]}_{named[1]}_{self.arch}"
            tags.append(tag)
        return f"{stem}-{'.'.join(dict.fromkeys(tags))}.whl"


@dataclass(frozen=True)
class Target:
    python: str
    platform: Platform

    @cached_property
    def order(self) -> dict[Tag, int]:
        """Every tag this target installs, with its place in a client's order: 0 is tried first.

        Of the wheels of one release a client installs the one whose best tag comes first
        here. The kind of Python decides before the platform does, and among platforms the
        newest glibc the system has comes first.
        """
        version = tuple(int(p) for p in self.python.split("."))
        interpreter = "cp" + "".join(map(str, version))
        found = [
            *cpython_tags(version, abis=[interpreter], platforms=self.platform.tags),
            *compatible_tags(version, interpreter=interpreter, platforms=self.platform.tags),
        ]
        return {tag: place for place, tag in reversed(list(enumerate(found)))}

    @cached_property
    def tags(self) -> frozenset[Tag]:
        return frozenset(self.order)

    @cached_property
    def _environment(self) -> dict[str, str]:
        windows = self.platform.glibc is None
        return {
            "python_version": self.python,
            "implementation_name": "cpython",
            "platform_python_implementation": "CPython",
            "os_name": "nt" if windows else "posix",
            "sys_platform": "win32" if windows else "linux",
            "platform_system": "Windows" if windows else "Linux",
            "platform_machine": "AMD64" if windows else self.platform.arch,
            # Not known, as a target does not name them. No marker is left to compare them
            # with this: `systems` settles every such comparison first.
            "platform_release": "",
            "platform_version": "",
        }

    def environment(self, patch: int) -> dict[str, str]:
        """The marker environment of a client on one patch release of this Python."""
        full = f"{self.python}.{patch}"
        return {**self._environment, "python_full_version": full, "implementation_version": full}

    @cached_property
    def environments(self) -> list[dict[str, str]]:
        """Marker environments. The first and a late patch release are both tried, because some
        markers compare python_full_version and a client may run either. For a marker that
        names a patch release these two are not enough: see `patches`."""
        return [self.environment(p) for p in (0, LAST)]

    def patches(self, marker: str) -> tuple[int, ...]:
        """The patch releases of this Python that between them give every answer a marker has.

        A client may run any patch release, and a marker that compares python_full_version
        can hold for some and not for others. Its answer can only change at a patch release
        that it names, so it is tried on each of those, on the one before and on the one
        after, as well as on the first and on a late one. `>= "3.13.1" and < "3.13.4"` is
        then found to hold for 3.13.1 to 3.13.3, where the first and a late release would
        both say no.

        A version written without a patch number names the first release, as 3.13 is
        3.13.0. So `> "3.13"` is tried on 3.13.1 as `> "3.13.0"` is, and whoever goes by
        the first release a marker holds for finds 3.13.1 for both.

        That is so for a marker that compares versions. One written with `in` looks for
        the release in a text, and `in "3.13.10"` holds for 3.13.1 as well, which is not
        beside a release it names. Such a marker is tried on every patch release.
        """
        if WITHIN.search(marker):
            return tuple(range(LAST + 1))
        named = {int(z or 0) for x, y, z in BOUND.findall(marker) if f"{x}.{y}" == self.python}
        around = {patch + step for patch in named for step in (-1, 0, 1)}
        return tuple(sorted(patch for patch in {0, LAST, *around} if patch >= 0))

    def __str__(self) -> str:
        return f"python {self.python} on {self.platform.name}"


def supported(today: date) -> list[str]:
    """Python versions that are released and not yet at end of life."""
    return [v for v, (first, last) in PYTHONS.items() if first <= today <= last]


def build(
    pythons: list[str] | str, platforms: list[str], today: date | None = None
) -> list[Target]:
    if pythons == "supported":
        pythons = supported(today or date.today())
    elif isinstance(pythons, str) or not all(re.fullmatch(r"3\.\d+", v) for v in pythons):
        raise ValueError('python must be "supported" or a list such as ["3.12", "3.13"]')
    return [Target(py, Platform.parse(p)) for p in platforms for py in pythons]
