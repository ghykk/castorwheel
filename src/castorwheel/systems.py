# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""Markers that ask about the release or the version of a client's operating system.

A target names a platform and not which release of it a client runs, so `platform_release`
and `platform_version` have no value to put into a marker. Whether a marker that compares
them holds is open, and is worked out from the comparisons themselves: `possible` for one
marker alone, and `systems` for several that have to be judged together.
"""

import re
from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache
from itertools import product

from packaging.markers import InvalidMarker, Marker, UndefinedComparison
from packaging.specifiers import InvalidSpecifier
from packaging.version import InvalidVersion, Version

_NAME = r"(?:platform_release|platform_version)"
_TEXT = r"""(?:"[^"]*"|'[^']*')"""
_OP = r"(?:===|~=|==|!=|<=|>=|<|>|not\s+in\b|in\b)"
COMPARISON = re.compile(
    rf"(?P<name>\b{_NAME})\s*(?P<op>{_OP})\s*(?P<text>{_TEXT})"
    rf"|(?P<text2>{_TEXT})\s*(?P<op2>{_OP})\s*(?P<name2>{_NAME}\b)"
)
# What a comparison is replaced with once its answer is settled.
_ANSWER = {True: 'python_version >= "0"', False: 'python_version < "0"'}
_TURNED = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}

# The first and the last of what comes before and after a release, for `_around`.
MARKS = ("", ".dev0", "rc99", ".post0", ".post99")
# A value that is no version, as of most Linux kernels. No comparison with a version holds.
NO_VERSION = "0-generic"
# The local part of a version, which `==` and `<=` pass over.
LOCAL = "+local"

Answers = Mapping[str, bool]  # comparison, as the marker has it -> whether it holds


def possible(marker: Marker) -> Marker:
    """The marker with each comparison of the system's release or version taken to hold.

    What is left asks only what a target can answer, and holds wherever some client of the
    target can meet the marker. Markers have no "not" around a comparison, so a comparison
    that holds never makes a marker fail that would hold without it.
    """
    return _settle(str(marker), None) or marker


def settled(marker: Marker, answers: Answers) -> Marker:
    """The marker on a client for which these comparisons have these answers."""
    if not answers:
        return marker
    return _settle(str(marker), tuple(sorted(answers.items()))) or marker


@lru_cache(None)
def _settle(marker: str, answers: tuple[tuple[str, bool], ...] | None) -> Marker | None:
    known = None if answers is None else dict(answers)
    text = COMPARISON.sub(lambda m: _ANSWER[known is None or known.get(m[0], True)], marker)
    try:
        return Marker(text) if text != marker else None
    except InvalidMarker:  # a text with both kinds of quotes in it does not survive `str`
        return None


def systems(markers: Iterable[Marker | None]) -> list[Answers]:
    """The kinds of system that these markers tell apart, each as the answers it gives.

    Each comparison could be answered yes or no by itself, but not in every combination:
    no client has release 10 and release 11, or one that is above 11 and below 10. Were
    such a combination given, `lib==1; platform_release == "10"` and `lib==2;
    platform_release == "11"` would be held together, and a conflict reported that no
    client meets. One kind, with no answers, when no marker asks about the system.
    """
    found: dict[str, dict[str, tuple[str, str]]] = {}
    for marker in markers:
        for m in COMPARISON.finditer(str(marker or "")):
            if m["name"]:
                name, op, text = m["name"], m["op"], m["text"]
            else:
                name, op, text = m["name2"], m["op2"], m["text2"]
                # `"23." in platform_release` looks for a text in the release, and
                # `platform_release in "10 11"` for the release in a text.
                op = _TURNED.get(op, f"{op} it" if op.endswith("in") else op)
            found.setdefault(name, {})[m[0]] = " ".join(op.split()), text[1:-1]
    kinds = [list(_kinds(name, comparisons)) for name, comparisons in found.items()]
    return [{k: v for part in parts for k, v in part.items()} for parts in product(*kinds)]


def _kinds(name: str, comparisons: Mapping[str, tuple[str, str]]) -> Iterator[Answers]:
    """The combinations of answers that one value, such as the release, can give.

    Found by trying values: every one that is named, and others from between and around the
    versions that are. What a comparison says of a value is left to `packaging`, whose rules
    are many: `< "11"` is no for 11rc1, and `=== "10"` is no for 10.0.

    A client can also have a value that holds more than a version, as `5.15.90-microsoft`
    does, or 5.15+microsoft, which is still the version 5.15 is. So a text that is asked for
    can be in such a value or not. And a comparison that none of the values tell apart can
    be answered either way.
    """
    markers = {written: Marker(written) for written in comparisons}
    named = {
        spelling: None
        for op, text in comparisons.values()
        if op in ("==", "===", "!=") and not text.endswith(".*")
        for spelling in _spellings(text)
    }
    values = [*named, *(value for _, text in comparisons.values() for value in _around(text))]
    # A value that is in some text is a piece of it, so those can all be tried too.
    for op, text in comparisons.values():
        if op.removeprefix("not ") == "in":
            named.update(dict.fromkeys(_pieces(text)))
    longer = [value + LOCAL for value in values if _version(value + LOCAL)]
    longer += [value for value in values if value not in named and not _version(value)]
    longer.append(NO_VERSION)

    def answers(value: str) -> dict[str, bool]:
        return {written: _holds(marker, name, value) for written, marker in markers.items()}

    tried = {value: answers(value) for value in (*named, *values, *longer)}
    texts: dict[str, list[tuple[str, bool]]] = {}
    apart = []
    for written, (op, text) in comparisons.items():
        if op.endswith(" it"):
            texts.setdefault(text, []).append((written, not op.startswith("not")))
        elif len({found[written] for found in tried.values()}) == 1:
            apart.append(written)
    kinds = [
        found | dict(zip(apart, free, strict=True))
        for value, found in tried.items()
        for free in (
            [()] if value in named or not apart else product((True, False), repeat=len(apart))
        )
    ]
    for value in dict.fromkeys(longer):
        for held in _texts_in(value, list(texts)):
            more = {
                written: (text in held) is plain
                for text, asked in texts.items()
                for written, plain in asked
            }
            for free in product((True, False), repeat=len(apart)):
                kinds.append(tried[value] | dict(zip(apart, free, strict=True)) | more)
    yield from {tuple(kind.values()): kind for kind in kinds}.values()


def _texts_in(value: str, texts: list[str]) -> Iterator[set[str]]:
    """The texts that can be together in a value that starts like this one."""
    start = value.removesuffix(LOCAL)
    fixed = {text for text in texts if text in start}
    may = [text for text in texts if text not in fixed]
    if start != value:  # a version, where the local part has only letters, digits, `-_.`
        may = [text for text in may if _version(f"0+x{text.removeprefix('+')}x")]
    for choice in product((True, False), repeat=len(may)):
        held = fixed.union(text for text, yes in zip(may, choice, strict=True) if yes)
        # What holds `microsoft-standard` holds `microsoft` too.
        if not any(text in other for text in may if text not in held for other in held):
            yield held


def _holds(marker: Marker, name: str, value: str) -> bool:
    try:
        return marker.evaluate({name: value})
    except (InvalidVersion, InvalidSpecifier, UndefinedComparison):
        return False  # a value or a text that this comparison is not made for


def _pieces(text: str) -> list[str]:
    """What is in a text: all of it for a short one, and the words of a long one."""
    if len(text) > 40:
        return [text, *re.split(r"[\s,;|]+", text)]
    pieces = [text[i:j] for i in range(len(text)) for j in range(i + 1, len(text) + 1)]
    return [piece for piece in pieces if piece == piece.strip()]  # no value has space around it


def _spellings(text: str) -> list[str]:
    """A value that is named, and others that `==` takes for the same version."""
    version = _version(text)
    if version is None:  # only ever equal to itself
        return [text]
    others = (re.sub(r"(\.0+)+$", "", text), f"{text}.0", f"{text}.0.0")
    return [text, *(value for value in others if _version(value) == version)]


def _around(text: str) -> list[str]:
    """Values beside the one in a comparison, on every side of it that some rule knows."""
    version = _version(text.removesuffix(".*"))
    if version is None:
        return ["0", text, f"{text}~", text[:-1]]
    release = ".".join(map(str, version.release))
    # The next release at each place: 10.2.5 has 10.2.6, 10.3 and 11 after it.
    after = [
        ".".join(map(str, (*version.release[:i], version.release[i] + 1)))
        for i in range(len(version.release))
    ]
    ends = [release, *after]
    beside = [f"{end}{mark}" for end in ends for mark in MARKS]
    # And the next one at the last place: 10rc1 has 10rc2, which is before 10rc3.
    following = re.sub(r"\d+$", lambda m: str(int(m[0]) + 1), version.public)
    beside += [f"{v}{mark}" for v in (version.public, following) for mark in ("", ".dev0")]
    # 10.0 is the version 10 is, and is not in the text `10 11`.
    found = ["0", "0.0.0.0.1", f"{release}.0", f"{release}.0.0.0.1", *beside, "999999999"]
    return [value for value in found if _version(value) is not None]


def _version(text: str) -> Version | None:
    try:
        return Version(text)
    except InvalidVersion:
        return None
