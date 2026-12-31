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

from packaging.markers import InvalidMarker, Marker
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

Order = tuple[int, Version | str]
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
    kinds = [list(_kinds(comparisons)) for comparisons in found.values()]
    return [{k: v for part in parts for k, v in part.items()} for parts in product(*kinds)]


def _kinds(comparisons: Mapping[str, tuple[str, str]]) -> Iterator[Answers]:
    """The combinations of answers that one value, such as the release, can give."""
    named = {
        spelling: _order(spelling)
        for op, text in comparisons.values()
        if op in ("==", "===", "!=") and not text.endswith(".*")
        for spelling in _spellings(text)
    }
    ends = {_order(text) for op, text in comparisons.values() if op in _TURNED}
    for op, text in comparisons.values():
        ends.update(_range(op, text) or ())
    bounds = sorted(ends)
    # Those that go neither by one value nor by order can be answered either way.
    free = sorted({p for op, text in comparisons.values() if (p := _plain(op, text)) is not None})
    seen = set()

    def kind(at: float, value: str | None, holding: Mapping[tuple[str, str], bool]) -> Answers:
        out = {}
        for written, (op, text) in comparisons.items():
            if (between := _range(op, text)) is not None:
                first, end = map(bounds.index, between)
                out[written] = (first <= at < end) is (op != "!=")
            elif (plain := _plain(op, text)) is not None:
                answer = holding[plain] if value is None else _holds(plain, value)
                out[written] = answer is not (op.startswith("not") or op == "!=")
            elif op in _TURNED:
                there = bounds.index(_order(text))
                out[written] = {
                    "<": at < there,
                    "<=": at <= there,
                    ">": at > there,
                    ">=": at >= there,
                }[op]
            elif op == "===":
                out[written] = value == text
            else:
                out[written] = (value is not None and _order(value) == _order(text)) is (op != "!=")
        return out

    def places() -> Iterator[tuple[float, str | None]]:
        for text, order in named.items():  # a client with the very value that is named
            below = sum(bound < order for bound in bounds)
            yield below if order in bounds else below - 0.5, text
        for i in range(len(bounds) + 1):  # and one with any other: beside a bound, or at it
            yield i - 0.5, None
            if i < len(bounds) and bounds[i] not in named.values():
                yield i, None

    for at, value in places():
        choices = product((True, False), repeat=len(free)) if value is None else [()]
        for choice in choices:
            answers = kind(at, value, dict(zip(free, choice, strict=False)))
            if (same := tuple(answers.values())) not in seen:
                seen.add(same)
                yield answers


def _spellings(text: str) -> list[str]:
    """A value that is named, and others that `==` takes for the same version.

    `===` goes by the text and tells them apart: 10 is `== "10.0"` and not `=== "10.0"`.
    """
    if _order(text)[0]:  # no version, so only ever equal to itself
        return [text]
    return list(dict.fromkeys([text, re.sub(r"(\.0+)+$", "", text), f"{text}.0"]))


def _range(op: str, text: str) -> tuple[Order, Order] | None:
    """The first version that `== 10.*` or `~= 10.2` accepts, and the first one after those."""
    if op in ("==", "!=") and text.endswith(".*"):
        head, first = text[:-2], f"{text[:-2]}.dev0"
    elif op == "~=":
        head, first = text.rpartition(".")[0], text
    else:
        return None
    try:
        *start, last = Version(head).release
        end = ".".join(map(str, (*start, last + 1)))
        return (0, Version(first)), (0, Version(f"{end}.dev0"))
    except InvalidVersion:
        return None


def _plain(op: str, text: str) -> tuple[str, str] | None:
    """A comparison that is neither with one value nor by order, without its negation."""
    if _range(op, text) is not None:
        return None
    if op.removesuffix(" it").endswith("in"):
        return op.removeprefix("not "), text
    if op == "~=" or (op in ("==", "!=") and text.endswith(".*")):
        return "~=" if op == "~=" else "==", text  # of what is no version
    return None


def _holds(plain: tuple[str, str], value: str) -> bool:
    op, text = plain
    if op == "in it":
        return text in value
    if op == "in":
        return value in text
    return op == "==" and f"{value}.".startswith(text.removesuffix("*"))


def _order(text: str) -> Order:
    try:
        return 0, Version(text)
    except InvalidVersion:
        return 1, text
