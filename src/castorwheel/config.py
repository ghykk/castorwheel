# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The TOML configuration file."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from castorwheel.targets import Target, build
from castorwheel.walk import Cooldown, Upstream


class ConfigError(ValueError):
    pass


@dataclass
class Config:
    mirror: Path
    state: Path
    targets: list[Target]
    upstreams: list[Upstream]
    sdists: str = "missing"
    build_tools: bool = True
    minimums: dict[str, str] = field(default_factory=dict)
    skip_extras: frozenset[str] = frozenset()
    rate: float = 4.0
    downloads: int = 4
    contact: str = ""
    keep_generations: int = 2
    cooldown: Cooldown = field(default_factory=Cooldown)


def _take(table: Any, where: str, known: set[str]) -> dict[str, Any]:
    if not isinstance(table, dict):
        raise ConfigError(f"{where} must be a table of settings, not a single value")
    if unknown := set(table) - known:
        raise ConfigError(f"unknown setting in {where}: {', '.join(sorted(unknown))}")
    return table


def _strings(table: dict[str, Any], key: str, where: str, example: str) -> list[str]:
    """A setting that is a list of strings. A bare string would be read letter by letter."""
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where} {key} must be a list of strings, such as {key} = {example}")
    return value


def _string(table: dict[str, Any], key: str, where: str, example: str, default: str = "") -> str:
    """A setting that is one string. It is required when there is no default."""
    value = table.get(key, default)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where} needs {key} as a string, such as {key} = {example}")
    return value


def _days(table: dict[str, Any], key: str, where: str) -> float | None:
    """A cool-down in days: a number, nought or more. None when the setting is not there."""
    if key not in table:
        return None
    value = table[key]
    if type(value) not in (int, float) or not 0 <= value <= 3650:
        raise ConfigError(
            f"{where} {key} must be a number of days, nought or more, such as {key} = 7"
        )
    return float(value)


def _advisories(table: dict[str, Any], where: str, url: str) -> str:
    """Where an index is asked which vulnerabilities a version has.

    PyPI answers that itself, so for PyPI nothing needs to be set. No other index is asked
    unless an address is given for it: the question carries the package's name, and a name
    from a private index is not PyPI's to learn.
    """
    if "advisories" not in table:
        on_pypi = urlsplit(url).hostname == "pypi.org"
        return "https://pypi.org/pypi/" if on_pypi else ""
    value = table["advisories"]
    if not isinstance(value, str) or (value and not value.startswith(("https://", "http://"))):
        raise ConfigError(
            f'{where} advisories must be an address such as "https://pypi.org/pypi/", '
            'or "" to ask nothing'
        )
    return value.rstrip("/") + "/" if value else ""


def _cooldown(table: Any, upstreams: dict[str, float]) -> Cooldown:
    _take(table, "[cooldown]", {"days", "security-fixes", "packages"})
    fixes = table.get("security-fixes", True)
    if not isinstance(fixes, bool):
        raise ConfigError("[cooldown] security-fixes is true or false")
    packages = table.get("packages", {})
    if not isinstance(packages, dict):
        raise ConfigError(
            "[cooldown.packages] takes a number of days for each package, such as numpy = 0"
        )
    return Cooldown(
        _days(table, "days", "[cooldown]") or 0.0,
        upstreams,
        {
            canonicalize_name(name): _days(packages, name, "[cooldown.packages]") or 0.0
            for name in packages
        },
        fixes,
    )


PYTORCH_URL = "https://download.pytorch.org/whl/{build}/"
PYTORCH_OWNS = ["torch", "torchvision", "torchaudio"]


def _pytorch(table: dict[str, Any], waits: dict[str, float]) -> list[Upstream]:
    """One upstream for each CUDA version listed, so that a client can never mix the builds up."""
    _take(table, "[pytorch]", {"cuda", "packages", "owns", "url", "cooldown-days", "advisories"})
    cuda = table.get("cuda", [])
    if not isinstance(cuda, list) or not all(
        isinstance(v, str) and re.fullmatch(r"\d+\.\d+", v) for v in cuda
    ):
        raise ConfigError('[pytorch] cuda must be a list of versions such as ["13.4", "13.5"]')
    if len(set(cuda)) != len(cuda):
        raise ConfigError("[pytorch] cuda lists a version twice")
    url = _string(table, "url", "[pytorch]", f'"{PYTORCH_URL}"', PYTORCH_URL)
    if "{build}" not in url:
        raise ConfigError("[pytorch] url must contain {build}")
    packages = tuple(_strings(table, "packages", "[pytorch]", '["torch>=2.16"]'))
    listed = _strings(table, "owns", "[pytorch]", '["torch"]') if "owns" in table else PYTORCH_OWNS
    owns = frozenset(map(canonicalize_name, listed))
    builds = ["cu" + v.replace(".", "") for v in cuda]
    advisories = _advisories(table, "[pytorch]", url)
    if (days := _days(table, "cooldown-days", "[pytorch]")) is not None:
        waits.update({f"pytorch-{b}": days for b in builds})
    return [
        Upstream(
            f"pytorch-{b}",
            url.replace("{build}", b).rstrip("/") + "/",
            packages,
            owns,
            advisories,
        )
        for b in builds
    ]


def load(path: Path) -> Config:
    data = tomllib.loads(path.read_text("utf-8"))
    _take(
        data,
        "the file",
        {
            "mirror",
            "state",
            "targets",
            "sdists",
            "build-tools",
            "skip-extras",
            "minimums",
            "network",
            "upstream",
            "pytorch",
            "keep-generations",
            "cooldown",
        },
    )
    here = path.parent
    mirror = _string(data, "mirror", "the file", '"mirror"', "mirror")
    state = _string(data, "state", "the file", '"state"', "state")
    if not isinstance(data.get("build-tools", True), bool):
        raise ConfigError("build-tools must be true or false")
    minimums = data.get("minimums", {})
    if not isinstance(minimums, dict) or not all(isinstance(v, str) for v in minimums.values()):
        raise ConfigError('[minimums] takes a version for each package, such as numpy = "2.0"')
    for name, version in minimums.items():
        try:
            Version(version)
        except InvalidVersion:
            raise ConfigError(
                f'[minimums] {name} = "{version}" is not a version, such as "2.0"'
            ) from None
    skip = _strings(data, "skip-extras", "the file", '["dev"]')
    t = _take(data.get("targets", {}), "[targets]", {"python", "platforms"})
    _strings(t, "platforms", "[targets]", '["windows-amd64"]')
    if t.get("python") != "supported":
        _strings(t, "python", "[targets]", '["3.13"], or python = "supported"')
    net = _take(
        data.get("network", {}), "[network]", {"requests-per-second", "downloads", "contact"}
    )
    sdists = data.get("sdists", "missing")
    if sdists not in ("missing", "always", "never"):
        raise ConfigError('sdists must be "missing", "always" or "never"')
    upstreams = []
    listed = data.get("upstream", {})
    if not isinstance(listed, dict):
        raise ConfigError("[upstream] must hold one table for each index, such as [upstream.pypi]")
    waits: dict[str, float] = {}  # an index with a cool-down of its own
    for name, u in listed.items():
        where = f"[upstream.{name}]"
        _take(u, where, {"url", "packages", "owns", "cooldown-days", "advisories"})
        url = _string(u, "url", where, '"https://pypi.org/simple/"').rstrip("/") + "/"
        if (days := _days(u, "cooldown-days", where)) is not None:
            waits[name] = days
        upstreams.append(
            Upstream(
                name,
                url,
                tuple(_strings(u, "packages", where, '["flask>=3"]')),
                frozenset(map(canonicalize_name, _strings(u, "owns", where, '["torch"]'))),
                _advisories(u, where, url),
            )
        )
    upstreams += _pytorch(data.get("pytorch", {}), waits)
    cooldown = _cooldown(data.get("cooldown", {}), waits)
    if len({u.name for u in upstreams}) != len(upstreams):
        raise ConfigError("[pytorch] and an [upstream.*] entry produce the same index name")
    try:
        targets = build(t["python"], t["platforms"])
    except KeyError as e:
        raise ConfigError(f"[targets] needs {e}") from e
    except ValueError as e:
        raise ConfigError(str(e)) from e
    rate, downloads = net.get("requests-per-second", 4), net.get("downloads", 4)
    if (
        type(rate) not in (int, float)
        or type(downloads) is not int
        or not 0 < rate <= 20
        or not 1 <= downloads <= 16
    ):
        raise ConfigError(
            "[network] requests-per-second must be a number between 0 and 20, "
            "and downloads a whole number between 1 and 16"
        )
    if not isinstance(contact := net.get("contact", ""), str):
        raise ConfigError('[network] contact takes text, such as "ops@example.org"')
    if not isinstance(build_tools := data.get("build-tools", True), bool):
        raise ConfigError("build-tools is true or false")
    for u in upstreams:
        for text in u.packages:
            try:
                direct = Requirement(text).url
            except InvalidRequirement as e:
                raise ConfigError(f"{text!r} is not a requirement: {e}") from e
            if direct:
                raise ConfigError(
                    f"{text!r} names a file by its address, which cannot be mirrored. "
                    "Name the package, and a version if needed"
                )
    keep = data.get("keep-generations", 2)
    if type(keep) is not int or keep < 1:
        raise ConfigError("keep-generations must be a whole number, 1 or more")
    if reserved := {u.name for u in upstreams} & {"current", "generations"}:
        raise ConfigError(f"an index cannot be called {', '.join(sorted(reserved))}")
    for u in upstreams:  # each is a directory beside the mirror's own, which start with a dot
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", u.name):
            raise ConfigError(
                f"an index cannot be called {u.name!r}: use letters, digits, '-', '_' and '.', "
                "and start with a letter or a digit"
            )
    if not targets or not upstreams:
        raise ConfigError("at least one target and one upstream are needed")
    return Config(
        here / mirror,
        here / state,
        targets,
        upstreams,
        sdists,
        build_tools,
        minimums,
        frozenset(map(canonicalize_name, skip)),
        float(rate),
        downloads,
        contact,
        keep,
        cooldown,
    )
