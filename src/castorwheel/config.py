# SPDX-FileCopyrightText: 2026 ghykk
#
# SPDX-License-Identifier: MIT

"""The TOML configuration file."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from castorwheel.targets import Target, build
from castorwheel.walk import Upstream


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


def _take(table: dict[str, Any], where: str, known: set[str]) -> dict[str, Any]:
    if unknown := set(table) - known:
        raise ConfigError(f"unknown setting in {where}: {', '.join(sorted(unknown))}")
    return table


PYTORCH_URL = "https://download.pytorch.org/whl/{build}/"
PYTORCH_OWNS = ["torch", "torchvision", "torchaudio"]


def _pytorch(table: dict[str, Any]) -> list[Upstream]:
    """One upstream for each CUDA version listed, so that a client can never mix the builds up."""
    _take(table, "[pytorch]", {"cuda", "packages", "owns", "url"})
    cuda = table.get("cuda", [])
    if not isinstance(cuda, list) or not all(
        isinstance(v, str) and re.fullmatch(r"\d+\.\d+", v) for v in cuda
    ):
        raise ConfigError('[pytorch] cuda must be a list of versions such as ["13.4", "13.5"]')
    if len(set(cuda)) != len(cuda):
        raise ConfigError("[pytorch] cuda lists a version twice")
    url = table.get("url", PYTORCH_URL)
    if "{build}" not in url:
        raise ConfigError("[pytorch] url must contain {build}")
    owns = frozenset(map(canonicalize_name, table.get("owns", PYTORCH_OWNS)))
    builds = ["cu" + v.replace(".", "") for v in cuda]
    return [
        Upstream(
            f"pytorch-{b}",
            url.replace("{build}", b).rstrip("/") + "/",
            tuple(table.get("packages", [])),
            owns,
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
        },
    )
    here = path.parent
    t = _take(data.get("targets", {}), "[targets]", {"python", "platforms"})
    net = _take(
        data.get("network", {}), "[network]", {"requests-per-second", "downloads", "contact"}
    )
    sdists = data.get("sdists", "missing")
    if sdists not in ("missing", "always", "never"):
        raise ConfigError('sdists must be "missing", "always" or "never"')
    upstreams = []
    for name, u in data.get("upstream", {}).items():
        _take(u, f"[upstream.{name}]", {"url", "packages", "owns"})
        upstreams.append(
            Upstream(
                name,
                u["url"].rstrip("/") + "/",
                tuple(u.get("packages", [])),
                frozenset(map(canonicalize_name, u.get("owns", []))),
            )
        )
    upstreams += _pytorch(data.get("pytorch", {}))
    if len({u.name for u in upstreams}) != len(upstreams):
        raise ConfigError("[pytorch] and an [upstream.*] entry produce the same index name")
    try:
        targets = build(t["python"], t["platforms"])
    except KeyError as e:
        raise ConfigError(f"[targets] needs {e}") from e
    except ValueError as e:
        raise ConfigError(str(e)) from e
    if (
        not 0 < float(net.get("requests-per-second", 4)) <= 20
        or not 1 <= int(net.get("downloads", 4)) <= 16
    ):
        raise ConfigError(
            "[network] requests-per-second must be between 0 and 20, and downloads between 1 and 16"
        )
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
    if not targets or not upstreams:
        raise ConfigError("at least one target and one upstream are needed")
    return Config(
        here / data.get("mirror", "mirror"),
        here / data.get("state", "state"),
        targets,
        upstreams,
        sdists,
        data.get("build-tools", True),
        data.get("minimums", {}),
        frozenset(map(canonicalize_name, data.get("skip-extras", []))),
        float(net.get("requests-per-second", 4)),
        int(net.get("downloads", 4)),
        str(net.get("contact", "")),
        keep,
    )
