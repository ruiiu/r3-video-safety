"""YAML config loading with `base:` inheritance and ${...} interpolation.

${key} resolves against top-level config keys first, then environment variables.
Unresolved environment references are left as empty strings so optional settings
(e.g. the eval-judge endpoint) do not break loading.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_.]*)\}")


class Cfg(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _interpolate(obj: Any, root: dict) -> Any:
    if isinstance(obj, str):
        def repl(m: re.Match) -> str:
            key = m.group(1)
            node: Any = root
            for part in key.split("."):
                if isinstance(node, dict) and part in node:
                    node = node[part]
                else:
                    node = None
                    break
            if node is not None and not isinstance(node, (dict, list)):
                return str(node)
            return os.environ.get(key, "")
        # Resolve repeatedly so nested references settle.
        prev = None
        cur = obj
        while prev != cur:
            prev, cur = cur, _VAR.sub(repl, cur)
        return cur
    if isinstance(obj, dict):
        return {k: _interpolate(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_interpolate(v, root) for v in obj]
    return obj


def _load_raw(path: Path) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if "base" in raw:
        base_path = (path.parent / raw.pop("base")).resolve()
        raw = deep_merge(_load_raw(base_path), raw)
    return raw


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> Cfg:
    raw = _load_raw(Path(path))
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = raw
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    raw = _interpolate(raw, raw)
    return _wrap(raw)


def add_config_args(parser) -> None:
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.beta=3000")
