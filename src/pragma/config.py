from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _parse_value(s: str):
    return yaml.safe_load(s)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """YAML yapılandırmasını okur. overrides: ["generator.type=echo", "data.n_emails=100"]."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg
