"""
config.py -- Load configs/default.yaml, optionally overlaid with a user YAML (only the keys it sets).
"""

import copy
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "configs", "default.yaml")


def _merge(base, over):
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None):
    with open(DEFAULT) as f:
        cfg = yaml.safe_load(f)
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f))
    return copy.deepcopy(cfg)
