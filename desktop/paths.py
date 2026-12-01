# -*- coding: utf-8 -*-
"""Path resolution for both source mode and PyInstaller frozen EXE mode."""
from __future__ import annotations

import os
import sys


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


# Writable directory next to the executable (or desktop/ in source mode)
if is_frozen():
    APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
    RES_DIR = getattr(sys, "_MEIPASS", APP_DIR)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
    RES_DIR = APP_DIR

# desktop/ is fully self-contained: keys, voice, i18n and tap.js
# all live in this directory, so nothing outside it needs to be importable.
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

MODELS_DIR = os.path.join(APP_DIR, "models")
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
LOG_PATH = os.path.join(APP_DIR, "client.log")


def resource_path(rel_path: str) -> str:
    """Resolve a bundled read-only resource (such as tap.js)."""
    candidates = [
        os.path.join(RES_DIR, rel_path),
        os.path.join(APP_DIR, rel_path),
        os.path.join(os.path.dirname(APP_DIR), rel_path),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]
