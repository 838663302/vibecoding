# -*- coding: utf-8 -*-
"""Configuration loader and writer for VibeMote Desktop."""
from __future__ import annotations

import copy
import json
import os
import threading

import paths

_CONFIG_LOCK = threading.Lock()

# 通用默认键位：不依赖任何具体 App 的快捷键习惯，配合「语音键任意输入框打字」
# 的定位使用；需要贴合某个软件时，在「按键映射」页逐键自定义即可。
RECOMMENDED_KEYS = {
    "ok":      {"type": "key",       "value": "ENTER",   "mods": [], "text": ""},
    "back":    {"type": "key",       "value": "ESC",     "mods": [], "text": ""},
    "up":      {"type": "holdmouse", "value": "wheel_up",   "mods": [], "text": ""},
    "down":    {"type": "holdmouse", "value": "wheel_down", "mods": [], "text": ""},
    "left":    {"type": "combo",     "value": "PAGEUP",   "mods": ["CTRL"], "text": ""},   # 上一个标签页/会话
    "right":   {"type": "combo",     "value": "PAGEDOWN", "mods": ["CTRL"], "text": ""},   # 下一个标签页/会话
    "home":    {"type": "combo",     "value": "T",        "mods": ["CTRL"], "text": ""},   # 新标签页
    "power":   {"type": "key",       "value": "F11",      "mods": [], "text": ""},   # 全屏
    "input":   {"type": "combo",     "value": "L",        "mods": ["CTRL"], "text": ""},   # 地址栏 / 行号
    "mute":    {"type": "combo",     "value": "B",        "mods": ["CTRL"], "text": ""},   # 侧边栏
    "youtube": {"type": "key",       "value": "ENTER",    "mods": [], "text": ""},   # 确认
    "netflix": {"type": "key",       "value": "ESC",      "mods": [], "text": ""},   # 取消
    "volup":   {"type": "combo",     "value": "EQUAL",    "mods": ["CTRL"], "text": ""},   # 增大字号
    "voldown": {"type": "combo",     "value": "MINUS",    "mods": ["CTRL"], "text": ""},   # 减小字号
}

DEFAULT_CONFIG = {
    "remote_addr": "",
    "asr": {
        "model_id": "qwen3-asr-0.6b-int8",
        "num_threads": 4,
        "provider": "cpu",
        "append_space": False,
        "auto_punct": True,
    },
    "audio": {
        "gain": 4.0,
        "agc": True,
    },
    "keys_enabled": True,
    "keys": copy.deepcopy(RECOMMENDED_KEYS),
}


def _merge_defaults(cfg: dict) -> dict:
    out = copy.deepcopy(DEFAULT_CONFIG)
    if not isinstance(cfg, dict):
        return out
    for k, v in cfg.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "keys":
            out[k].update(v)
        elif k == "keys" and isinstance(v, dict):
            out["keys"] = copy.deepcopy(v)
        else:
            out[k] = v
    # Smoothly map the legacy DirectML provider (pre-OpenVINO builds) onto
    # the OpenVINO device ids; actual GPU availability is checked at load time.
    asr_cfg = out.get("asr")
    if isinstance(asr_cfg, dict) and asr_cfg.get("provider") == "directml":
        asr_cfg["provider"] = "gpu"
    if isinstance(asr_cfg, dict) and asr_cfg.get("model_id") == "sensevoice-small-int8":
        asr_cfg["model_id"] = "qwen3-asr-0.6b-int8"
    return out


def load_config() -> dict:
    with _CONFIG_LOCK:
        if not os.path.exists(paths.CONFIG_PATH):
            return copy.deepcopy(DEFAULT_CONFIG)
        try:
            with open(paths.CONFIG_PATH, encoding="utf-8-sig") as f:
                raw = json.load(f)
            return _merge_defaults(raw)
        except Exception:
            return copy.deepcopy(DEFAULT_CONFIG)


def save_config(cfg: dict) -> None:
    with _CONFIG_LOCK:
        os.makedirs(os.path.dirname(paths.CONFIG_PATH), exist_ok=True)
        tmp = f"{paths.CONFIG_PATH}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            os.replace(tmp, paths.CONFIG_PATH)
        except OSError:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
