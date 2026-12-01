# -*- coding: utf-8 -*-
"""Build VibeMote Desktop into a standalone Windows EXE with PyInstaller."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description="Build VibeMoteDesktop EXE")
    parser.add_argument("--onefile", action="store_true",
                        help="Build single-file EXE (default is faster-starting --onedir)")
    args = parser.parse_args()

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name", "VibeMoteDesktop",
        "--onefile" if args.onefile else "--onedir",
        "--paths", HERE,
        "--add-data", f"{os.path.join(HERE, 'tap.js')};.",
        "--hidden-import", "keys",
        "--hidden-import", "voice",
        "--hidden-import", "i18n",
        "--hidden-import", "qwen3_asr_hf",
        "--collect-all", "openvino",
        "--collect-all", "nncf",
        "--collect-all", "frida",
        "--distpath", os.path.join(HERE, "dist"),
        "--workpath", os.path.join(HERE, "build"),
        "--specpath", HERE,
        os.path.join(HERE, "main.py"),
    ]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
