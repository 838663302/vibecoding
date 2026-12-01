# -*- coding: utf-8 -*-
"""Entry point for VibeMote Desktop (PySide6 + Local ASR)."""
from __future__ import annotations

import ctypes
import sys
import time
import traceback

# Initialize path resolution before importing local or root modules
import paths  # noqa: F401

# Single-instance lock via a named mutex, not a socket: Hyper-V/WinNAT reserve
# wide TCP port ranges ("excludedportrange", they shift between reboots), and
# binding inside one fails with WinError 10013 — which used to make the app
# exit silently with code 0 before any window appeared.
MUTEX_NAME = "Local\\VibeMoteDesktop-SingleInstance"
ERROR_ALREADY_EXISTS = 183


def _take_single_instance_lock() -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        return False
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return False
    # Intentionally keep the handle alive for the process lifetime; the OS
    # closes it on exit, which releases the lock.
    return True


def _install_crash_hooks() -> None:
    def _log_crash(prefix: str, exc_type, exc_val, exc_tb):
        try:
            with open(paths.LOG_PATH, "a", encoding="utf-8") as f:
                f.write(f"\n[{time.strftime('%H:%M:%S')}] {prefix}\n")
                traceback.print_exception(exc_type, exc_val, exc_tb, file=f)
        except Exception:
            pass

    sys.excepthook = lambda t, v, tb: _log_crash("未捕获异常:", t, v, tb)


def main() -> int:
    _install_crash_hooks()
    if "--elevate-setup" in sys.argv[1:]:
        import elevate
        ok, _msg = elevate.run_setup_in_admin()
        return 0 if ok else 1
    if not _take_single_instance_lock():
        return 0
    import gui
    return gui.run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
