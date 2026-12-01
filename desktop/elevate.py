# -*- coding: utf-8 -*-
"""One-time UAC setup for VibeMote Desktop: registers a HighestAvailable Task Scheduler entry."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
import xml.sax.saxutils as sx

import paths

TASK_NAME = "VibeMoteDesktop"
CREATE_NO_WINDOW = 0x08000000
LOG_PATH = os.path.join(paths.APP_DIR, "elevate_setup.log")


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _dec(b: bytes) -> str:
    for enc in ("utf-8", "gbk", "mbcs"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", errors="replace")


def _run(cmd: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd, capture_output=True, timeout=timeout, creationflags=CREATE_NO_WINDOW
        )
        return p.returncode, _dec((p.stdout or b"") + (p.stderr or b"")).strip()
    except Exception as e:
        return -1, str(e)


def task_exists(name: str = TASK_NAME) -> bool:
    rc, _ = _run(["schtasks", "/query", "/tn", name], timeout=15)
    return rc == 0


def _target_command_and_args() -> tuple[str, str]:
    if paths.is_frozen():
        return os.path.abspath(sys.executable), ""
    py = sys.executable
    pyw = os.path.join(os.path.dirname(py), "pythonw.exe")
    exe = pyw if os.path.isfile(pyw) else py
    script = os.path.join(paths.APP_DIR, "main.py")
    return exe, f'"{script}"'


def _build_task_xml() -> str:
    exe, args = _target_command_and_args()
    cmd_xml = sx.escape(exe)
    args_xml = f"<Arguments>{sx.escape(args)}</Arguments>" if args else ""
    wd_xml = sx.escape(paths.APP_DIR)
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>HighestAvailable</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{cmd_xml}</Command>
      {args_xml}
      <WorkingDirectory>{wd_xml}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def _cleanup_frida_leftovers(log_fn) -> None:
    _run(["taskkill", "/F", "/IM", "frida-helper-64.exe"])
    _run(["taskkill", "/F", "/IM", "frida-helper-32.exe"])
    rc, out = _run(["sc", "query", "type=", "service", "state=", "all"])
    if rc == 0:
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("SERVICE_NAME:"):
                svc = line.split(":", 1)[1].strip()
                if svc.lower().startswith("frida-"):
                    _run(["sc", "stop", svc])
                    _run(["sc", "delete", svc])
                    log_fn(f"已清理 Frida 残留服务：{svc}")


def run_setup_in_admin() -> tuple[bool, str]:
    """Execute inside elevated process (--elevate-setup)."""
    logs: list[str] = []

    def _log(msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        logs.append(line)
        try:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    if not is_admin():
        _log("错误：当前不是管理员权限")
        return False, "当前不是管理员权限"

    _cleanup_frida_leftovers(_log)

    xml_path = os.path.join(paths.APP_DIR, "_task_desktop.xml")
    try:
        with open(xml_path, "w", encoding="utf-16") as f:
            f.write(_build_task_xml())
        rc, out = _run(["schtasks", "/create", "/tn", TASK_NAME, "/xml", xml_path, "/f"])
        if rc != 0:
            _log(f"创建计划任务失败：{out}")
            return False, f"创建计划任务失败：{out}"
        _log(f"已注册最高权限计划任务：{TASK_NAME}（开机自动静默启动，不再弹 UAC）")
    finally:
        try:
            if os.path.exists(xml_path):
                os.remove(xml_path)
        except OSError:
            pass

    return True, "已完成一次性免弹窗优化"


def trigger_uac_setup() -> tuple[bool, str]:
    """Launch elevated child with --elevate-setup (triggers UAC once)."""
    if is_admin():
        return run_setup_in_admin()

    if paths.is_frozen():
        exe = os.path.abspath(sys.executable)
        params = "--elevate-setup"
    else:
        exe = sys.executable
        script = os.path.join(paths.APP_DIR, "main.py")
        params = f'"{script}" --elevate-setup'

    # Clear old log timestamp marker
    before_mtime = os.path.getmtime(LOG_PATH) if os.path.exists(LOG_PATH) else 0.0

    rc = ctypes.windll.shell32.ShellExecuteW(
        None, "runas", exe, params, paths.APP_DIR, 0
    )
    if rc <= 32:
        return False, "用户取消了 UAC 授权或提权失败"

    # Wait briefly for elevated setup to write log
    for _ in range(40):
        time.sleep(0.25)
        if os.path.exists(LOG_PATH) and os.path.getmtime(LOG_PATH) > before_mtime:
            if task_exists():
                return True, "一次性免弹窗优化完成！以后可直接通过桌面快捷方式或开机自启免 UAC 启动。"
    if task_exists():
        return True, "已完成计划任务注册。"
    return False, "提权子进程已启动，但未检测到计划任务（请查看 elevate_setup.log）"


def create_silent_shortcut() -> tuple[bool, str]:
    """Create a Desktop shortcut that runs the elevated task without UAC prompt."""
    if not task_exists():
        return False, "请先执行「一键免弹窗优化」注册计划任务"
    ps_script = (
        '$ws = New-Object -ComObject WScript.Shell; '
        '$desk = [Environment]::GetFolderPath("Desktop"); '
        '$sc = $ws.CreateShortcut((Join-Path $desk "VibeMote Desktop.lnk")); '
        '$sc.TargetPath = "schtasks.exe"; '
        f'$sc.Arguments = "/run /tn {TASK_NAME}"; '
        f'$sc.WorkingDirectory = "{paths.APP_DIR}"; '
        '$sc.WindowStyle = 7; '
        '$sc.Save()'
    )
    rc, out = _run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        timeout=15,
    )
    if rc == 0:
        return True, "已在桌面创建「VibeMote Desktop」免弹窗快捷方式"
    return False, f"创建快捷方式失败：{out}"
