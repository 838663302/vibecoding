# -*- coding: utf-8 -*-
"""PySide6 desktop GUI and system tray for VibeMote Desktop."""
from __future__ import annotations

import copy
import importlib.util
import os
import threading
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QMenu,
    QVBoxLayout,
    QWidget,
)

import asr
import config as cfg_mod
import elevate
import keys as keys_mod
import paths
import voice as base_voice
import voice_asr

APP_TITLE = "VibeMote Desktop · 遥控器语音 + 快捷键"

REMOTE_BUTTONS = [
    ("power", "电源"), ("input", "输入源"),
    ("up", "上"), ("down", "下"),
    ("left", "左"), ("right", "右"),
    ("ok", "OK"), ("back", "返回"),
    ("home", "主页"), ("voice", "语音 (ASR)"),
    ("mute", "静音"), ("volup", "音量+"),
    ("voldown", "音量-"), ("youtube", "YouTube"),
    ("netflix", "NETFLIX"),
]

MAPPING_TYPES = [
    ("key", "key · 单键"),
    ("combo", "combo · 组合键"),
    ("hold", "hold · 按住不放"),
    ("holdcombo", "holdcombo · 按住组合键"),
    ("mouse", "mouse · 鼠标"),
    ("holdmouse", "holdmouse · 按住鼠标"),
    ("text", "text · 输入文本"),
]

MOUSE_OPTIONS = [
    ("wheel_up", "滚轮向上"),
    ("wheel_down", "滚轮向下"),
    ("left", "鼠标左键"),
    ("right", "鼠标右键"),
    ("middle", "鼠标中键"),
]

MOD_KEYS = ["CTRL", "SHIFT", "ALT", "LWIN", "RALT", "RCTRL"]

QSS = """
QMainWindow, QWidget {
    background-color: #f9f9fb;
    color: #1c2024;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QListWidget#Sidebar {
    background-color: #ffffff;
    border: none;
    border-right: 1px solid #d9d9e0;
    padding: 10px 8px;
    outline: none;
}
QListWidget#Sidebar::item {
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 4px;
    color: #60646c;
}
QListWidget#Sidebar::item:selected {
    background-color: #e1e8ff;
    color: #1e2a6b;
    font-weight: 600;
}
QListWidget#Sidebar::item:hover:!selected {
    background-color: #f0f0f3;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #d9d9e0;
    border-radius: 10px;
    margin-top: 10px;
    padding: 14px 12px 12px 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #1c2024;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #cdced6;
    border-radius: 7px;
    padding: 6px 14px;
    min-height: 22px;
}
QPushButton:hover {
    background-color: #f0f0f3;
    border-color: #b9bbc6;
}
QPushButton#PrimaryBtn {
    background-color: #4d6bfe;
    border-color: #4d6bfe;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #3f5be8;
}
QPushButton:disabled, QPushButton#PrimaryBtn:disabled {
    background-color: #e8e8ec;
    border-color: #d9d9e0;
    color: #8b8d98;
}
QPushButton#DangerBtn {
    color: #e5484d;
    border-color: #fdbdbe;
    background-color: #feebec;
}
QPushButton#RemoteKey {
    background-color: #ffffff;
    border: 1px solid #cdced6;
    border-radius: 8px;
    padding: 8px 6px;
    font-weight: 500;
}
QPushButton#RemoteKey[selected="true"] {
    border: 2px solid #4d6bfe;
    background-color: #eff3ff;
    color: #1e2a6b;
    font-weight: 600;
}
QPushButton#RemoteKey[active="true"] {
    background-color: #4d6bfe;
    color: #ffffff;
    border-color: #3f5be8;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background-color: #ffffff;
    border: 1px solid #cdced6;
    border-radius: 6px;
    padding: 5px 8px;
}
QProgressBar {
    border: 1px solid #d9d9e0;
    border-radius: 6px;
    background-color: #f0f0f3;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #4d6bfe;
    border-radius: 5px;
}
"""


def _build_tray_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#4d6bfe"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(16, 6, 32, 52, 10, 10)
    p.setBrush(QColor("#ffffff"))
    p.drawEllipse(26, 15, 12, 12)
    p.drawRoundedRect(24, 34, 16, 6, 3, 3)
    p.drawRoundedRect(24, 44, 16, 4, 2, 2)
    p.end()
    return QIcon(pm)


class EventBridge(QObject):
    log_sig = Signal(str)
    status_sig = Signal()
    key_sig = Signal(str, bool)
    asr_sig = Signal(str, float)
    dl_start_sig = Signal(str)
    dl_progress_sig = Signal(int, int, str)
    dl_done_sig = Signal(bool, str)
    elevate_done_sig = Signal(bool, str)
    hw_sig = Signal(list)   # list[(device_id, display_name)] from asr.ov_available_devices()
    scan_done_sig = Signal(list, str)


class Controller:
    """Manages VoiceAsrRole, KeyTap, and AsrEngine lifecycle."""

    def __init__(self, bridge: EventBridge):
        self.bridge = bridge
        self.cfg = cfg_mod.load_config()
        self.asr_engine = asr.AsrEngine()
        self.voice_role: voice_asr.VoiceAsrRole | None = None
        self.keytap: keys_mod.KeyTap | None = None
        self._lock = threading.Lock()
        self._dl_lock = threading.Lock()
        self._downloading = False
        self._dl_cancel: threading.Event | None = None
        self.running = False
        self._log_fh = None
        self._open_log()

    def _open_log(self):
        try:
            self._log_fh = open(paths.LOG_PATH, "a", encoding="utf-8", buffering=1)
            self._log_fh.write(f"\n===== 启动 {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        except Exception:
            self._log_fh = None

    def log(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        if self._log_fh:
            try:
                self._log_fh.write(line + "\n")
            except Exception:
                pass
        self.bridge.log_sig.emit(line)

    def _on_role_event(self, kind: str, payload=None):
        p = payload or {}
        if kind == "log":
            self.log(str(payload))
        elif kind == "key":
            self.bridge.key_sig.emit(str(p.get("id") or ""), bool(p.get("down")))
        elif kind == "asr":
            self.bridge.asr_sig.emit(str(p.get("text") or ""), float(p.get("elapsed") or 0.0))
        elif kind == "status":
            self.bridge.status_sig.emit()

    def ensure_asr_loaded(self) -> tuple[bool, str]:
        asr_cfg = self.cfg.get("asr") or {}
        mid = asr_cfg.get("model_id") or "qwen3-asr-0.6b-int8"
        if not asr.is_model_installed(mid):
            return False, f"模型 {asr.get_spec(mid).name} 尚未下载"
        try:
            provider = str(asr_cfg.get("provider") or "cpu")
            if provider == "gpu":
                self.bridge.dl_progress_sig.emit(
                    0, 0, "正在为核显编译模型（首次约需数秒，后续自动走缓存）…")
            actual_prov = self.asr_engine.load(
                mid,
                num_threads=int(asr_cfg.get("num_threads") or 4),
                provider=provider,
            )
            if provider != actual_prov:
                self.log(f"推理设备：当前环境不支持 {provider.upper()}，已回退到 {actual_prov.upper()}")
            self.log(f"ASR：已加载模型 {asr.get_spec(mid).name} ({actual_prov.upper()} · OpenVINO)")
            return True, f"模型已加载 ({actual_prov.upper()})"
        except Exception as e:
            self.log(f"ASR 加载失败：{e}")
            return False, str(e)

    def ensure_asr_ready_async(self, model_id: str | None = None) -> None:
        """Download / quantize (if needed) and load the selected ASR model in background."""
        with self._dl_lock:
            if self._downloading:
                return
            self._downloading = True
            self._dl_cancel = threading.Event()
        mid = model_id or (self.cfg.get("asr") or {}).get("model_id") or "qwen3-asr-0.6b-int8"
        self.bridge.dl_start_sig.emit(mid)

        def worker():
            try:
                if not asr.is_model_installed(mid):
                    self.log(f"ASR：未找到量化模型 {asr.get_spec(mid).name}，开始自动准备（下载/量化）…")
                    asr.ensure_model_ready(
                        mid,
                        on_progress=lambda d, t, m: self.bridge.dl_progress_sig.emit(d, t, m),
                        cancel_flag=self._dl_cancel,
                    )
                ok, msg = self.ensure_asr_loaded()
                self.bridge.status_sig.emit()
                self.bridge.dl_done_sig.emit(ok, mid if ok else msg)
            except Exception as e:
                self.log(f"ASR 自动准备失败：{e}")
                self.bridge.dl_done_sig.emit(False, str(e))
            finally:
                with self._dl_lock:
                    self._downloading = False

        threading.Thread(target=worker, daemon=True).start()

    def cancel_download(self) -> None:
        if self._dl_cancel:
            self._dl_cancel.set()

    def start(self) -> tuple[bool, str]:
        with self._lock:
            if self.running:
                return True, "已在运行"
            asr_cfg = self.cfg.get("asr") or {}
            mid = asr_cfg.get("model_id") or "qwen3-asr-0.6b-int8"
            if not self.asr_engine.is_loaded() or self.asr_engine.loaded_model_id != mid:
                self.ensure_asr_ready_async(mid)

            self.voice_role = voice_asr.VoiceAsrRole(
                self._on_role_event,
                asr_engine=self.asr_engine,
                addr=self.cfg.get("remote_addr") or "",
                audio=self.cfg.get("audio") or {},
                append_space=bool(asr_cfg.get("append_space", False)),
            )
            self.voice_role.start()

            if self.cfg.get("keys_enabled", True):
                if importlib.util.find_spec("frida") is not None:
                    self.keytap = keys_mod.KeyTap(self._on_role_event)
                    self.keytap.set_mapping(self.cfg.get("keys") or {})
                    self.keytap.on_activity = self.voice_role.poke
                    self.keytap.start()
                else:
                    self.log("按键映射：未安装 frida，已跳过（语音不受影响）")

            self.running = True
        self.log("客户端已启动")
        self.bridge.status_sig.emit()
        return True, "已启动"

    def stop(self) -> None:
        with self._lock:
            if self.voice_role:
                self.voice_role.stop()
                self.voice_role = None
            if self.keytap:
                self.keytap.stop()
                self.keytap = None
            self.running = False
        self.log("客户端已停止")
        self.bridge.status_sig.emit()

    def restart(self) -> None:
        self.stop()
        time.sleep(0.3)
        self.start()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(960, 660)
        self.icon = _build_tray_icon()
        self.setWindowIcon(self.icon)

        self.bridge = EventBridge()
        self.ctrl = Controller(self.bridge)
        self.selected_key = "ok"
        self._tray_hinted = False

        self._init_ui()
        self._init_tray()
        self._connect_signals()
        self._sync_from_config()
        self.refresh_status()

        # Auto-start roles if model is already present
        self.ctrl.start()

        # Detect OpenVINO inference devices in the background so the window opens instantly
        threading.Thread(target=self._detect_hardware, daemon=True).start()

    def _detect_hardware(self):
        devices = asr.ov_available_devices()
        self.bridge.hw_sig.emit(devices)

    def _on_hw_info(self, devices: list):
        self.cmb_provider.blockSignals(True)
        self.cmb_provider.clear()
        ids: list[str] = []
        for dev_id, label in devices or []:
            self.cmb_provider.addItem(label, dev_id)
            ids.append(dev_id)
        if "gpu" not in ids:
            row = self.cmb_provider.count()
            self.cmb_provider.addItem("核显：未检测到兼容的 GPU（OpenVINO）", "__unavailable__")
            self.cmb_provider.model().item(row).setEnabled(False)
        self.cmb_provider.blockSignals(False)
        want = str((self.ctrl.cfg.get("asr") or {}).get("provider") or "cpu")
        self.cmb_provider.setCurrentIndex(ids.index(want) if want in ids else 0)

    def _init_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.sidebar = QListWidget()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(180)
        self.sidebar.addItems(["状态总览", "语音与模型", "按键映射", "运行日志"])
        self.sidebar.setCurrentRow(0)
        layout.addWidget(self.sidebar)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)

        self.stack.addWidget(self._build_status_page())
        self.stack.addWidget(self._build_asr_page())
        self.stack.addWidget(self._build_keys_page())
        self.stack.addWidget(self._build_log_page())

    def _build_status_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(12)

        hero = QGroupBox("运行控制")
        hl = QHBoxLayout(hero)
        self.lbl_hero = QLabel("未启动")
        self.lbl_hero.setStyleSheet("font-size: 15px; font-weight: 600;")
        hl.addWidget(self.lbl_hero, 1)
        self.btn_start = QPushButton("启动")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_stop = QPushButton("停止")
        self.btn_restart = QPushButton("重启")
        hl.addWidget(self.btn_start)
        hl.addWidget(self.btn_stop)
        hl.addWidget(self.btn_restart)
        v.addWidget(hero)

        stat_box = QGroupBox("各模块状态")
        form = QFormLayout(stat_box)
        self.lbl_bt = QLabel("未连接")
        self.lbl_asr = QLabel("未加载")
        self.lbl_keys = QLabel("未就绪")
        form.addRow("蓝牙语音通道 (ATVV)：", self.lbl_bt)
        form.addRow("本地 ASR 语音模型：", self.lbl_asr)
        form.addRow("按键映射 (Frida)：", self.lbl_keys)
        v.addWidget(stat_box)

        hw_box = QGroupBox("蓝牙与设备设置")
        hw_l = QFormLayout(hw_box)
        addr_row = QHBoxLayout()
        self.edt_addr = QLineEdit()
        self.edt_addr.setPlaceholderText("请点击右侧「扫描」选择遥控器，或填 AA:BB:CC:DD:EE:FF")
        self.btn_scan_bt = QPushButton("扫描遥控器")
        self.btn_save_addr = QPushButton("保存地址")
        addr_row.addWidget(self.edt_addr, 1)
        addr_row.addWidget(self.btn_scan_bt)
        addr_row.addWidget(self.btn_save_addr)
        hw_l.addRow("遥控器地址：", addr_row)

        self.chk_keys_enabled = QCheckBox("启用 14 键映射（需要 frida，首次挂载需一次管理员权限）")
        hw_l.addRow("", self.chk_keys_enabled)

        diag_row = QHBoxLayout()
        self.btn_elevate = QPushButton("一键免弹窗优化（只弹一次 UAC）")
        self.btn_elevate.setObjectName("PrimaryBtn")
        self.btn_shortcut = QPushButton("创建免弹窗桌面快捷方式")
        self.btn_reset_bt = QPushButton("重置蓝牙电台（解决连不上）")
        diag_row.addWidget(self.btn_elevate)
        diag_row.addWidget(self.btn_shortcut)
        diag_row.addWidget(self.btn_reset_bt)
        diag_row.addStretch()
        hw_l.addRow("权限与排障：", diag_row)

        self.lbl_elevate_state = QLabel("")
        self.lbl_elevate_state.setStyleSheet("color: #60646c;")
        hw_l.addRow("当前权限：", self.lbl_elevate_state)
        v.addWidget(hw_box)

        v.addStretch()
        return page

    def _build_asr_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(12)

        model_box = QGroupBox("本地 ASR 模型（OpenVINO）")
        form = QFormLayout(model_box)

        self.cmb_model = QComboBox()
        for m in asr.MODEL_CATALOG:
            self.cmb_model.addItem(f"{m.name}  [{m.size_hint}]", m.id)
        form.addRow("选择模型：", self.cmb_model)

        self.lbl_model_note = QLabel("")
        self.lbl_model_note.setWordWrap(True)
        self.lbl_model_note.setStyleSheet("color: #60646c;")
        form.addRow("模型说明：", self.lbl_model_note)

        self.lbl_model_state = QLabel("未下载")
        form.addRow("本地状态：", self.lbl_model_state)

        btn_row = QHBoxLayout()
        self.btn_dl_model = QPushButton("在线下载模型")
        self.btn_dl_model.setObjectName("PrimaryBtn")
        self.btn_cancel_dl = QPushButton("取消")
        self.btn_cancel_dl.setEnabled(False)
        self.btn_del_model = QPushButton("删除模型")
        self.btn_del_model.setObjectName("DangerBtn")
        btn_row.addWidget(self.btn_dl_model)
        btn_row.addWidget(self.btn_cancel_dl)
        btn_row.addWidget(self.btn_del_model)
        btn_row.addStretch()
        form.addRow("操作：", btn_row)

        self.prg_dl = QProgressBar()
        self.prg_dl.setValue(0)
        self.lbl_dl_msg = QLabel("就绪")
        form.addRow("下载进度：", self.prg_dl)
        form.addRow("", self.lbl_dl_msg)
        v.addWidget(model_box)

        opt_box = QGroupBox("推理与音频参数")
        of = QFormLayout(opt_box)
        self.cmb_provider = QComboBox()
        self.cmb_provider.addItem("CPU：正在检测推理设备（OpenVINO）…", "cpu")
        self.spn_gain = QDoubleSpinBox()
        self.spn_gain.setRange(0.5, 15.0)
        self.spn_gain.setSingleStep(0.5)
        self.chk_agc = QCheckBox("开启自动增益 (AGC)")
        self.chk_space = QCheckBox("识别后在末尾追加空格")
        self.btn_save_asr = QPushButton("保存并应用参数")
        self.btn_save_asr.setObjectName("PrimaryBtn")
        of.addRow("推理设备：", self.cmb_provider)
        of.addRow("麦克风增益：", self.spn_gain)
        of.addRow("", self.chk_agc)
        of.addRow("", self.chk_space)
        of.addRow("", self.btn_save_asr)
        v.addWidget(opt_box)

        res_box = QGroupBox("最近识别结果")
        rl = QVBoxLayout(res_box)
        self.lbl_last_asr = QLabel("按住遥控器【语音键】说话，松开后自动识别并打字上屏。")
        self.lbl_last_asr.setWordWrap(True)
        rl.addWidget(self.lbl_last_asr)
        v.addWidget(res_box)

        v.addStretch()
        return page

    def _build_keys_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(10)

        top = QHBoxLayout()
        hint = QLabel("语音键在任意输入框直接打字；其余按键按下方映射生效，对任何程序通用")
        hint.setStyleSheet("color: #60646c;")
        self.btn_reset_keys = QPushButton("恢复默认")
        top.addWidget(hint, 1)
        top.addWidget(self.btn_reset_keys)
        v.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(14)

        pad_box = QGroupBox("遥控器按键（点击编辑，真实按下实时高亮）")
        grid = QGridLayout(pad_box)
        self.pad_buttons: dict[str, QPushButton] = {}
        for idx, (kid, label) in enumerate(REMOTE_BUTTONS):
            btn = QPushButton(label)
            btn.setObjectName("RemoteKey")
            if kid == "voice":
                btn.setEnabled(False)
                btn.setToolTip("语音键固定用于按住说话（本地 ASR 识别）")
            else:
                btn.clicked.connect(lambda _=False, k=kid: self._select_key(k))
            self.pad_buttons[kid] = btn
            grid.addWidget(btn, idx // 2, idx % 2)
        body.addWidget(pad_box, 1)

        edit_box = QGroupBox("编辑选中按键")
        ef = QFormLayout(edit_box)
        self.lbl_edit_key = QLabel("当前按键：OK")
        self.lbl_edit_key.setStyleSheet("font-weight: 600; color: #4d6bfe;")
        self.cmb_map_type = QComboBox()
        for t_id, t_name in MAPPING_TYPES:
            self.cmb_map_type.addItem(t_name, t_id)
        self.edt_map_val = QLineEdit()
        self.edt_map_val.setPlaceholderText("例如 ENTER, ESC, A, F11, LBRACKET")
        self.cmb_map_mouse = QComboBox()
        for m_id, m_name in MOUSE_OPTIONS:
            self.cmb_map_mouse.addItem(m_name, m_id)
        self.edt_map_text = QPlainTextEdit()
        self.edt_map_text.setFixedHeight(70)
        self.edt_map_text.setPlaceholderText("按下时直接输入的文本内容")

        mods_frame = QFrame()
        ml = QGridLayout(mods_frame)
        ml.setContentsMargins(0, 0, 0, 0)
        self.mod_checks: dict[str, QCheckBox] = {}
        for i, mk in enumerate(MOD_KEYS):
            cb = QCheckBox(mk)
            self.mod_checks[mk] = cb
            ml.addWidget(cb, i // 3, i % 3)

        ef.addRow(self.lbl_edit_key)
        ef.addRow("映射类型：", self.cmb_map_type)
        ef.addRow("目标键名：", self.edt_map_val)
        ef.addRow("修饰键：", mods_frame)
        ef.addRow("鼠标动作：", self.cmb_map_mouse)
        ef.addRow("文本内容：", self.edt_map_text)

        act_row = QHBoxLayout()
        self.btn_save_map = QPushButton("保存此按键")
        self.btn_save_map.setObjectName("PrimaryBtn")
        self.btn_clear_map = QPushButton("清除映射")
        self.btn_clear_map.setObjectName("DangerBtn")
        act_row.addWidget(self.btn_save_map)
        act_row.addWidget(self.btn_clear_map)
        ef.addRow("", act_row)

        body.addWidget(edit_box, 1)
        v.addLayout(body, 1)
        return page

    def _build_log_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(QLabel("实时运行日志（同时保存于 client.log）"))
        top.addStretch()
        self.btn_clear_log = QPushButton("清空视图")
        top.addWidget(self.btn_clear_log)
        v.addLayout(top)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(1000)
        v.addWidget(self.txt_log, 1)
        return page

    def _init_tray(self):
        self.tray = QSystemTrayIcon(self.icon, self)
        menu = QMenu()
        act_show = QAction("显示主窗口", self)
        act_start = QAction("启动服务", self)
        act_stop = QAction("停止服务", self)
        act_quit = QAction("退出程序", self)
        act_show.triggered.connect(self._show_from_tray)
        act_start.triggered.connect(self.ctrl.start)
        act_stop.triggered.connect(self.ctrl.stop)
        act_quit.triggered.connect(self._quit_app)
        menu.addAction(act_show)
        menu.addSeparator()
        menu.addAction(act_start)
        menu.addAction(act_stop)
        menu.addSeparator()
        menu.addAction(act_quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _connect_signals(self):
        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.bridge.log_sig.connect(self.txt_log.appendPlainText)
        self.bridge.status_sig.connect(self.refresh_status)
        self.bridge.key_sig.connect(self._on_key_highlight)
        self.bridge.asr_sig.connect(self._on_asr_result)
        self.bridge.dl_start_sig.connect(self._on_dl_started)
        self.bridge.dl_progress_sig.connect(self._on_dl_progress)
        self.bridge.dl_done_sig.connect(self._on_dl_done)
        self.bridge.elevate_done_sig.connect(self._on_elevate_done)
        self.bridge.hw_sig.connect(self._on_hw_info)
        self.bridge.scan_done_sig.connect(self._on_scan_done)

        self.btn_start.clicked.connect(self.ctrl.start)
        self.btn_stop.clicked.connect(self.ctrl.stop)
        self.btn_restart.clicked.connect(self.ctrl.restart)
        self.btn_scan_bt.clicked.connect(self._scan_bluetooth)
        self.btn_save_addr.clicked.connect(self._save_hw_settings)
        self.chk_keys_enabled.toggled.connect(self._save_hw_settings)
        self.btn_elevate.clicked.connect(self._run_elevate_setup)
        self.btn_shortcut.clicked.connect(self._create_shortcut)
        self.btn_reset_bt.clicked.connect(self._reset_bluetooth)

        self.cmb_model.currentIndexChanged.connect(self._refresh_model_info)
        self.btn_dl_model.clicked.connect(self._start_download)
        self.btn_cancel_dl.clicked.connect(self._cancel_download)
        self.btn_del_model.clicked.connect(self._delete_selected_model)
        self.btn_save_asr.clicked.connect(self._save_asr_settings)

        self.btn_reset_keys.clicked.connect(self._reset_keys)
        self.cmb_map_type.currentIndexChanged.connect(self._update_map_fields)
        self.btn_save_map.clicked.connect(self._save_selected_key)
        self.btn_clear_map.clicked.connect(self._clear_selected_key)

        self.btn_clear_log.clicked.connect(self.txt_log.clear)

    def _sync_from_config(self):
        cfg = self.ctrl.cfg
        self.edt_addr.setText(cfg.get("remote_addr") or "")
        self.chk_keys_enabled.blockSignals(True)
        self.chk_keys_enabled.setChecked(bool(cfg.get("keys_enabled", True)))
        self.chk_keys_enabled.blockSignals(False)

        asr_cfg = cfg.get("asr") or {}
        mid = asr_cfg.get("model_id") or "qwen3-asr-0.6b-int8"
        self.cmb_model.blockSignals(True)
        idx = self.cmb_model.findData(mid)
        if idx >= 0:
            self.cmb_model.setCurrentIndex(idx)
        self.cmb_model.blockSignals(False)

        self.cmb_provider.blockSignals(True)
        p_idx = self.cmb_provider.findData(asr_cfg.get("provider") or "cpu")
        if p_idx >= 0:
            self.cmb_provider.setCurrentIndex(p_idx)
        self.cmb_provider.blockSignals(False)
        self.chk_space.setChecked(bool(asr_cfg.get("append_space", False)))

        aud = cfg.get("audio") or {}
        self.spn_gain.setValue(float(aud.get("gain") or 4.0))
        self.chk_agc.setChecked(bool(aud.get("agc", True)))

        self._refresh_model_info(auto_load=False)
        self._select_key(self.selected_key)

    def refresh_status(self):
        running = self.ctrl.running
        self.lbl_hero.setText("运行中" if running else "已停止")
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)

        vr = self.ctrl.voice_role
        if vr:
            self.lbl_bt.setText("已连接" if vr.connected else (vr.note or "连接中…"))
        else:
            self.lbl_bt.setText("未启动")

        if self.ctrl.asr_engine.is_loaded():
            spec = asr.get_spec(self.ctrl.asr_engine.loaded_model_id)
            self.lbl_asr.setText(f"已就绪：{spec.name}")
        else:
            mid = (self.ctrl.cfg.get("asr") or {}).get("model_id") or "qwen3-asr-0.6b-int8"
            if asr.is_model_installed(mid):
                self.lbl_asr.setText("已下载（等待加载）")
            else:
                self.lbl_asr.setText("未下载模型（请到「语音与模型」页下载）")

        kt = self.ctrl.keytap
        if not self.ctrl.cfg.get("keys_enabled", True):
            self.lbl_keys.setText("已关闭")
        elif kt:
            self.lbl_keys.setText("已就绪" if kt.ready else (kt.note or "挂载中…"))
        else:
            self.lbl_keys.setText("未启动")

        adm = "管理员运行中" if elevate.is_admin() else "普通权限"
        tsk = "已配置免弹窗计划任务" if elevate.task_exists() else "未配置计划任务"
        self.lbl_elevate_state.setText(f"{adm} · {tsk}")

    def _on_key_highlight(self, kid: str, down: bool):
        btn = self.pad_buttons.get(kid)
        if not btn:
            return
        btn.setProperty("active", "true" if down else "false")
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _on_asr_result(self, text: str, elapsed: float):
        self.lbl_last_asr.setText(f"[{elapsed:.2f}s] {text}")

    # ---- Hardware & BT ----
    def _save_hw_settings(self):
        self.ctrl.cfg["remote_addr"] = self.edt_addr.text().strip()
        self.ctrl.cfg["keys_enabled"] = self.chk_keys_enabled.isChecked()
        cfg_mod.save_config(self.ctrl.cfg)
        self.ctrl.log("已保存蓝牙/按键映射设置")
        if self.ctrl.running:
            self.ctrl.restart()

    def _run_elevate_setup(self):
        self.btn_elevate.setEnabled(False)
        self.ctrl.log("正在请求一次性 UAC 提权以注册免弹窗计划任务…")

        def work():
            ok, msg = elevate.trigger_uac_setup()
            self.bridge.elevate_done_sig.emit(ok, msg)

        threading.Thread(target=work, daemon=True).start()

    def _on_elevate_done(self, ok: bool, msg: str):
        self.btn_elevate.setEnabled(True)
        self.ctrl.log(msg)
        self.refresh_status()
        if ok:
            QMessageBox.information(self, "免弹窗优化", msg)
        else:
            QMessageBox.warning(self, "免弹窗优化", msg)

    def _create_shortcut(self):
        ok, msg = elevate.create_silent_shortcut()
        self.ctrl.log(msg)
        if ok:
            QMessageBox.information(self, "桌面快捷方式", msg)
        else:
            QMessageBox.warning(self, "桌面快捷方式", msg)

    def _scan_bluetooth(self):
        self.btn_scan_bt.setEnabled(False)
        self.btn_scan_bt.setText("扫描中…")
        self.ctrl.log("正在扫描附近蓝牙设备（请按一下遥控器任意键唤醒它）…")

        def work():
            import asyncio
            import re
            import subprocess
            try:
                seen: dict[str, tuple[str, str, int | None, bool]] = {}
                # 1. Read already-paired Windows BLE devices (they stop advertising once connected)
                try:
                    ps = (
                        'Get-PnpDevice -Class Bluetooth -ErrorAction SilentlyContinue | '
                        'Where-Object { $_.InstanceId -like "BTHLE\\Dev_*" } | '
                        'ForEach-Object { "$($_.FriendlyName)|$($_.InstanceId)" }'
                    )
                    p = subprocess.run(
                        ["powershell", "-NoProfile", "-Command", ps],
                        capture_output=True, text=True, timeout=8,
                        creationflags=0x08000000,
                    )
                    for line in (p.stdout or "").splitlines():
                        if "|" not in line:
                            continue
                        fname, iid = line.split("|", 1)
                        m = re.search(r"BTHLE\\DEV_([0-9A-Fa-f]{12})", iid, re.I)
                        if m:
                            raw = m.group(1).upper()
                            mac = ":".join(raw[i : i + 2] for i in range(0, 12, 2))
                            seen[mac] = (fname.strip() or "已配对蓝牙设备", mac, None, True)
                except Exception:
                    pass

                # 2. Also scan actively advertising BLE devices
                from bleak import BleakScanner
                found = asyncio.run(BleakScanner.discover(timeout=5.0, return_adv=True))
                for dev, adv in found.values():
                    name = (dev.name or getattr(adv, "local_name", None) or "").strip() or "(未命名设备)"
                    rssi = getattr(adv, "rssi", None)
                    mac = dev.address.upper()
                    is_paired = mac in seen
                    if is_paired and name == "(未命名设备)":
                        name = seen[mac][0]
                    seen[mac] = (name, mac, rssi, is_paired)

                items = []
                for name, mac, rssi, is_paired in seen.values():
                    prio = 0 if any(k in name.lower() for k in ("chromecast", "google", "remote", "tv")) else (1 if is_paired else 2)
                    tag = " [已配对]" if is_paired else ""
                    items.append((prio, -(rssi or -999), f"{name}{tag}", mac, rssi))
                items.sort()
                results = [(name, addr, rssi) for _, _, name, addr, rssi in items]
                self.bridge.scan_done_sig.emit(results, "")
            except Exception as e:
                self.bridge.scan_done_sig.emit([], str(e))

        threading.Thread(target=work, daemon=True).start()

    def _on_scan_done(self, results: list, err: str):
        self.btn_scan_bt.setEnabled(True)
        self.btn_scan_bt.setText("扫描遥控器")
        if err:
            self.ctrl.log(f"蓝牙扫描失败：{err}")
            QMessageBox.warning(self, "扫描遥控器", f"蓝牙扫描失败：{err}")
            return
        if not results:
            self.ctrl.log("未扫描到蓝牙设备，请先按一下遥控器任意键再重试")
            QMessageBox.information(self, "扫描遥控器", "未扫描到蓝牙设备，请确认蓝牙已打开并按一下遥控器任意键唤醒后重试。")
            return
        labels = [
            f"{name}  [{addr}]" + (f"  ({rssi} dBm)" if rssi is not None else "")
            for name, addr, rssi in results
        ]
        choice, ok = QInputDialog.getItem(
            self, "选择蓝牙遥控器", "请选择你的 Google TV / Chromecast 遥控器：", labels, 0, False
        )
        if ok and choice:
            idx = labels.index(choice)
            name, addr, _ = results[idx]
            self.edt_addr.setText(addr)
            self.ctrl.log(f"已选择遥控器：{name} [{addr}]")
            self._save_hw_settings()

    def _reset_bluetooth(self):
        self.ctrl.log("正在重置蓝牙电台…")
        def work():
            import asyncio
            try:
                ok, msg = asyncio.run(base_voice.unstick_bluetooth())
                self.ctrl.log(f"蓝牙重置结果：{msg}")
            except Exception as e:
                self.ctrl.log(f"蓝牙重置失败：{e}")
        threading.Thread(target=work, daemon=True).start()

    # ---- ASR & Model Download ----
    def _refresh_model_info(self, auto_load: bool = True):
        mid = self.cmb_model.currentData()
        spec = asr.get_spec(mid)
        self.lbl_model_note.setText(spec.note)
        installed = asr.is_model_installed(mid)
        loaded = self.ctrl.asr_engine.loaded_model_id == mid
        if loaded:
            self.lbl_model_state.setText("已下载且已加载到内存")
        elif installed:
            self.lbl_model_state.setText("已下载到本地，等待加载" if not auto_load else "已下载到本地，正在自动加载…")
        else:
            self.lbl_model_state.setText("未下载")
        self.btn_del_model.setEnabled(installed)
        if installed and not loaded and auto_load:
            self._load_selected_model()

    def _on_dl_started(self, _mid: str):
        self.btn_dl_model.setEnabled(False)
        self.btn_cancel_dl.setEnabled(True)
        self.btn_del_model.setEnabled(False)
        self.btn_save_asr.setEnabled(False)
        self.cmb_model.setEnabled(False)
        self.cmb_provider.setEnabled(False)
        self.prg_dl.setValue(0)
        self.lbl_model_state.setText("正在准备模型（下载/本地量化）…")

    def _start_download(self):
        mid = self.cmb_model.currentData()
        self.ctrl.cfg["asr"]["model_id"] = mid
        cfg_mod.save_config(self.ctrl.cfg)
        self._on_dl_started(mid)
        self.ctrl.ensure_asr_ready_async(mid)

    def _cancel_download(self):
        self.ctrl.cancel_download()

    def _on_dl_progress(self, done: int, total: int, msg: str):
        if total > 0:
            pct = min(100, int(done * 100 / total))
            self.prg_dl.setValue(pct)
            mb_d = done / (1024 * 1024)
            mb_t = total / (1024 * 1024)
            self.lbl_dl_msg.setText(f"{msg} ({mb_d:.1f} / {mb_t:.1f} MB)")
        else:
            self.lbl_dl_msg.setText(msg)

    def _on_dl_done(self, ok: bool, info: str):
        self.btn_dl_model.setEnabled(True)
        self.btn_cancel_dl.setEnabled(False)
        self.btn_save_asr.setEnabled(True)
        self.cmb_model.setEnabled(True)
        self.cmb_provider.setEnabled(True)
        mid = self.cmb_model.currentData()
        self.btn_del_model.setEnabled(asr.is_model_installed(mid))
        if ok:
            self.prg_dl.setValue(100)
            self.lbl_dl_msg.setText("量化模型已就绪并加载")
            self.ctrl.cfg["asr"]["model_id"] = info
            cfg_mod.save_config(self.ctrl.cfg)
            self._refresh_model_info(auto_load=False)
            self.refresh_status()
        else:
            self.lbl_dl_msg.setText(f"失败：{info}")
            # Don't call _refresh_model_info here: it would re-trigger the
            # auto-load and retry forever on persistent failures.
            self.lbl_model_state.setText("已下载到本地，加载失败（重选模型或切换设备可重试）")
            QMessageBox.warning(self, "模型准备", info)

    def _load_selected_model(self):
        mid = self.cmb_model.currentData()
        self.ctrl.cfg["asr"]["model_id"] = mid
        cfg_mod.save_config(self.ctrl.cfg)
        self.btn_save_asr.setEnabled(False)
        self.cmb_model.setEnabled(False)
        self.cmb_provider.setEnabled(False)
        self.lbl_model_state.setText("已下载到本地，正在自动加载…")
        self.lbl_dl_msg.setText("正在加载模型到内存…")

        def work():
            ok, msg = self.ctrl.ensure_asr_loaded()
            self.bridge.status_sig.emit()
            self.bridge.dl_done_sig.emit(ok, mid if ok else msg)

        threading.Thread(target=work, daemon=True).start()

    def _delete_selected_model(self):
        mid = self.cmb_model.currentData()
        if self.ctrl.asr_engine.loaded_model_id == mid:
            self.ctrl.asr_engine.unload()
        asr.delete_model(mid)
        self._refresh_model_info()
        self.refresh_status()

    def _save_asr_settings(self):
        self.ctrl.cfg["asr"]["model_id"] = self.cmb_model.currentData()
        provider = self.cmb_provider.currentData()
        self.ctrl.cfg["asr"]["provider"] = "cpu" if provider == "__unavailable__" else provider
        self.ctrl.cfg["asr"]["append_space"] = self.chk_space.isChecked()
        self.ctrl.cfg["audio"]["gain"] = self.spn_gain.value()
        self.ctrl.cfg["audio"]["agc"] = self.chk_agc.isChecked()
        cfg_mod.save_config(self.ctrl.cfg)
        if self.ctrl.voice_role:
            self.ctrl.voice_role.append_space = self.chk_space.isChecked()
        self._load_selected_model()

    # ---- Keys Mapping ----
    def _select_key(self, kid: str):
        self.selected_key = kid
        for k, btn in self.pad_buttons.items():
            btn.setProperty("selected", "true" if k == kid else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        label = dict(REMOTE_BUTTONS).get(kid, kid)
        self.lbl_edit_key.setText(f"当前按键：{label} ({kid})")
        m = (self.ctrl.cfg.get("keys") or {}).get(kid) or {"type": "key", "value": "", "mods": [], "text": ""}
        t_idx = self.cmb_map_type.findData(m.get("type") or "key")
        self.cmb_map_type.setCurrentIndex(max(0, t_idx))
        self.edt_map_val.setText(str(m.get("value") or ""))
        m_idx = self.cmb_map_mouse.findData(m.get("value") or "wheel_up")
        if m_idx >= 0:
            self.cmb_map_mouse.setCurrentIndex(m_idx)
        self.edt_map_text.setPlainText(str(m.get("text") or ""))
        mods = set(m.get("mods") or [])
        for mk, cb in self.mod_checks.items():
            cb.setChecked(mk in mods)
        self._update_map_fields()

    def _update_map_fields(self):
        t = self.cmb_map_type.currentData()
        is_mouse = t in ("mouse", "holdmouse")
        is_text = t == "text"
        is_combo = t in ("combo", "holdcombo")
        self.edt_map_val.setEnabled(not is_mouse and not is_text)
        self.cmb_map_mouse.setEnabled(is_mouse)
        self.edt_map_text.setEnabled(is_text)
        for cb in self.mod_checks.values():
            cb.setEnabled(is_combo)

    def _save_selected_key(self):
        t = self.cmb_map_type.currentData()
        val = self.cmb_map_mouse.currentData() if t in ("mouse", "holdmouse") else self.edt_map_val.text().strip().upper()
        mods = [mk for mk, cb in self.mod_checks.items() if cb.isChecked()] if t in ("combo", "holdcombo") else []
        text = self.edt_map_text.toPlainText() if t == "text" else ""
        self.ctrl.cfg.setdefault("keys", {})[self.selected_key] = {
            "type": t, "value": val, "mods": mods, "text": text,
        }
        cfg_mod.save_config(self.ctrl.cfg)
        if self.ctrl.keytap:
            self.ctrl.keytap.set_mapping(self.ctrl.cfg["keys"])
        self.ctrl.log(f"已更新按键 [{self.selected_key}] 映射")

    def _clear_selected_key(self):
        self.ctrl.cfg.setdefault("keys", {}).pop(self.selected_key, None)
        cfg_mod.save_config(self.ctrl.cfg)
        if self.ctrl.keytap:
            self.ctrl.keytap.set_mapping(self.ctrl.cfg["keys"])
        self._select_key(self.selected_key)
        self.ctrl.log(f"已清除按键 [{self.selected_key}] 映射")

    def _reset_keys(self):
        self.ctrl.cfg["keys"] = copy.deepcopy(cfg_mod.RECOMMENDED_KEYS)
        cfg_mod.save_config(self.ctrl.cfg)
        if self.ctrl.keytap:
            self.ctrl.keytap.set_mapping(self.ctrl.cfg["keys"])
        self._select_key(self.selected_key)
        self.ctrl.log("已恢复推荐按键映射")

    # ---- Tray & Close ----
    def _on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._show_from_tray()

    def _show_from_tray(self):
        self.showNormal()
        self.activateWindow()

    def _quit_app(self):
        self.ctrl.stop()
        self.tray.hide()
        QApplication.quit()

    def closeEvent(self, event):
        event.ignore()
        self.hide()
        if not self._tray_hinted:
            self._tray_hinted = True
            self.tray.showMessage(
                "VibeMote Desktop",
                "程序已最小化到系统托盘，右键托盘图标可完全退出。",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )


def run_gui():
    app = QApplication([])
    app.setStyleSheet(QSS)
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.show()
    return app.exec()
