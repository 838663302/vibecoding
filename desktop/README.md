# VibeMote Desktop (PySide6 + 本地 ASR + 按键映射)

独立桌面版，不依赖浏览器控制台、不需要 VB-CABLE 虚拟声卡、也不需要安装第三方输入法。

## 功能特点

- **原生 PySide6 界面 + 系统托盘**：支持启动/停止/重启、关闭窗口最小化到托盘。
- **本地 ASR 语音识别（ONNX Runtime / `sherpa-onnx`）**：
  - 下拉可选 `SenseVoice-Small (8bit)`、`Qwen3-ASR-0.6B (8bit)`。
  - 支持界面内在线下载（自动走镜像源并显示进度），模型保存于程序同级 `models/` 目录。
  - 松开遥控器语音键后直接通过 Win32 `SendInput` 打字上屏。
- **完整保留 14 键按键映射**：基于 `frida` + `tap.js`，通用默认键位 + 逐键自定义编辑。
- **目录完全自包含**：`keys.py` / `voice.py` / `i18n.py` / `tap.js` 全部内置在 `desktop\` 内，整个目录可独立拷走运行，不依赖仓库根目录的任何文件。

## 本地运行

```powershell
cd desktop
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

## 打包为 EXE

```powershell
# 推荐：绿色目录版（启动快，models/config.json 均落在 EXE 同级目录）
.venv\Scripts\python.exe build_exe.py

# 或单文件版
.venv\Scripts\python.exe build_exe.py --onefile
```

打包产物位于 `desktop/dist/VibeMoteDesktop/`（或 `desktop/dist/VibeMoteDesktop.exe`）。
