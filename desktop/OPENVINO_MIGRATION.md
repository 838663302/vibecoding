# VibeMote Desktop · OpenVINO 推理后端改造执行手册

> 本文档面向执行代码改造的 AI Agent / 开发者，目标是把 `desktop/` 目录下的本地 ASR 推理后端从 `sherpa-onnx`（仅 CPU）改造/扩展为 **OpenVINO（支持 Intel CPU 与 Intel 核显 `GPU` 加速，并支持 INT8 / INT4 量化）**，同时保持上层语音采集与 PySide6 界面接口兼容。

---

## 1. 改造目标与约束

1. **核心目标**
   - 使用 **OpenVINO Runtime**（`openvino`）作为本地 ASR 推理引擎，支持在 **Intel CPU** 和 **Intel 核显（`GPU`）** 上运行。
   - 支持模型：`SenseVoice-Small`（8bit / INT8）和 `Qwen3-ASR-0.6B`（8bit / INT8，可选 4bit / INT4）。
   - 模型统一存放在程序同级 `models/<model_id>/` 目录下，支持界面内**在线下载**；若下载的是 ONNX 原版模型或未转换格式，自动转为 OpenVINO IR（`.xml` + `.bin`）或量化权重。
2. **必须保持的兼容性**
   - 不改动根目录的 Web 版文件（`app.py`、`voice.py`、`keys.py`、`profiles.py`、`tap.js`、`web/`）。
   - 保持 `AsrEngine` 的对外接口不变：`load(model_id, num_threads, provider)`、`transcribe(samples_16k: list[float]) -> str`、`is_loaded()`、`unload()`、`loaded_model_id`，使 [desktop/voice_asr.py](file:///c:/Users/azt1szh/Desktop/vibe-mote/desktop/voice_asr.py) 无需大改即可继续工作。
   - `transcribe()` 接收的仍是 **16kHz 单声道归一化 `float32` 样本（`[-1.0, 1.0]`）**。
   - 保持 PyInstaller `--onedir` 打包可用，打包时正确收集 `openvino` 的核心插件 DLL（尤其是 `openvino_intel_gpu_plugin.dll`、`openvino_intel_cpu_plugin.dll`、`plugins.xml`）。

---

## 2. 依赖变更（[desktop/requirements.txt](file:///c:/Users/azt1szh/Desktop/vibe-mote/desktop/requirements.txt)）

1. 移除或设为不再依赖 `sherpa-onnx`。
2. 新增 OpenVINO 相关依赖：
   - `openvino>=2024.6`（核心推理引擎，支持直接读取 `.onnx` 或 OpenVINO IR `.xml/.bin`，并支持 `CPU` / `GPU` 设备）
   - `nncf>=2.14`（可选/按需：仅当需要在本地对大模型进行 INT8/INT4 压缩量化时使用；若直接下载已量化好的 IR/ONNX，可不打入最终 EXE 以减小体积）
   - `numpy>=1.24`（音频张量与特征提取）
   - `kaldi-native-fbank` 或纯 NumPy/SciPy 实现 80 维 Fbank + LFR 特征提取（`SenseVoice-Small` 与 `Qwen3-ASR` 均需要前处理）
   - `sentencepiece` / `tokenizers`（用于读取 `tokens.txt` / `vocab.json` / `tokenizer.json` 解码文本）
3. 保留现有核心依赖：
   - `PySide6-Essentials>=6.7`
   - `bleak==3.0.2`
   - `frida>=17.18,<18`
   - `pyinstaller>=6.10`

> **注意**：在博世内网或国内环境安装时，直接运行 `pip install -r desktop/requirements.txt`（已配置用户级 `pip.ini`），或指定镜像源。

---

## 3. 核心模块改造清单

### 3.1 `desktop/asr.py`：OpenVINO 推理与模型管理

1. **硬件设备枚举（替换原 `directml_available()`）**
   - 使用 `openvino.Core().available_devices` 枚举真实可用的设备：
     - `"CPU"`：始终可用
     - `"GPU"`（或 `"GPU.0"`）：检测到即代表 Intel 核显（UHD / Iris Xe / Arc）可用
     - `"NPU"`（可选）：若机器带 Intel AI Boost NPU 且列表包含 `"NPU"`，也可暴露为选项
   - 提供函数 `ov_available_devices() -> list[tuple[str, str]]`，返回 `(device_id, display_name)`，供界面下拉框动态填充（用 `Core().get_property(dev, "FULL_DEVICE_NAME")` 获取真实核显名称）。

2. **模型目录与格式（`MODEL_CATALOG`）**
   - 保留 `sensevoice-small-int8` 和 `qwen3-asr-0.6b-int8`（可按需增加 `qwen3-asr-0.6b-int4` OpenVINO 压缩版）。
   - **两种合法的本地模型来源**：
     - **方式 A（推荐，直接复用 ONNX 量化权重）**：OpenVINO `Core().read_model("model.int8.onnx")` 可以**直接读取 `.onnx` 文件并编译到 `CPU` 或 `GPU`**，或者在首次下载后用 `openvino.save_model(ov_model, "model.xml")` 转存为 `.xml/.bin` 以加快后续启动编译速度（`GPU` 设备建议开启 `CACHE_DIR` 缓存编译后的核显 kernel，避免每次启动重新编译耗时）。
     - **方式 B（直接下载 OpenVINO IR 权重）**：如从 HuggingFace / ModelScope 下载已导出并量化好的 OpenVINO IR（`*.xml` + `*.bin`）。
   - 统一存放在 `models/<model_id>/` 下。

3. **前后处理管线（关键！）**
   - 脱离 `sherpa-onnx` 后，必须在 Python 中实现对应模型的前处理与后处理：
     - **SenseVoice-Small**：
       1. 对 `16kHz` PCM 计算 80 维 Kaldi Fbank（25ms 窗长，10ms 帧移，Hamming 窗，dither=0）；
       2. LFR 拼帧（`m=7, n=6`）+ CMVN 均值方差归一化（从模型目录读取 `am.mvn` 或内置参数，注意 `sherpa-onnx` 导出的 `model.int8.onnx` 已将 CMVN 固化或包含在元数据中，改造前务必先用 `Core().read_model()` 检查其 `inputs` 形状与名字）；
       3. 构造 `language`、`textnorm`（ITN）输入张量，送入 OpenVINO `CompiledModel` 推理；
       4. 对输出 `logits` 做 CTC Greedy Decode（去重 + 去 blank id=0），查 `tokens.txt` 拼接文本，正则清理 `<|...|>` 标签。
     - **Qwen3-ASR-0.6B**：
       1. 按模型结构依次调用 `conv_frontend` + `encoder`（提取音频隐层特征）和带 `KV-Cache` 的 `decoder`（自回归循环生成 token id 直到 `EOS`）；
       2. 使用 `vocab.json` / `tokenizer.json` 解码出最终文本。
       3. 若 `GPU`（核显）编译动态 shape 失败，捕获异常后在 `AsrEngine.load()` 中安全回退到 `CPU`（或为核显固定/限制最大输入帧长并设置 `ov.properties.cache_dir`）。

4. **`AsrEngine` 接口实现要点**
   - 初始化单例 `ov_core = openvino.Core()`，并设置缓存目录：
     `ov_core.set_property({"CACHE_DIR": os.path.join(paths.MODELS_DIR, "_ov_cache")})`
     （核显首次编译模型约需数秒，开启 `CACHE_DIR` 后第二次启动秒开）。
   - `load(model_id, num_threads=4, provider="cpu") -> str`：
     - `provider` 映射：`"cpu"` → `"CPU"`，`"gpu"` / `"directml"` → `"GPU"`（若 `"GPU"` 不在 `ov_core.available_devices` 或编译失败，自动回退 `"CPU"` 并返回 `"cpu"`）。
     - 对 `CPU` 设备传入 `{"INFERENCE_NUM_THREADS": threads}`；对 `GPU` 设备传入 `{"PERFORMANCE_HINT": "LATENCY"}`。

---

### 3.2 `desktop/gui.py`：界面设备选项与状态同步

1. **更新推理设备下拉框（`cmb_provider`）**
   - 将原来的 `CPU` / `DirectML` 替换为 OpenVINO 真实设备探测结果：
     - `("CPU", "CPU：<处理器名称>")`
     - `("GPU", "Intel 核显：<GPU名称> (OpenVINO GPU)")`（当检测到 OpenVINO `GPU` 可用时启用；否则禁用并提示未检测到兼容 GPU）。
2. **保留现有的加载状态与防重入保护**
   - 保留 `cmb_model.blockSignals(True)`、`auto_load=False` 初始化机制以及加载期间禁用控件的逻辑，防止界面卡在“正在加载模型到内存…”。
   - 首次选核显加载时，在 `lbl_dl_msg` 提示 `"正在为核显编译模型（首次约需数秒，后续自动走缓存）…"`。

---

### 3.3 `desktop/config.py`：默认配置兼容

- 将 `DEFAULT_CONFIG["asr"]["provider"]` 保持 `"cpu"`（或 `"gpu"`），并在 `_merge_defaults()` 中将旧配置里的 `"directml"` 自动平滑映射为 `"gpu"`（若可用）或 `"cpu"`。

---

### 3.4 `desktop/build_exe.py`：PyInstaller 打包适配

- 去掉 `--hidden-import sherpa_onnx` 和 `--collect-all sherpa_onnx`。
- 添加 OpenVINO 收集参数：
  - `--collect-all openvino`（确保 `openvino_intel_cpu_plugin.dll`、`openvino_intel_gpu_plugin.dll`、`plugins.xml`、`tbb*.dll` 等全部打入 `dist/VibeMoteDesktop/_internal`）。
  - 若使用 `kaldi-native-fbank` / `tokenizers`，同步确保其二进制扩展被正确收集。

---

## 4. 改造执行步骤（供 Agent 按顺序执行）

1. **检查当前环境与模型输入签名**：
   - 使用 `C:\Users\azt1szh\.conda\envs\vibecoding\python.exe` 安装 `openvino` 与相关前处理库。
   - 若 `desktop/models/sensevoice-small-int8` 已存在，先用脚本打印其 ONNX 模型的 `input` / `output` 名称、dtype、shape 与自定义 metadata，确认特征提取与输入格式。
2. **实现 `desktop/asr.py` 的 OpenVINO 后端**：
   - 先完整跑通 `SenseVoice-Small` 在 OpenVINO `CPU` 与 `GPU` 上的推理脚本（用一段 16kHz 测试音频验证识别文字正确）。
   - 再实现 `Qwen3-ASR-0.6B` 的 OpenVINO 推理流水线并验证。
3. **更新 `desktop/gui.py` 与 `desktop/config.py`**：
   - 接入 `ov_available_devices()` 到 `cmb_provider`，确认切换 `CPU` / `Intel 核显 (GPU)` 时模型加载流畅且状态文本正确更新。
4. **更新 `desktop/requirements.txt` 与 `desktop/build_exe.py`**。
5. **端到端验证**：
   - 分别用 `CPU` 和 `GPU`（Intel 核显）加载模型并执行一次 `transcribe()` 验证；
   - 运行 `py_compile` 检查所有 `.py` 文件无语法错误；
   - 启动 `desktop/main.py` 验证 UI 无报错、状态正常刷新。
