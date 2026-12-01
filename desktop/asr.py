# -*- coding: utf-8 -*-
"""Local ASR engine: ModelScope download -> OpenVINO IR + NNCF INT8/INT4 -> transformers + OpenVINO GPU/CPU."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

import paths

_HW_CACHE: dict[str, str] = {}
_OV_CORE: Optional[object] = None
_OV_CORE_LOCK = threading.Lock()
_OV_DEVICES_CACHE: Optional[list[tuple[str, str]]] = None
_OV_CACHE_DIR = os.path.join(paths.MODELS_DIR, "_ov_cache")


def hw_cpu_name() -> str:
    if "cpu" not in _HW_CACHE:
        name = ""
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
        _HW_CACHE["cpu"] = name
    return _HW_CACHE["cpu"]


def _ov_core():
    global _OV_CORE
    with _OV_CORE_LOCK:
        if _OV_CORE is None:
            import openvino as ov
            core = ov.Core()
            try:
                os.makedirs(_OV_CACHE_DIR, exist_ok=True)
                core.set_property({"CACHE_DIR": _OV_CACHE_DIR})
            except Exception:
                pass
            _OV_CORE = core
        return _OV_CORE


def ov_available_devices() -> list[tuple[str, str]]:
    """Return usable OpenVINO devices as (provider_id, display_name)."""
    global _OV_DEVICES_CACHE
    if _OV_DEVICES_CACHE is not None:
        return list(_OV_DEVICES_CACHE)
    devices: list[tuple[str, str]] = []
    try:
        core = _ov_core()
        available = [str(d) for d in core.available_devices]
        cpu_name = hw_cpu_name() or "CPU"
        devices.append(("cpu", f"CPU：{cpu_name}"))
        if any(d == "GPU" or d.startswith("GPU.") for d in available):
            gpu_dev = "GPU" if "GPU" in available else sorted(
                d for d in available if d.startswith("GPU.")
            )[0]
            try:
                full = str(core.get_property(gpu_dev, "FULL_DEVICE_NAME")).strip()
            except Exception:
                full = ""
            devices.append(("gpu", f"Intel 核显：{full or 'Intel GPU'} (OpenVINO GPU)"))
    except Exception:
        devices = [("cpu", "CPU")]
    _OV_DEVICES_CACHE = devices
    return list(devices)


def _ov_device_props(device: str, threads: int) -> dict:
    if device == "CPU":
        return {"INFERENCE_NUM_THREADS": max(1, int(threads or 4))}
    if device == "GPU":
        return {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}
    return {}


def _provider_to_device(provider: str) -> str:
    p = (provider or "cpu").strip().lower()
    if p in ("gpu", "directml"):
        return "GPU"
    return "CPU"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    quant_bits: int
    repo_id: str
    size_hint: str
    note: str


MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen3-asr-0.6b-int8",
        name="Qwen3-ASR-0.6B (8bit / INT8)",
        quant_bits=8,
        repo_id="Qwen/Qwen3-ASR-0.6B",
        size_hint="~900 MB",
        note="推荐：魔搭下载原版 Qwen3-ASR-0.6B 后本地转为 OpenVINO INT8，精度与速度均衡。",
    ),
    ModelSpec(
        id="qwen3-asr-0.6b-int4",
        name="Qwen3-ASR-0.6B (4bit / INT4)",
        quant_bits=4,
        repo_id="Qwen/Qwen3-ASR-0.6B",
        size_hint="~550 MB",
        note="轻量：本地 NNCF 4bit 权重量化，磁盘和核显内存占用更低。",
    ),
)

CATALOG_MAP = {m.id: m for m in MODEL_CATALOG}

_REQUIRED_IR_FILES = (
    "audio_conv.xml",
    "audio_conv.bin",
    "audio_enc.xml",
    "audio_enc.bin",
    "text_dec.xml",
    "text_dec.bin",
    "embed_tokens.npy",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "config.json",
)


def get_spec(model_id: str) -> ModelSpec:
    return CATALOG_MAP.get(model_id) or MODEL_CATALOG[0]


def model_dir(model_id: str) -> str:
    return os.path.join(paths.MODELS_DIR, model_id)


def is_model_installed(model_id: str) -> bool:
    spec = get_spec(model_id)
    d = model_dir(spec.id)
    return os.path.isdir(d) and all(os.path.isfile(os.path.join(d, f)) for f in _REQUIRED_IR_FILES)


def delete_model(model_id: str) -> None:
    d = model_dir(model_id)
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)


def _export_and_quantize(
    raw_dir: str,
    target_dir: str,
    quant_bits: int,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> None:
    """Convert ModelScope Qwen3-ASR-0.6B to OpenVINO IR + NNCF INT8/INT4 weights."""
    import nncf
    import openvino as ov
    import torch
    import torch.nn.functional as F
    from qwen3_asr_hf.configuration_qwen3_asr import Qwen3ASRConfig
    from qwen3_asr_hf.modeling_qwen3_asr import (
        Qwen3ASRForConditionalGeneration,
        apply_rotary_pos_emb,
        repeat_kv,
    )

    if on_progress:
        on_progress(0, 0, "正在加载原版 PyTorch 权重准备转换…")

    cfg = Qwen3ASRConfig.from_pretrained(raw_dir)
    cfg.thinker_config.text_config._attn_implementation = "eager"
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        raw_dir, config=cfg, torch_dtype=torch.float32
    ).eval()
    thinker = model.thinker
    ae = thinker.audio_tower

    stage_dir = target_dir + ".staging"
    shutil.rmtree(stage_dir, ignore_errors=True)
    os.makedirs(stage_dir, exist_ok=True)

    try:
        # 1. Audio Conv Frontend
        if on_progress:
            on_progress(15, 100, "正在导出并量化 Audio Conv Frontend…")

        class _ConvWrap(torch.nn.Module):
            def __init__(self, enc):
                super().__init__()
                self.enc = enc

            def forward(self, x):
                x = F.gelu(self.enc.conv2d1(x))
                x = F.gelu(self.enc.conv2d2(x))
                x = F.gelu(self.enc.conv2d3(x))
                b, c, f, tt = x.size()
                x = self.enc.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, tt, c * f))
                pe = self.enc.positional_embedding.positional_embedding[: x.shape[1], :].unsqueeze(0).to(x.dtype)
                return x + pe

        ov_conv = ov.convert_model(_ConvWrap(ae).eval(), example_input=torch.randn(1, 1, 128, 100))
        ov_conv.inputs[0].get_node().set_partial_shape(ov.PartialShape([-1, 1, 128, -1]))
        ov_conv.validate_nodes_and_infer_types()
        ov_conv = nncf.compress_weights(ov_conv, mode=nncf.CompressWeightsMode.INT8_SYM)
        ov.save_model(ov_conv, os.path.join(stage_dir, "audio_conv.xml"))

        # 2. Audio Transformer Encoder
        if on_progress:
            on_progress(35, 100, "正在导出并量化 Audio Encoder…")

        class _EncWrap(torch.nn.Module):
            def __init__(self, enc):
                super().__init__()
                self.layers = enc.layers
                self.ln_post = enc.ln_post
                self.proj1 = enc.proj1
                self.act = enc.act
                self.proj2 = enc.proj2

            def forward(self, hidden_states, attention_mask):
                # hidden_states: [1, T, D], attention_mask: [1, 1, T, T]
                x = hidden_states.squeeze(0)
                mask = attention_mask.squeeze(0).squeeze(0)
                for layer in self.layers:
                    residual = x
                    x = layer.self_attn_layer_norm(x)
                    attn = layer.self_attn
                    seq_len, _ = x.size()
                    q = attn.q_proj(x).view(seq_len, attn.num_heads, attn.head_dim).transpose(0, 1)
                    k = attn.k_proj(x).view(seq_len, attn.num_heads, attn.head_dim).transpose(0, 1)
                    v = attn.v_proj(x).view(seq_len, attn.num_heads, attn.head_dim).transpose(0, 1)
                    scores = torch.matmul(q, k.transpose(-2, -1)) * attn.scaling + mask
                    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
                    ctx = torch.matmul(probs, v).transpose(0, 1).contiguous().view(seq_len, -1)
                    x = residual + attn.out_proj(ctx)
                    residual = x
                    x = layer.final_layer_norm(x)
                    x = layer.activation_fn(layer.fc1(x))
                    x = residual + layer.fc2(x)
                x = self.ln_post(x)
                x = self.proj2(self.act(self.proj1(x)))
                return x

        d_enc = cfg.thinker_config.audio_config.d_model
        ov_enc = ov.convert_model(
            _EncWrap(ae).eval(),
            example_input=(torch.randn(1, 26, d_enc), torch.zeros(1, 1, 26, 26)),
        )
        ov_enc.inputs[0].get_node().set_partial_shape(ov.PartialShape([1, -1, d_enc]))
        ov_enc.inputs[1].get_node().set_partial_shape(ov.PartialShape([1, 1, -1, -1]))
        ov_enc.validate_nodes_and_infer_types()
        ov_enc = nncf.compress_weights(ov_enc, mode=nncf.CompressWeightsMode.INT8_SYM)
        ov.save_model(ov_enc, os.path.join(stage_dir, "audio_enc.xml"))

        # 3. Text Decoder with explicit KV-Cache
        if on_progress:
            on_progress(60, 100, f"正在导出并量化 Text Decoder ({quant_bits}bit)…")

        class _DecWrap(torch.nn.Module):
            def __init__(self, th):
                super().__init__()
                self.layers = th.model.layers
                self.norm = th.model.norm
                self.rotary_emb = th.model.rotary_emb
                self.lm_head = th.lm_head

            def forward(self, inputs_embeds, attention_mask, position_ids, *past_kv):
                pos_emb = self.rotary_emb(inputs_embeds, position_ids)
                cos, sin = pos_emb
                hidden = inputs_embeds
                present = []
                for i, layer in enumerate(self.layers):
                    pk, pv = past_kv[2 * i], past_kv[2 * i + 1]
                    residual = hidden
                    hidden = layer.input_layernorm(hidden)
                    attn = layer.self_attn
                    bsz, q_len, _ = hidden.size()
                    q = attn.q_norm(attn.q_proj(hidden).view(bsz, q_len, -1, attn.head_dim)).transpose(1, 2)
                    k = attn.k_norm(attn.k_proj(hidden).view(bsz, q_len, -1, attn.head_dim)).transpose(1, 2)
                    v = attn.v_proj(hidden).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    k = torch.cat([pk, k], dim=2)
                    v = torch.cat([pv, v], dim=2)
                    present.extend([k, v])
                    k_rep = repeat_kv(k, attn.num_key_value_groups)
                    v_rep = repeat_kv(v, attn.num_key_value_groups)
                    w = torch.matmul(q, k_rep.transpose(2, 3)) * attn.scaling + attention_mask
                    w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
                    attn_out = torch.matmul(w, v_rep).transpose(1, 2).contiguous().view(bsz, q_len, -1)
                    hidden = residual + attn.o_proj(attn_out)
                    residual = hidden
                    hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))
                hidden = self.norm(hidden)
                logits = self.lm_head(hidden[:, -1:, :])
                return (logits, *present)

        tc = cfg.thinker_config.text_config
        nl = tc.num_hidden_layers
        nkv = tc.num_key_value_heads
        hdim = tc.head_dim
        hs = tc.hidden_size
        ex_in = (
            torch.randn(1, 4, hs),
            torch.zeros(1, 1, 4, 7),
            torch.zeros(3, 1, 4, dtype=torch.long),
            *[torch.randn(1, nkv, 3, hdim) for _ in range(2 * nl)],
        )
        ov_dec = ov.convert_model(_DecWrap(thinker).eval(), example_input=ex_in)
        ov_dec.inputs[0].get_node().set_partial_shape(ov.PartialShape([1, -1, hs]))
        ov_dec.inputs[1].get_node().set_partial_shape(ov.PartialShape([1, 1, -1, -1]))
        ov_dec.inputs[2].get_node().set_partial_shape(ov.PartialShape([3, 1, -1]))
        for i in range(2 * nl):
            ov_dec.inputs[3 + i].get_node().set_partial_shape(ov.PartialShape([1, nkv, -1, hdim]))
        ov_dec.validate_nodes_and_infer_types()

        if quant_bits == 4:
            ov_dec = nncf.compress_weights(ov_dec, mode=nncf.CompressWeightsMode.INT4_SYM, group_size=128)
        else:
            ov_dec = nncf.compress_weights(ov_dec, mode=nncf.CompressWeightsMode.INT8_SYM)
        ov.save_model(ov_dec, os.path.join(stage_dir, "text_dec.xml"))

        # 4. Save embed_tokens & tokenizer/preprocessor assets
        if on_progress:
            on_progress(90, 100, "正在保存词表与配置文件…")
        emb = thinker.get_input_embeddings().weight.detach().cpu().to(torch.float16).numpy()
        np.save(os.path.join(stage_dir, "embed_tokens.npy"), emb)

        for fn in (
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "config.json",
            "generation_config.json",
            "chat_template.json",
        ):
            src = os.path.join(raw_dir, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(stage_dir, fn))

        shutil.rmtree(target_dir, ignore_errors=True)
        os.replace(stage_dir, target_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def download_model(
    model_id: str,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    cancel_flag: Optional[threading.Event] = None,
) -> str:
    """Download original Qwen3-ASR-0.6B from ModelScope and quantize locally to OpenVINO IR."""
    from modelscope.hub.snapshot_download import snapshot_download

    spec = get_spec(model_id)
    os.makedirs(paths.MODELS_DIR, exist_ok=True)
    target_dir = model_dir(spec.id)
    raw_dir = os.path.join(paths.MODELS_DIR, "_raw_qwen3_asr")

    if cancel_flag and cancel_flag.is_set():
        raise InterruptedError("下载已取消")

    if on_progress:
        on_progress(5, 100, f"正在从魔搭社区下载 {spec.repo_id} 原版模型…")

    snapshot_download(spec.repo_id, local_dir=raw_dir)

    if cancel_flag and cancel_flag.is_set():
        raise InterruptedError("下载已取消")

    _export_and_quantize(raw_dir, target_dir, spec.quant_bits, on_progress=on_progress)

    # Clean raw PyTorch weights after successful conversion
    shutil.rmtree(raw_dir, ignore_errors=True)

    if on_progress:
        on_progress(100, 100, "模型下载与本地量化完成")
    return target_dir


def ensure_model_ready(
    model_id: str,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    cancel_flag: Optional[threading.Event] = None,
) -> str:
    spec = get_spec(model_id)
    if is_model_installed(spec.id):
        return model_dir(spec.id)
    return download_model(spec.id, on_progress=on_progress, cancel_flag=cancel_flag)


class AsrEngine:
    """Thread-safe OpenVINO + transformers ASR inference engine."""

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded_id = ""
        self._loaded_threads = 0
        self._loaded_provider = ""
        self._conv = None
        self._enc = None
        self._dec = None
        self._embed = None
        self._tokenizer = None
        self._feat_ext = None
        self._cfg: dict = {}

    @property
    def loaded_model_id(self) -> str:
        with self._lock:
            return self._loaded_id

    def is_loaded(self) -> bool:
        with self._lock:
            return self._dec is not None

    def unload(self) -> None:
        with self._lock:
            self._conv = None
            self._enc = None
            self._dec = None
            self._embed = None
            self._tokenizer = None
            self._feat_ext = None
            self._loaded_id = ""

    def load(self, model_id: str, num_threads: int = 4, provider: str = "cpu") -> str:
        from transformers import Qwen2Tokenizer, WhisperFeatureExtractor

        spec = get_spec(model_id)
        if not is_model_installed(spec.id):
            raise FileNotFoundError(f"量化模型 {spec.name} 尚未就绪。")

        d = model_dir(spec.id)
        threads = max(1, int(num_threads or 4))
        prov = (provider or "cpu").strip().lower()
        target_dev = _provider_to_device(prov)

        with self._lock:
            if (
                self._dec is not None
                and self._loaded_id == spec.id
                and self._loaded_threads == threads
                and self._loaded_provider == prov
            ):
                return self._loaded_provider

            core = _ov_core()
            available = {str(x) for x in core.available_devices}
            if target_dev == "GPU" and not any(x == "GPU" or x.startswith("GPU.") for x in available):
                target_dev = "CPU"
                prov = "cpu"

            def _compile_all(dev: str):
                props = _ov_device_props(dev, threads)
                c_conv = core.compile_model(os.path.join(d, "audio_conv.xml"), dev, props)
                c_enc = core.compile_model(os.path.join(d, "audio_enc.xml"), dev, props)
                c_dec = core.compile_model(os.path.join(d, "text_dec.xml"), dev, props)
                return c_conv, c_enc, c_dec

            try:
                c_conv, c_enc, c_dec = _compile_all(target_dev)
            except Exception:
                if target_dev != "CPU":
                    target_dev = "CPU"
                    prov = "cpu"
                    c_conv, c_enc, c_dec = _compile_all("CPU")
                else:
                    raise

            with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
                cfg = json.load(f)

            self._conv = c_conv
            self._enc = c_enc
            self._dec = c_dec
            self._embed = np.load(os.path.join(d, "embed_tokens.npy"), mmap_mode="r")
            self._tokenizer = Qwen2Tokenizer.from_pretrained(d)
            self._feat_ext = WhisperFeatureExtractor.from_pretrained(d)
            self._cfg = cfg
            self._loaded_id = spec.id
            self._loaded_threads = threads
            self._loaded_provider = prov
            return prov

    def _encode_audio(self, samples_16k: np.ndarray) -> np.ndarray:
        """Extract Whisper log-mel features and run OpenVINO audio_conv + audio_enc."""
        feat = self._feat_ext(
            samples_16k, sampling_rate=16000, return_tensors="np", truncation=False, padding=False
        )
        mel = feat["input_features"][0].astype(np.float32)  # [128, T]
        t_len = mel.shape[1]
        th_cfg = self._cfg["thinker_config"]
        ac = th_cfg["audio_config"]
        chunk_size = int(ac.get("n_window", 50)) * 2  # 100
        n_win_infer = int(ac.get("n_window_infer", 800))

        # Split mel into chunks of <= chunk_size
        chunks = []
        chunk_out_lens = []
        for start in range(0, t_len, chunk_size):
            c = mel[:, start : start + chunk_size]
            cl = c.shape[1]
            if cl < chunk_size:
                pad = np.zeros((128, chunk_size - cl), dtype=np.float32)
                c = np.concatenate([c, pad], axis=1)
            chunks.append(c)
            # CNN 3x stride-2 downsampling output length
            l1 = (cl - 1) // 2 + 1
            l2 = (l1 - 1) // 2 + 1
            l3 = (l2 - 1) // 2 + 1
            chunk_out_lens.append(l3)

        x_conv = np.stack(chunks, axis=0)[:, None, :, :]  # [N, 1, 128, 100]
        # 新版 OpenVINO 的 ov.Tensor 不支持 slice 索引，先转成 numpy 再切片
        conv_out = np.asarray(self._conv([x_conv])[0])  # [N, max_t_out, 896]

        # Gather valid frames
        valid = [conv_out[i, : chunk_out_lens[i], :] for i in range(len(chunks))]
        hidden = np.concatenate(valid, axis=0)[None, :, :].astype(np.float32)  # [1, total_t, 896]
        total_t = hidden.shape[1]

        # Block-diagonal attention mask for audio_enc
        win_after = ((chunk_size - 1) // 2 + 1)
        win_after = ((win_after - 1) // 2 + 1)
        win_after = ((win_after - 1) // 2 + 1) * (n_win_infer // chunk_size)
        mask = np.full((1, 1, total_t, total_t), -1e4, dtype=np.float32)
        for s in range(0, total_t, win_after):
            e = min(total_t, s + win_after)
            mask[0, 0, s:e, s:e] = 0.0

        audio_embeds = np.asarray(self._enc([hidden, mask])[0])  # [total_t, 1024]
        return audio_embeds.astype(np.float32)

    def transcribe(self, samples_16k: list[float]) -> str:
        if not samples_16k:
            return ""
        with self._lock:
            if self._dec is None:
                raise RuntimeError("ASR 模型尚未加载")

            arr = np.asarray(samples_16k, dtype=np.float32)
            audio_embeds = self._encode_audio(arr)
            n_audio = audio_embeds.shape[0]

            th_cfg = self._cfg["thinker_config"]
            tc = th_cfg["text_config"]
            audio_token_id = int(th_cfg.get("audio_token_id", 151676))
            nl = int(tc["num_hidden_layers"])
            nkv = int(tc["num_key_value_heads"])
            hdim = int(tc["head_dim"])

            prompt = (
                "<|im_start|>system\n<|im_end|>\n"
                "<|im_start|>user\n<|audio_start|>"
                + "<|audio_pad|>" * n_audio
                + "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            )
            input_ids = self._tokenizer.encode(prompt, add_special_tokens=False)
            seq_len = len(input_ids)
            ids_np = np.asarray(input_ids, dtype=np.int64)
            inputs_embeds = self._embed[ids_np].astype(np.float32)[None, :, :]  # [1, seq_len, 1024]

            # Replace <|audio_pad|> positions with audio_embeds
            pad_mask = ids_np == audio_token_id
            inputs_embeds[0, pad_mask, :] = audio_embeds[: int(pad_mask.sum()), :]

            # Prefill
            causal = np.triu(np.full((1, 1, seq_len, seq_len), -1e4, dtype=np.float32), k=1)
            pos_ids = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, None, :], (3, 1, seq_len)).copy()
            empty_kv = [np.zeros((1, nkv, 0, hdim), dtype=np.float32) for _ in range(2 * nl)]

            outs = self._dec([inputs_embeds, causal, pos_ids, *empty_kv])
            logits = np.asarray(outs[0])
            # 新版 OpenVINO 的结果容器不支持切片（outs[1:] 会报 Unknown key type: slice），按整数索引取
            kv = [np.asarray(outs[i]) for i in range(1, len(outs))]

            eos_ids = {int(self._tokenizer.eos_token_id or 151645), 151643, 151645}
            gen_ids: list[int] = []
            cur_len = seq_len

            for _ in range(256):
                next_id = int(np.argmax(logits[0, -1, :]))
                if next_id in eos_ids:
                    break
                gen_ids.append(next_id)
                nxt_emb = self._embed[np.asarray([next_id], dtype=np.int64)].astype(np.float32)[None, :, :]
                nxt_mask = np.zeros((1, 1, 1, cur_len + 1), dtype=np.float32)
                nxt_pos = np.full((3, 1, 1), cur_len, dtype=np.int64)
                outs = self._dec([nxt_emb, nxt_mask, nxt_pos, *kv])
                logits = np.asarray(outs[0])
                kv = [np.asarray(outs[i]) for i in range(1, len(outs))]
                cur_len += 1

            text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)

        # Qwen3-ASR outputs "language <lang><asr_text>actual text"
        if "<asr_text>" in text:
            text = text.split("<asr_text>", 1)[1]
        text = re.sub(r"<\|[^|]+\|>", "", text).strip()
        return text
