# -*- coding: utf-8 -*-
"""Bluetooth ATVV voice role adapted for local ASR + SendInput text output."""
from __future__ import annotations

import asyncio
import queue
import threading
import time

import paths
import keys
import voice as base_voice

# Ensure frozen PyInstaller EXE resolves tap.js from _MEIPASS
keys.TAP_JS = paths.resource_path("tap.js")


class AsrSinkBuffer:
    """Drop-in replacement for voice.Sink that collects 16kHz mono float32 PCM."""

    MAX_SECONDS = 60

    def __init__(self, gain: float = 4.0, agc: bool = True):
        self.alive = True
        self.gain = float(gain)
        self.use_agc = bool(agc)
        self._lock = threading.Lock()
        self._decoder = base_voice.ImaDecoder()
        self._dc = base_voice.DcBlocker()
        self._hp = base_voice.HighPass(100.0, base_voice.SR_IN)
        self._agc = base_voice.Agc(target=0.45, lo=1.0, hi=10.0)
        self._samples: list[float] = []
        self._max_samples = base_voice.SR_IN * self.MAX_SECONDS

    def reset(self) -> None:
        with self._lock:
            self._decoder.reset()
            self._dc = base_voice.DcBlocker()
            self._hp.reset()
            self._agc = base_voice.Agc(target=0.45, lo=1.0, hi=10.0)
            self._samples.clear()

    def stop(self) -> None:
        self.alive = False

    def feed_adpcm(self, data: bytes) -> None:
        if not data:
            return
        with self._lock:
            pcm = self._decoder.decode(data)
            norm = [s / 32768.0 for s in pcm]
            norm = self._dc.process(norm)
            norm = self._hp.process(norm)
            if self.use_agc:
                norm = self._agc.process(norm)
            else:
                g = self.gain
                norm = [v * g for v in norm]
            # Soft clamp to [-1.0, 1.0]
            clamped = [1.0 if v > 1.0 else (-1.0 if v < -1.0 else v) for v in norm]
            self._samples.extend(clamped)
            if len(self._samples) > self._max_samples:
                del self._samples[: len(self._samples) - self._max_samples]

    def drain(self) -> list[float]:
        with self._lock:
            out = list(self._samples)
            self._samples.clear()
            return out


class VoiceAsrRole(base_voice.VoiceRole):
    """VoiceRole that buffers 16kHz PCM and runs local ASR on release."""

    def __init__(self, on_event, asr_engine, addr: str = "", audio: dict | None = None,
                 append_space: bool = False):
        super().__init__(
            on_event=on_event,
            addr=addr,
            audio=audio,
            voice_spec={"mode": "hold", "key": "", "mods": []},
            relay=False,
        )
        self.asr_engine = asr_engine
        self.append_space = bool(append_space)
        self.sink = AsrSinkBuffer(gain=self.gain, agc=self.agc)
        self._infer_q: queue.Queue[list[float]] = queue.Queue(maxsize=4)
        self._infer_thread: threading.Thread | None = None

    def _new_client(self, dev, timeout):
        client = super()._new_client(dev, timeout)
        orig_start_notify = client.start_notify
        log_fn = self._log

        async def _safe_start_notify(char, callback, **kwargs):
            try:
                return await orig_start_notify(char, callback, **kwargs)
            except Exception as e:
                err_s = str(e)
                uuid_s = getattr(char, "uuid", str(char))
                props = getattr(char, "properties", [])
                log_fn(f"语音：订阅特征 {uuid_s} (props={props}) 失败: {type(e).__name__}: {err_s}")
                if "Write Not Permitted" in err_s or "Insufficient Authentication" in err_s:
                    await asyncio.sleep(0.4)
                    try:
                        return await orig_start_notify(char, callback, **kwargs)
                    except Exception:
                        try:
                            log_fn("语音：尝试触发 BLE 配对加密后重试订阅…")
                            await client.pair()
                        except Exception:
                            pass
                        await asyncio.sleep(0.3)
                        return await orig_start_notify(char, callback, **kwargs)
                raise

        client.start_notify = _safe_start_notify
        return client

    async def _audio_supervisor(self):
        # No virtual audio cable needed in local ASR mode.
        return

    async def _alt_watch(self):
        # No VoiceKey pressed in local ASR mode.
        return

    async def _main(self):
        self._infer_thread = threading.Thread(
            target=self._infer_worker, daemon=True, name="AsrInfer"
        )
        self._infer_thread.start()
        try:
            await super()._main()
        finally:
            try:
                self._infer_q.put_nowait([])
            except queue.Full:
                pass

    def _infer_worker(self):
        while not self.stop_flag.is_set():
            try:
                samples = self._infer_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if not samples:
                if self.stop_flag.is_set():
                    break
                continue
            if not self.asr_engine.is_loaded():
                self._log("语音识别：本地 ASR 模型尚未加载，请先在「语音与模型」页下载并加载模型")
                continue
            t0 = time.perf_counter()
            try:
                text = self.asr_engine.transcribe(samples)
            except Exception as e:
                self._log(f"语音识别失败：{e}")
                continue
            dt = time.perf_counter() - t0
            if not text:
                self._log(f"语音识别：未检测到有效语音（耗时 {dt:.2f}s）")
                continue
            out = text + (" " if self.append_space else "")
            keys.send_text(out)
            self._log(f"语音识别 ({dt:.2f}s) → {text}")
            self._emit("asr", {"text": text, "elapsed": dt})

    def _on_status(self, b: bytes):
        active = getattr(self, "_active", False)
        if b[0] == 0x04 and not active:
            self._active = True
            self.sessions += 1
            self._session_frames = 0
            self.sink.reset()
            self._emit("key", {"id": "voice", "down": True})
            self._log(f"语音：▼ 开始说话（第 {self.sessions} 次会话）")
        elif b[0] == 0x00 and active:
            self._active = False
            self._emit("key", {"id": "voice", "down": False})
            n = self._session_frames
            self._log(f"语音：▲ 结束说话（{n} 帧 ≈ {n / 62.5:.1f}s），开始识别…")
            if n < 12:
                self._log("语音：说话时间过短，已忽略")
                self.sink.drain()
                return
            samples = self.sink.drain()
            try:
                self._infer_q.put_nowait(samples)
            except queue.Full:
                self._log("语音：识别队列繁忙，丢弃本段音频")
        elif b[0] not in (0x00,):
            self._log(f"语音：未识别状态帧 {b.hex()}")
