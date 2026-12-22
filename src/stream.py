# -*- coding: utf-8 -*-
"""阶段 4：实时音频流 + 在线事件检测

两种音频源，共用同一套检测逻辑：
    MicSource   —— 麦克风实时采集（演示用）
    FileSource  —— 把 wav 当"实时流"回放（没麦克风/要复现时用，也可用于演示）

用法（一般通过 server.py 调用）：
    python src/stream.py                     # 直接在终端看实时事件（不开网页）
    python src/stream.py --replay data/raw/cry_02.wav
"""
import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

from config import HOP_SEC, REPORTS_DIR, SAMPLE_RATE, WIN_SEC
from infer import classify, load_tagger, resolve_map
from pipeline import RULES, STATS, decide, rule_for

HISTORY_SEC = 12.0          # 判定时回溯多少秒的窗口
CLIP_DIR = REPORTS_DIR / "clips"


class Ring:
    """环形缓冲：只保留最近 N 秒音频，供窗口切片与峰值精修使用。"""

    def __init__(self, seconds=HISTORY_SEC + 4.0):
        self.n = int(seconds * SAMPLE_RATE)
        self.data = np.zeros(self.n, dtype=np.float32)

    def push(self, block):
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        n = len(block)
        if n >= self.n:
            self.data[:] = block[-self.n:]
            return
        self.data[:-n] = self.data[n:]
        self.data[-n:] = block

    def tail(self, seconds):
        k = min(int(seconds * SAMPLE_RATE), self.n)
        return self.data[-k:].copy()


class StreamingDetector:
    """把"逐窗推理 + 时序判定"搬到实时流上。

    与离线 pipeline 的区别：
      * 每 0.5 秒只推理一个新窗口，帧记录进 deque；
      * 每次用最近 HISTORY_SEC 秒的帧重新跑一遍 decide()，再按"是否已报过"去重，
        这样滑动窗口里的同一个事件不会被反复推送。
    """

    def __init__(self, tagger=None, labels=None, label_map=None,
                 sensitivity=1.0, force_fallback=False):
        self.ring = Ring()
        self.frames = deque(maxlen=int(HISTORY_SEC / HOP_SEC) + 2)
        self.total = 0                       # 已收到的采样点数（绝对时间基准）
        self.t0 = None                       # 第一条音频的时间戳
        self.next_end = int(WIN_SEC * SAMPLE_RATE)
        self.last_emit = {}                  # {type: 上次报事件的绝对开始时间}
        self.events = []                     # 已报事件（供网页初始化）
        self.tagger, self.labels, self.label_map = tagger, labels, label_map
        self.sensitivity = sensitivity
        self.force_fallback = force_fallback
        self.mode = "model" if tagger is not None else "fallback"
        self.last_state = None
        self.last_scores = {k: 0.0 for k in ("cry", "quarrel", "impact", "machine")}
        # 每次启动清掉上次的片段，避免 evt_0001_* 跨会话重名
        try:
            for old in CLIP_DIR.glob("evt_*.wav"):
                old.unlink()
        except Exception:
            pass

    # ---------------- 内部工具 ----------------
    def _emit(self, evt, abs_start, audio, audio_start_abs):
        """保存事件音频片段并返回给上层的消息体。

        audio：环形缓冲里最近一段音频；audio_start_abs：这段音频在流里的绝对起始时间。
        """
        CLIP_DIR.mkdir(parents=True, exist_ok=True)
        eid = len(self.events) + 1
        clip_path = CLIP_DIR / f"evt_{eid:04d}_{evt['type']}.wav"
        saved = False
        if audio is not None and len(audio):
            try:
                import soundfile as sf
                i0 = int((abs_start + evt["start"] - audio_start_abs) * SAMPLE_RATE)
                i1 = int((abs_start + evt["end"] - audio_start_abs) * SAMPLE_RATE)
                i0 = max(0, min(i0, len(audio) - 1))
                i1 = max(i0 + 1, min(i1, len(audio)))
                seg = audio[i0:i1]
                if seg.size:
                    sf.write(clip_path, seg, SAMPLE_RATE, subtype="PCM_16")
                    saved = True
            except Exception as exc:
                print(f"[片段保存失败] {exc}")

        item = {
            "id": eid,
            "type": evt["type"],
            "label": evt["label"],
            "level": evt["level"],
            "score": evt["score"],
            "start": round(abs_start + evt["start"], 2),
            "end": round(abs_start + evt["end"], 2),
            "duration": evt["duration"],
            "evidence": evt.get("evidence", {}),
            "clip": f"/audio/{eid}" if saved else None,
        }
        self.events.append(item)
        self.last_emit[evt["type"]] = item["start"]
        return item

    # ---------------- 主入口 ----------------
    def feed(self, block, now=None):
        """喂入一块音频，返回 (新事件列表, 状态快照)。

        状态快照每块都返回（电平 50ms 刷新一次，流畅）；
        四类得分只在每 0.5 秒推理一个新窗口时更新，其余时刻沿用上一次的值。
        """
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return [], self.last_state
        if self.t0 is None:
            self.t0 = now if now is not None else time.time()
        self.ring.push(block)
        self.total += block.size

        # 即时电平（不调模型，几乎零成本）
        rms = float(np.sqrt(np.mean(block ** 2)))
        rms_db = 20 * np.log10(rms + 1e-10)
        state = {
            "t": round(self.total / SAMPLE_RATE, 2),
            "rms_db": round(rms_db, 1),
            "level": round(float(min(1.0, max(0.0, 10 ** (rms_db / 20) * 4))), 3),
            "scores": self.last_scores,
            "mode": self.mode,
        }

        new_events = []
        while self.total >= self.next_end:
            window_end = self.next_end
            win_start = window_end - int(WIN_SEC * SAMPLE_RATE)
            win = self.ring.tail(WIN_SEC)
            scores, info = classify(win, SAMPLE_RATE, self.tagger, self.labels,
                                    self.label_map, force_fallback=self.force_fallback)
            abs_start = win_start / SAMPLE_RATE
            self.frames.append({
                "start": abs_start, "end": window_end / SAMPLE_RATE,
                "scores": scores, "features": info["features"], "mode": info["mode"],
            })
            self.last_scores = {k: round(v, 3) for k, v in scores.items()}
            state["scores"] = self.last_scores
            state["window_rms_db"] = round(info["features"]["rms_db"], 1)
            if info.get("veto"):
                state["veto"] = info["veto"]

            # 用最近 HISTORY_SEC 的帧重跑一次判定（帧时间以秒为单位，相对整个流）
            recent = [f for f in self.frames
                      if f["start"] >= abs_start - HISTORY_SEC]
            if recent:
                base = recent[0]["start"]
                local = [{**f, "start": f["start"] - base, "end": f["end"] - base}
                         for f in recent]
                ring_audio = self.ring.tail(HISTORY_SEC + 4.0)
                ring_start_abs = self.total / SAMPLE_RATE - len(ring_audio) / SAMPLE_RATE
                events = decide(local, sensitivity=self.sensitivity, y=None, sr=SAMPLE_RATE)
                for evt in events:
                    abs_s = base + evt["start"]
                    last = self.last_emit.get(evt["type"], -1e9)
                    if abs_s <= last + rule_for(evt["type"])["cooldown"] * 0.5:
                        continue          # 同一个事件已经报过
                    new_events.append(
                        self._emit(evt, base, ring_audio, ring_start_abs))
            self.next_end += int(HOP_SEC * SAMPLE_RATE)

        self.last_state = state
        return new_events, state


# ---------------------------------------------------------------- 音频源
def mic_blocks(device=None, blocksize_ms=50):
    """麦克风实时流：yield float32 单声道块。"""
    import sounddevice as sd

    info = sd.query_devices(device, kind="input")
    native = int(info["default_samplerate"])
    q = deque()

    def cb(indata, frames, t, status):
        if status:
            print(f"[设备警告] {status}")
        q.append(indata[:, 0].copy())

    print(f"[麦克风] {info['name']}  原始采样率 {native}Hz")
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(native, SAMPLE_RATE)
        up, down = SAMPLE_RATE // g, native // g
    except Exception:
        resample_poly, up, down = None, 1, 1

    with sd.InputStream(samplerate=native, channels=1, dtype="float32",
                        device=device, callback=cb, blocksize=0):
        while True:
            while not q:
                time.sleep(0.02)
            block = q.popleft()
            if resample_poly is not None:
                block = resample_poly(block, up, down).astype(np.float32)
            yield block


def file_blocks(path, speed=1.0, blocksize_ms=50, loop=False):
    """把 wav 当作实时流回放：yield float32 单声道块。loop=True 时循环播放（演示用）。"""
    import librosa

    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    n = max(1, int(SAMPLE_RATE * blocksize_ms / 1000))
    print(f"[回放] {Path(path).name}  {len(y) / SAMPLE_RATE:.1f}s  速度 {speed}x"
          f"{'  循环' if loop else ''}")
    while True:
        for i in range(0, len(y), n):
            yield y[i:i + n]
            time.sleep(blocksize_ms / 1000 / max(speed, 1e-6))
        if not loop:
            return
        time.sleep(1.0)          # 循环之间留 1 秒间隔，便于观察


# ---------------------------------------------------------------- 终端模式
def main():
    ap = argparse.ArgumentParser(description="阶段4：实时事件检测（终端模式）")
    ap.add_argument("--replay", help="回放指定 wav 而不是用麦克风")
    ap.add_argument("--speed", type=float, default=1.0, help="回放倍速")
    ap.add_argument("--device", type=int, default=None, help="麦克风设备号")
    ap.add_argument("--fallback-only", action="store_true")
    args = ap.parse_args()

    tagger = labels = label_map = None
    if not args.fallback_only:
        loaded, err = load_tagger()
        if loaded is None:
            print(f"[警告] 模型不可用（{err}），使用信号处理降级路径")
        else:
            tagger, labels = loaded
            label_map, _ = resolve_map(labels, verbose=False)
    det = StreamingDetector(tagger, labels, label_map,
                            force_fallback=args.fallback_only)
    print(f"[模式] {'PANNs 模型 + 信号处理融合' if tagger else '信号处理降级'}")
    print("[提示] Ctrl+C 退出\n")

    blocks = (file_blocks(args.replay, args.speed) if args.replay
              else mic_blocks(args.device))
    try:
        for block in blocks:
            events, state = det.feed(block)
            if state:
                bar = "#" * int(state["level"] * 30)
                print(f"\r{state['t']:6.1f}s 电平 |{bar:<30}| "
                      + " ".join(f"{k[:2]}{v:.2f}" for k, v in state["scores"].items()),
                      end="", flush=True)
            for evt in events:
                print(f"\n  [{evt['level']}] {evt['start']:.2f}s  {evt['label']} "
                      f"（{evt['score']:.2f}，持续 {evt['duration']}s）")
    except KeyboardInterrupt:
        print("\n[结束]")
    print(f"\n共检测到 {len(det.events)} 个事件")


if __name__ == "__main__":
    main()
