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
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from backbones import load_backbone
from config import BACKBONE, HOP_SEC, REPORTS_DIR, SAMPLE_RATE, WIN_SEC
from infer import EVENT_KEYS, classify, resolve_map
from pipeline import TRANSIENT_KEYS, decide_transients, rule_for
from policy import PolicyEngine

import calibration

# 麦克风设备探测结果的全局记录（供 /api/status 展示，方便用户自查）
# 为什么要把这个暴露出去：之前"什么都识别不出来"排查了半天，
# 最后发现是服务进程选了一个 -101dBFS 的静音设备。
# 如果界面上能直接看到"当前设备 + 探测电平"，用户自己就能发现异常。
_DEVICE_INFO = {"index": None, "name": None, "probe_db": None}

# 重采样参数（设备采样率 -> 16kHz）。抽成全局是因为可能中途换设备。
_RES = {"fn": None, "up": 1, "down": 1}


def _update_resampler(native: int):
    """按设备采样率准备重采样函数。"""
    try:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(native, SAMPLE_RATE)
        _RES["fn"] = resample_poly
        _RES["up"] = SAMPLE_RATE // g
        _RES["down"] = native // g
    except Exception:
        _RES["fn"] = None
        _RES["up"] = _RES["down"] = 1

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
      * 持续型事件走有状态的 PolicyEngine（状态机 + N-of-M + 滞回 + 仲裁），
        确认即推送，不再每次用 12 秒历史从头重算；
      * 瞬态事件（撞击/玻璃/敲门）仍在最近 HISTORY_SEC 帧上做逐峰检测并去重。
    """

    def __init__(self, backbone=None, label_map=None,
                 sensitivity=1.0, force_fallback=False, backbone_kind=None):
        self.ring = Ring()
        self.frames = deque(maxlen=int(HISTORY_SEC / HOP_SEC) + 2)
        self.total = 0                       # 已收到的采样点数（绝对时间基准）
        self.t0 = None                       # 第一条音频的时间戳
        self.next_end = int(WIN_SEC * SAMPLE_RATE)
        self.last_emit = {}                  # {type: 上次报事件的绝对开始时间}
        self.events = []                     # 已报事件（供网页初始化）
        self.backbone, self.label_map = backbone, label_map
        self.backbone_kind = backbone_kind
        self.sensitivity = sensitivity
        self.force_fallback = force_fallback
        self.mode = ("model" if backbone is not None else "fallback")
        self.backend = "dsp"
        self.last_state = None
        self.last_scores = {k: 0.0 for k in EVENT_KEYS}
        self.policy = PolicyEngine(sensitivity=sensitivity, emit_mode="confirm")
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
        if evt.get("color"):
            item["color"] = evt["color"]
        self.events.append(item)
        self.last_emit[evt["type"]] = item["start"]
        return item

    # ---------------- 主入口 ----------------
    def feed(self, block, now=None):
        """喂入一块音频，返回 (新事件列表, 状态快照)。

        状态快照每块都返回（电平 50ms 刷新一次，流畅）；
        各类得分只在每 0.5 秒推理一个新窗口时更新，其余时刻沿用上一次的值。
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
            scores, info = classify(win, SAMPLE_RATE, self.backbone,
                                    self.label_map,
                                    force_fallback=self.force_fallback,
                                    backbone_kind=self.backbone_kind)
            abs_start = win_start / SAMPLE_RATE
            frame = {
                "start": abs_start, "end": window_end / SAMPLE_RATE,
                "scores": scores, "features": info["features"],
                "mode": info["mode"],
                "backend": info.get("backend", info["mode"]),
            }
            # 环境自校准：像当前底噪的窗压制 machine/water 等持续类
            profile = calibration.get_active_profile()
            self.policy.profile = profile      # 让实时流与离线共用自适应门限
            if profile:
                frame, ambient_like = calibration.apply_to_frame(frame, profile)
            else:
                ambient_like = False
            scores = frame["scores"]
            self.frames.append(frame)
            self.backend = info.get("backend", info["mode"])

            ring_audio = self.ring.tail(HISTORY_SEC + 4.0)
            ring_start_abs = self.total / SAMPLE_RATE - len(ring_audio) / SAMPLE_RATE

            # ---- 持续型事件：策略引擎（有状态，确认即推送）----
            for evt in self.policy.step(frame, emit_mode="confirm"):
                abs_s = evt["start"]
                last = self.last_emit.get(evt["type"], -1e9)
                if abs_s <= last + 0.05:
                    continue
                new_events.append(self._emit(evt, 0, ring_audio, ring_start_abs))

            # ---- 瞬态事件：最近 HISTORY_SEC 帧上逐峰检测 ----
            recent = [f for f in self.frames
                      if f["start"] >= abs_start - HISTORY_SEC]
            if recent:
                base = recent[0]["start"]
                local = [{**f, "start": f["start"] - base, "end": f["end"] - base}
                         for f in recent]
                for evt in decide_transients(local, self.sensitivity,
                                             y=None, sr=SAMPLE_RATE):
                    abs_s = base + evt["start"]
                    last = self.last_emit.get(evt["type"], -1e9)
                    if abs_s <= last + rule_for(evt["type"])["cooldown"] * 0.5:
                        continue          # 同一个事件已经报过
                    new_events.append(
                        self._emit(evt, base, ring_audio, ring_start_abs))

            # ---- 界面显示分数：持续类只亮"候选/已确认"状态，避免底噪尖峰乱跳 ----
            disp = self.policy.display_scores(frame)
            rms_now = info["features"]["rms_db"]
            for k in TRANSIENT_KEYS:
                if k not in scores:
                    continue
                val = float(scores[k])
                gate = rule_for(k).get("min_rms_db")
                if gate is not None and rms_now < gate:
                    gap = gate - rms_now
                    val *= 0.05 if gap >= 8.0 else max(0.0, 1.0 - gap / 8.0)
                disp[k] = val
            for k in scores:
                if k != "noise":
                    disp.setdefault(k, 0.0)

            self.last_scores = {k: round(v, 3) for k, v in disp.items()}
            state["scores"] = self.last_scores
            state["backend"] = self.backend
            state["window_rms_db"] = round(info["features"]["rms_db"], 1)
            if ambient_like:
                state["ambient_like"] = True
                state["ambient_similarity"] = frame.get("ambient_similarity")
            if info.get("veto"):
                state["veto"] = info["veto"]
            self.next_end += int(HOP_SEC * SAMPLE_RATE)

        self.last_state = state
        return new_events, state


# ---------------------------------------------------------------- 音频源
def _level(a):
    return 20 * np.log10(float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2))) + 1e-12)


# 自动选择麦克风时要跳过的设备关键词：
#   * 摄像头/视频设备：USB 摄像头常自带麦克风，打开它的音频输入可能顺带点亮摄像头指示灯
#   * 虚拟回环/混音/扬声器/系统映射器
# 可用环境变量 AUDIOSENSE_MIC_EXCLUDE="关键词1,关键词2" 追加排除项。
_MIC_EXCLUDE_KEYWORDS = (
    "camera", "webcam", "摄像头", "摄像", "video", "capture", "obs", "y360",
    "virtual", "虚拟", "loopback", "回环",
    "立体声混音", "stereo mix", "扬声器", "output",
    "映射器", "mapper", "主声音捕获", "primary sound",
)


def _mic_exclude_keywords():
    extra = os.environ.get("AUDIOSENSE_MIC_EXCLUDE", "")
    return tuple(_MIC_EXCLUDE_KEYWORDS) + tuple(
        s.strip().lower() for s in extra.split(",") if s.strip())


def _input_candidates():
    """可用的输入设备编号：排除摄像头/虚拟回环/混音/扬声器/系统映射器。"""
    import sounddevice as sd
    exclude = _mic_exclude_keywords()
    out = []
    try:
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] <= 0:
                continue
            name = dev["name"]
            nm = name.lower()
            if any(k in nm or k in name for k in exclude):
                continue
            out.append(i)
    except Exception:
        return []
    return out


def mic_blocks(device=None):
    """麦克风实时流：yield float32 单声道块。

    device=None 时逐个设备开流、测**真实流出电平**（含重采样），取最高的那个。
    系统默认设备可能只有 -79 dBFS（几乎无声），所以不能盲用默认。
    实测踩到的坑（都在这里处理）：
      * 坏设备会返回 NaN / 1e36 垃圾值 → 过滤，否则"电平"算成 383 dBFS 永远排第一；
      * 流启动初期约 0.35s 是填充空白 → 丢弃后再测；
      * 有些设备"关掉再开"后只输出数字静音 → 测过的流直接留用，不重新打开；
      * 选中设备只探测一次，避免两遍探测（先 sd.rec 再开流）带来的重复与不一致。
    """
    import sounddevice as sd

    cands = [device] if device is not None else _input_candidates()
    if not cands:
        raise RuntimeError("没有可用的麦克风设备")

    def open_stream(dev, n_chk=8):
        """开流并按最终路径取块，返回 (stream, 队列, 电平 dBFS, 采样率)。"""
        info = sd.query_devices(dev, kind="input")
        native = int(info["default_samplerate"])
        _update_resampler(native)
        q = deque()

        def cb(indata, frames, t, status):
            if status:
                print(f"[设备警告] {status}")
            blk = indata[:, 0].copy()
            if not np.all(np.isfinite(blk)) or np.abs(blk).max() > 1.5:
                return          # 坏数据直接丢，不让它污染后续计算
            q.append(blk)

        st = sd.InputStream(samplerate=native, channels=1, dtype="float32",
                            device=dev, callback=cb, blocksize=0)
        st.start()
        time.sleep(0.25)        # 丢掉启动初期的填充块
        q.clear()
        buf = []
        deadline = time.time() + 0.9
        while len(buf) < n_chk and time.time() < deadline:
            time.sleep(0.02)
            latest = None
            while q:            # 只留最后一块，避免堆积旧数据
                latest = q.popleft()
            if latest is None:
                continue
            b = latest
            if _RES["fn"] is not None:
                b = _RES["fn"](b, _RES["up"], _RES["down"]).astype(np.float32)
            if np.all(np.isfinite(b)) and float(np.abs(b).max()) > 1e-5:
                buf.append(b)
        lv = _level(np.concatenate(buf)) if buf else -999.0
        print(f"[麦克风] 设备 [{dev}] {info['name']}  实际流出电平 {lv:.1f} dBFS"
              f"（{len(buf)} 块）")
        return st, q, lv, native

    best = None                 # (电平, 设备号, stream, 队列, 采样率)
    for dev in cands:
        try:
            st, q, lv, native = open_stream(dev)
        except Exception as exc:
            print(f"[麦克风] 设备 [{dev}] 不可用：{type(exc).__name__}")
            continue
        if best is not None and lv <= best[0]:
            st.stop(); st.close()
            continue
        if best is not None:
            best[2].stop(); best[2].close()
        best = (lv, dev, st, q, native)
        if lv >= -45.0:         # 电平已经很好，不必再试后面的设备
            break

    if best is None:
        raise RuntimeError("没有可用的麦克风设备")
    lv, chosen, stream, q, native = best
    _update_resampler(native)
    info = sd.query_devices(chosen, kind="input")
    _DEVICE_INFO["index"] = chosen
    _DEVICE_INFO["name"] = info["name"]
    _DEVICE_INFO["probe_db"] = round(lv, 1)
    if lv < -55.0:
        print(f"[警告] 最高电平仅 {lv:.1f} dBFS，录音质量可能不足，检查麦克风权限/音量")
    print(f"[麦克风] 最终使用 [{chosen}] {info['name']}  {native}Hz")

    with stream:
        q.clear()               # 探测期间积压的块不要了，从当前开始
        while True:
            while not q:
                time.sleep(0.02)
            block = q.popleft()
            if _RES["fn"] is not None:
                block = _RES["fn"](block, _RES["up"], _RES["down"]).astype(np.float32)
            yield block


class ReplayAudioPlayer:
    """回放录音文件时，把同一份音频同步外放到电脑默认扬声器（独立线程）。

    为什么单独开线程、不直接在 file_blocks 里 write：
    检测线程每 0.5 秒要做一次模型推理，耗时会把"逐块写声卡"的节奏拖慢/拖断，
    导致外放音频卡顿、比检测慢。这里独立按实时速率写 OutputStream，
    与检测解耦；循环间隔写 1 秒静音，与 file_blocks 的 1 秒间隔一致。
    没有输出设备/打开失败时只打印警告，自动降级为静默检测。
    """

    def __init__(self, path, loop=True, speed=1.0):
        self.path = Path(path)
        self.loop = bool(loop)
        self.speed = max(float(speed or 1.0), 0.1)
        self.stop_event = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="replay-audio")
        self._thread.start()

    def stop(self):
        self.stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _run(self):
        try:
            import sounddevice as sd

            # 用 soundfile 直接读 wav（比 librosa 首次导入快得多，避免外放延迟）
            try:
                import soundfile as sf
                data, sr = sf.read(str(self.path), dtype="float32", always_2d=True)
                y = data.mean(axis=1)
                if sr != SAMPLE_RATE and len(y):
                    try:
                        from math import gcd

                        from scipy.signal import resample_poly
                        g = gcd(int(sr), SAMPLE_RATE)
                        y = resample_poly(y, SAMPLE_RATE // g, int(sr) // g)
                    except Exception:
                        n2 = max(1, int(round(len(y) * SAMPLE_RATE / sr)))
                        y = np.interp(np.linspace(0, len(y) - 1, n2),
                                      np.arange(len(y)), y)
                y = np.asarray(y, dtype=np.float32)
            except Exception:
                import librosa
                y, _ = librosa.load(str(self.path), sr=SAMPLE_RATE, mono=True)
                y = np.asarray(y, dtype=np.float32)
            if not len(y):
                return
            if abs(self.speed - 1.0) > 1e-3:
                # 倍速：按比例压缩/拉伸采样长度（时长变为 1/speed）
                n2 = max(1, int(round(len(y) / self.speed)))
                y = np.interp(np.linspace(0, len(y) - 1, n2),
                              np.arange(len(y)), y).astype(np.float32)
            n = max(1, int(SAMPLE_RATE * 0.05))        # 50ms 一块
            silence = np.zeros((n, 1), dtype=np.float32)
            with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1,
                                 dtype="float32") as st:
                print(f"[声音] 外放 {self.path.name}（默认输出设备）")
                while not self.stop_event.is_set():
                    for i in range(0, len(y), n):
                        if self.stop_event.is_set():
                            return
                        block = y[i:i + n].reshape(-1, 1)
                        if block.shape[0] < n:
                            block = np.vstack([block, np.zeros((n - block.shape[0], 1),
                                                               dtype=np.float32)])
                        st.write(block)
                    if not self.loop:
                        return
                    # 与 file_blocks 的循环间隔一致：1 秒静音
                    deadline = time.time() + 1.0
                    while time.time() < deadline:
                        if self.stop_event.is_set():
                            return
                        st.write(silence)
        except Exception as exc:
            print(f"[警告] 外放音频不可用（{exc}），继续静默检测")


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
    ap.add_argument("--play", action="store_true",
                    help="回放文件时同时外放声音到电脑默认扬声器")
    ap.add_argument("--device", type=int, default=None, help="麦克风设备号")
    ap.add_argument("--fallback-only", action="store_true")
    ap.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"])
    args = ap.parse_args()

    backbone = label_map = None
    if not args.fallback_only:
        loaded, err = load_backbone(args.backbone)
        if loaded is None:
            print(f"[警告] 模型不可用（{err}），使用信号处理降级路径")
        else:
            backbone = loaded
            label_map, _ = resolve_map(backbone.labels(), verbose=False)
    det = StreamingDetector(backbone, label_map,
                            force_fallback=args.fallback_only,
                            backbone_kind=args.backbone)
    print(f"[模式] {(backbone.name + ' 骨干 + 信号处理融合') if backbone else '信号处理降级'}")
    print("[提示] Ctrl+C 退出\n")

    blocks = (file_blocks(args.replay, args.speed) if args.replay
              else mic_blocks(args.device))
    player = None
    if args.replay and args.play:
        player = ReplayAudioPlayer(args.replay, loop=False, speed=args.speed)
        player.start()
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
    finally:
        if player is not None:
            player.stop()
    print(f"\n共检测到 {len(det.events)} 个事件")


if __name__ == "__main__":
    main()
