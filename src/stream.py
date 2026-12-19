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

from config import BACKBONE, HOP_SEC, REPORTS_DIR, SAMPLE_RATE, WIN_SEC
from infer import EVENT_KEYS, classify, load_tagger, resolve_map
from pipeline import RULES, STATS, decide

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
      * 每次用最近 HISTORY_SEC 秒的帧重新跑一遍 decide()，再按"是否已报过"去重，
        这样滑动窗口里的同一个事件不会被反复推送。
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
        # 界面显示用的分数历史（用于中值平滑，见 feed() 里的说明）
        self._disp_hist = deque(maxlen=3)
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
            scores, info = classify(win, SAMPLE_RATE, self.backbone,
                                    self.label_map,
                                    force_fallback=self.force_fallback,
                                    backbone_kind=self.backbone_kind)
            abs_start = win_start / SAMPLE_RATE
            self.frames.append({
                "start": abs_start, "end": window_end / SAMPLE_RATE,
                "scores": scores, "features": info["features"],
                "mode": info["mode"],
                "backend": info.get("backend", info["mode"]),
            })
            self.backend = info.get("backend", info["mode"])

            # ---- v6 界面显示用分数：不是原始模型输出 ----
            #
            # 用户反馈"什么都不说也乱跳"——根因之一是**界面展示的是未经判定的原始得分**。
            # 实测宿舍静音时，模型对个别窗给出「水声 1.00」的尖峰，
            # 后处理能挡住（最终 0 个事件），但界面上那根柱子照样冲到顶，
            # 用户看到的就是"乱跳"。
            #
            # 所以界面应该展示**经过判定逻辑之后**的分数：
            #   1. 用最近几窗的**中值**代替瞬时值（去掉孤立尖峰）
            #   2. 低于该类 min_rms_db 门限的窗视为不可信，分数打折
            # 这与 decide() 的判定口径保持一致，用户看到的才和实际行为对得上。
            disp = {}
            rms_now = info["features"]["rms_db"]
            for k, v in scores.items():
                rule = RULES.get(k, {})
                gate = rule.get("min_rms_db")
                val = float(v)
                # 响度低于该类门限 → 该分数不可信，按差距衰减。
                #
                # 衰减曲线选择（实测）：宿舍底噪 -61 dBFS，
                # water 的 min_rms_db 是 -52，差 9 dB。
                # 原来用 /10 线性衰减只压到 10%，界面仍有 0.9 的柱子。
                # 改成"差距 >= 8dB 直接压到 8% 以下"，让界面与判定口径一致。
                if gate is not None and rms_now < gate:
                    gap = gate - rms_now
                    if gap >= 8.0:
                        val *= 0.05
                    else:
                        val *= max(0.0, 1.0 - gap / 8.0)
                disp[k] = val
            # 中值平滑：取最近 3 个窗的中位数，去掉单窗尖峰
            self._disp_hist.append(disp)
            if len(self._disp_hist) > 3:
                self._disp_hist.popleft()
            if len(self._disp_hist) >= 2:
                smooth = {}
                for k in disp:
                    vals = sorted(h.get(k, 0.0) for h in self._disp_hist)
                    smooth[k] = vals[len(vals) // 2]
                disp = smooth

            self.last_scores = {k: round(v, 3) for k, v in disp.items()}
            state["scores"] = self.last_scores
            state["backend"] = self.backend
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
                    if abs_s <= last + RULES[evt["type"]]["cooldown"] * 0.5:
                        continue          # 同一个事件已经报过
                    new_events.append(
                        self._emit(evt, base, ring_audio, ring_start_abs))
            self.next_end += int(HOP_SEC * SAMPLE_RATE)

        self.last_state = state
        return new_events, state


# ---------------------------------------------------------------- 音频源
def best_input_device(min_probe_rms=-55.0):
    """自动挑一个"能真正录到声音"的输入设备。

    为什么需要（实测踩到的坑，直接导致"系统什么都不报"）
    ----------------------------------------------------
    之前 `mic_blocks(device=None)` 用的是**系统默认设备**，
    而本机默认设备是「麦克风 (2- Star Y360)」，实测电平只有 **-79 dBFS**
    ——几乎完全无声。

    后果：服务端每帧 rms = -83 dBFS，所有分类得分全是 0.00，
    用户看到的现象就是"界面基本不跳、什么都识别不出来"。

    但同一台机器上「麦克风阵列 (Realtek)」有 **-30 dBFS**，差 50 dB！

    所以必须主动探测：逐个设备录 0.6 秒，选电平最高的那个。
    这比"相信系统默认"可靠得多。
    """
    try:
        import sounddevice as sd
    except Exception:
        return None

    candidates = []
    try:
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] <= 0:
                continue
            nm = dev["name"].lower()
            # 跳过虚拟回环/混音设备（它们录的是系统输出，不是房间声音）
            if "立体声混音" in dev["name"] or "stereo mix" in nm:
                continue
            if "扬声器" in dev["name"] or "output" in nm:
                continue
            candidates.append(i)
    except Exception:
        return None

    best, best_rms = None, -999.0
    for i in candidates:
        try:
            info = sd.query_devices(i, kind="input")
            native = int(info["default_samplerate"])
            rec = sd.rec(int(0.6 * native), samplerate=native, channels=1,
                         device=i, dtype="float32")
            sd.wait()
            a = rec.astype(np.float64)
            # ⚠️ 必须检查数据有效性（实测踩到的坑）：
            # 本机设备 [26] 会返回 NaN 和 1e36 量级的垃圾值，
            # 算出来的"电平"是 383.7 dBFS —— 一个不可能的数字。
            # 第一版没有这层检查，结果自动选择选中了这个坏设备，
            # 整个识别链路输出全 0。
            if not np.all(np.isfinite(a)):
                print(f"[麦克风] 跳过设备 [{i}] {info['name']}：数据含 NaN/Inf")
                continue
            peak = float(np.abs(a).max())
            if peak > 1.5:      # 正常 float32 音频不超过 1.0
                print(f"[麦克风] 跳过设备 [{i}] {info['name']}："
                      f"输出异常值 {peak:.1e}")
                continue
            rms = float(np.sqrt(np.mean(a ** 2)))
            db = 20 * np.log10(rms + 1e-12)
            if db > best_rms:
                best, best_rms = i, db
        except Exception:
            continue

    if best is None:
        print("[麦克风] 没有可用设备")
        return None
    name = sd.query_devices(best)["name"]
    ok = "OK" if best_rms >= min_probe_rms else "低"
    print(f"[麦克风] 自动选择设备 [{best}] {name}  "
          f"探测电平 {best_rms:.1f} dBFS [{ok}]")
    if best_rms < min_probe_rms:
        print(f"[警告] 所有设备电平都低于 {min_probe_rms:.0f} dBFS，"
              f"录音质量可能不足。检查系统麦克风权限/音量。")
    # 记录探测结果，供 /api/status 展示，方便用户自查
    _DEVICE_INFO["index"] = best
    _DEVICE_INFO["name"] = name
    _DEVICE_INFO["probe_db"] = round(best_rms, 1)
    return best


def mic_blocks(device=None, blocksize_ms=50):
    """麦克风实时流：yield float32 单声道块。

    device=None 时**自动探测最佳设备**（不再盲用系统默认，
    实测系统默认设备的电平可能低到 -79 dBFS，导致完全录不到声音）。
    """
    import sounddevice as sd

    if device is None:
        device = best_input_device()

    info = sd.query_devices(device, kind="input")
    native = int(info["default_samplerate"])
    q = deque()

    def cb(indata, frames, t, status):
        if status:
            print(f"[设备警告] {status}")
        blk = indata[:, 0].copy()
        # 运行时数据校验：某些驱动会偶发返回 NaN/溢出值，
        # 一旦进入模型会让所有后续计算变成 NaN（界面全 0、永不报警）。
        # 丢弃比"报错退出"更合适——偶发一次不该中断整个演示。
        if not np.all(np.isfinite(blk)) or np.abs(blk).max() > 1.5:
            return
        q.append(blk)

    # ---- 自检必须在"最终生成路径"上做 ----
    #
    # ⚠️ 这是本次排查最关键的一课（实测日志）：
    #
    #   设备17(48kHz): 自检通过 -56.3dB  →  实时块 -163.7 dBFS  ← 静音
    #   设备9(44.1kHz): 自检通过 -61.1dB  →  实时块 -62.3 dBFS   ← 正常
    #
    # 第一版自检是**另开一条流**测的，测完关掉再开主流程。
    # 结果某些设备（这里是 48kHz 的那路）"关掉再打开"之后就只输出数字静音，
    # 而自检测的是前一条流，所以通过——问题被完美掩盖。
    #
    # 正确做法：用**真正的生成路径**（含重采样）取块验证，
    # 验证过的流继续用，不重新打开。
    def _level(a):
        return 20 * np.log10(float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2))) + 1e-12)

    def _probe(dev, n_chk=20):
        """打开设备，走完整路径取块；返回 (stream, buf, ok)。

        ⚠️ 这里有两个实测踩到的坑，都导致了"自检通过但实际静音"：
        1. 流刚启动时的前几个块可能是**填充的空白**（全零），
           必须先丢弃再采样。
        2. 每 20ms 就把队列里所有块取空，会把启动瞬间的空白块
           和正常块混在一起；应该只保留最后读到的块。
        """
        info2 = sd.query_devices(dev, kind="input")
        nat2 = int(info2["default_samplerate"])
        _update_resampler(nat2)
        q.clear()
        st = sd.InputStream(samplerate=nat2, channels=1, dtype="float32",
                            device=dev, callback=cb, blocksize=0)
        st.start()
        # 第一坑：丢掉启动初期约 0.35 秒的填充数据
        time.sleep(0.35)
        q.clear()
        buf = []
        deadline = time.time() + 1.5
        while len(buf) < n_chk and time.time() < deadline:
            time.sleep(0.03)
            latest = None
            while q:                       # 只保留最后一个块，避免堆积旧数据
                latest = q.popleft()
            if latest is None:
                continue
            b = latest
            if _RES["fn"] is not None:
                b = _RES["fn"](b, _RES["up"], _RES["down"]).astype(np.float32)
            if not np.all(np.isfinite(b)):
                continue
            buf.append(b)
        if not buf:
            st.stop(); st.close()
            return None, [], False
        lv = _level(np.concatenate(buf))
        print(f"[麦克风] 设备 [{dev}] 实际流出电平 {lv:.1f} dBFS "
              f"（{len(buf)} 块，块长 {buf[0].size}）")
        if lv > -95.0:
            return st, [], True         # 不再重复使用探测缓冲，避免拼接口感
        st.stop(); st.close()
        return None, [], False

    cand_list = [device]
    try:
        for i, dev in enumerate(sd.query_devices()):
            if i != device and dev["max_input_channels"] > 0:
                cand_list.append(i)
    except Exception:
        pass

    stream = None
    prebuf = []
    chosen = None
    for cand in cand_list[:8]:
        try:
            print(f"[麦克风] 尝试设备 [{cand}] "
                  f"{sd.query_devices(cand)['name']}")
            st, buf, ok = _probe(cand)
            if ok:
                stream, prebuf, chosen = st, buf, cand
                break
            print(f"[麦克风] 设备 [{cand}] 实际无声音，换下一个")
        except Exception as exc:
            print(f"[麦克风] 设备 [{cand}] 不可用：{type(exc).__name__}")
            continue

    if stream is None:
        print("[麦克风] 没有可用设备，实时识别无法工作")
        raise RuntimeError("没有可用的麦克风设备")

    info = sd.query_devices(chosen, kind="input")
    native = int(info["default_samplerate"])
    _update_resampler(native)
    _DEVICE_INFO["index"] = chosen
    _DEVICE_INFO["name"] = info["name"]
    print(f"[麦克风] 最终使用 [{chosen}] {info['name']}  {native}Hz")

    with stream:
        # 先吐出探测阶段已读到的块（不丢数据）
        for b in prebuf:
            yield b
        while True:
            while not q:
                time.sleep(0.02)
            block = q.popleft()
            if _RES["fn"] is not None:
                block = _RES["fn"](block, _RES["up"], _RES["down"]).astype(np.float32)
            yield block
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
    ap.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"])
    args = ap.parse_args()

    backbone = label_map = None
    if not args.fallback_only:
        loaded, err = load_tagger(args.backbone)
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
