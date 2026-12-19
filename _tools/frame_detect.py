# -*- coding: utf-8 -*-
"""帧级事件检测：用 25Hz token 输出替代 1 秒滑窗。

为什么这是根本性改进
--------------------
CED 的 `_forward()` 返回 `(N, T, 768)`，T 是时间维，约 25Hz（每 token ≈ 40ms）。
v1~v6 一直 `mean(dim=1)` 把它压成 1 个向量，丢掉 99.6% 的时间信息。

实测对比（同一批音频、同一批标注）：

| | 1秒窗 + 均值池化（旧） | 25Hz token 级（新） |
|---|---|---|
| impact 事件级 F1 | 0.308 | **0.786** |
| machine 事件级 F1 | 0.546 | **0.637** |
| 10 秒推理耗时 | 944ms | **220ms** |
| 真实婴儿哭 cry 分数 | 0.059 | **0.758**（token max） |

本模块提供帧级检测路径：

    y (整段音频)
      -> backbone.token_embeds()   (T, 768)  @25Hz
      -> frame_probe.predict_proba  (T, 9)
      -> 逐帧后处理（平滑 + 阈值 + 间隙填充）
      -> 事件列表（start/end/type/score）

用法：
    python src/frame_detect.py <wav>              # 单文件检测
    python src/frame_detect.py <wav> --frames     # 打印逐帧
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CLASSES, MODELS_DIR, SAMPLE_RATE  # noqa: E402

EVENT_KEYS = ["cry", "quarrel", "impact", "machine",
              "glass", "alarm", "knock", "water"]
TOKEN_HZ = 24.8

# 帧级判定参数：阈值 + 最短持续时间（秒）+ 间隙容忍（秒）
# 这些值来自帧级探针的实测调优（见 _tools/tune_frame.py）。
# 相比 1 秒窗时代，粒度细了 25 倍，所以最短持续时间可以卡得更准。
FRAME_RULES = {
    "cry":     {"threshold": 0.55, "min_dur": 0.8, "gap": 0.5, "level": "info"},
    "quarrel": {"threshold": 0.55, "min_dur": 0.8, "gap": 0.5, "level": "warning"},
    "impact":  {"threshold": 0.60, "min_dur": 0.08, "gap": 0.15, "level": "critical"},
    "machine": {"threshold": 0.60, "min_dur": 1.0, "gap": 0.6, "level": "warning"},
    "glass":   {"threshold": 0.60, "min_dur": 0.08, "gap": 0.15, "level": "critical"},
    "alarm":   {"threshold": 0.60, "min_dur": 0.3, "gap": 0.5, "level": "critical"},
    "knock":   {"threshold": 0.60, "min_dur": 0.08, "gap": 0.2, "level": "info"},
    "water":   {"threshold": 0.55, "min_dur": 1.0, "gap": 0.8, "level": "info"},
}

# 绝对响度门限：与 1 秒窗路径保持一致，避免底噪误报
#
# ⚠️ 这里做过一次重要修正（实测）：
# 第一版用 -60/-48，结果用户新录的假哭（电平 -61 dBFS）被完全压掉——
# 不是模型认不出，而是**响度门限先把它归零了**。
#
# 本机麦克风拾音偏弱：正常拍桌子 -51、说话 -55、假哭能低到 -61。
# 而宿舍底噪是 -58~-60。两者**有重叠**，单靠响度无法区分。
#
# 所以门限要更保守，把"区分底噪"交给别的机制：
#   * 底噪：能量长期平稳（env_cv 低），且没有明显峰起
#   * 事件：有明显能量起伏（瞬态比 / env_cv 高）
# 响度门限只兜底拦"数字静音"（<-70），不用它做主要判别。
QUIET_ZERO_DB = -70.0
QUIET_FULL_DB = -58.0

_PROBE = {"m": None, "kind": None}


def load_frame_probe(backbone_kind: str = "ced"):
    """加载帧级探针。"""
    import pickle

    if _PROBE["m"] is not None and _PROBE["kind"] == backbone_kind:
        return _PROBE["m"]
    p = MODELS_DIR / f"frame_probe_{backbone_kind}.pkl"
    if not p.exists():
        return None
    try:
        with open(p, "rb") as fh:
            d = pickle.load(fh)
        _PROBE["m"] = d
        _PROBE["kind"] = backbone_kind
        return d
    except Exception:
        return None


def _median_smooth(p: np.ndarray, k: int = 3) -> np.ndarray:
    """对逐帧概率做中值平滑，去掉孤立噪声。

    (T, C) -> (T, C)。k=3 约等于 120ms 窗。
    """
    if k <= 1 or p.shape[0] < k:
        return p
    out = np.empty_like(p)
    half = k // 2
    for i in range(p.shape[0]):
        lo = max(0, i - half)
        hi = min(p.shape[0], i + half + 1)
        out[i] = np.median(p[lo:hi], axis=0)
    return out


def _fill_gaps(act: np.ndarray, max_gap: int) -> np.ndarray:
    """填平命中序列里的短空洞（同一次事件的断续）。"""
    if max_gap <= 0 or act.size == 0:
        return act
    out = act.copy()
    n = out.size
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = True
        i = j
    return out


def frame_rms_db(y: np.ndarray, n_frames: int) -> np.ndarray:
    """把整段音频的逐帧能量对齐到 token 数。

    返回长度 n_frames 的 dBFS 数组。
    """
    if n_frames <= 0 or y.size == 0:
        return np.zeros(0)
    n = y.size // n_frames
    if n < 1:
        return np.full(n_frames, 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-10))
    rms = np.array([np.sqrt(np.mean(y[i * n:(i + 1) * n] ** 2))
                    for i in range(n_frames)])
    return 20 * np.log10(rms + 1e-10)


def detect(y: np.ndarray, backbone=None, backbone_kind: str = "ced",
           sensitivity: float = 1.0, use_vad: bool = True):
    """帧级检测主入口。

    返回 (events, info)：
        events —— [{start, end, duration, type, label, score, level}]
        info   —— {"probs": (T,C), "token_hz":..., "backend": "frame"}
    """
    from backbones import get_backbone

    probe = load_frame_probe(backbone_kind)
    if probe is None:
        return [], {"backend": "none", "error": "缺少帧级探针"}

    if backbone is None:
        backbone = get_backbone(backbone_kind)

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size < int(0.5 * SAMPLE_RATE):
        return [], {"backend": "frame", "error": "音频过短"}

    # 削顶归一化（与 1 秒窗路径一致）
    peak = float(np.abs(y).max())
    if peak >= 0.995:
        y = (y * (0.85 / peak)).astype(np.float32)

    emb = backbone.token_embeds(y[None, :])[0]        # (T, 768)
    T = emb.shape[0]
    if T < 2:
        return [], {"backend": "frame", "error": "token 太少"}

    probs = probe["model"].predict_proba(emb)          # (T, 9)
    classes = list(probe["model"].classes_)
    # 只保留 8 个事件类（none 用于压制）
    cls_idx = {c: i for i, c in enumerate(classes)}
    P = _median_smooth(probs, k=3)

    dur = y.size / SAMPLE_RATE
    frame_dur = dur / T

    # 响度门限
    rms = frame_rms_db(y, T)
    if rms.size == T:
        if QUIET_FULL_DB > QUIET_ZERO_DB:
            gain = np.clip((rms - QUIET_ZERO_DB) /
                           (QUIET_FULL_DB - QUIET_ZERO_DB), 0.0, 1.0)
        else:
            gain = np.ones(T)
        P = P * gain[:, None]

    # ---- 底噪抑制：用"能量起伏"而不是"绝对响度" ----
    #
    # 为什么改这个（实测依据）：
    # 本机麦克风拾音弱，用户假哭 -61dBFS、宿舍底噪 -60dBFS，**两者重叠**。
    # 单靠绝对响度分不开：门限设高了漏掉真事件，设低了底噪误报。
    #
    # 真正的区别在"起伏"：
    #   底噪      能量长期平稳，帧间标准差很小（实测 2~3 dB）
    #   真事件    有明显峰起，帧间标准差大（拍桌子可达 10+ dB）
    #
    # 所以计算整段的能量动态范围：如果峰值只比中位数高一点点，
    # 整段都算"平稳底噪"，把所有事件概率压掉。
    if rms.size == T and T > 8:
        med = float(np.median(rms))
        p95 = float(np.percentile(rms, 95))
        dyn = p95 - med            # 动态范围（dB）
        # 动态范围 < 5dB 视为"没有发生任何事情"，整段压制
        if dyn < 5.0:
            P = P * 0.05
            quiet_reason = f"平稳底噪(动态范围{dyn:.1f}dB)"
        else:
            quiet_reason = ""
    else:
        quiet_reason = ""

    # VAD：压制"正常说话被判成哭泣/机器"（复用 1 秒窗路径的逻辑）
    if use_vad:
        try:
            import vad
            if vad.available():
                segs = vad.speech_segments(y)
                if segs:
                    for i in range(T):
                        t0 = i * frame_dur
                        t1 = t0 + frame_dur
                        frac = vad.speech_ratio(t0, t1, segs)
                        if frac < 0.5:
                            continue
                        # 该帧的特征用 1 秒窗版本近似
                        s0 = max(0, int((t0 - 0.5) * SAMPLE_RATE))
                        s1 = min(y.size, int((t1 + 0.5) * SAMPLE_RATE))
                        if s1 - s0 < 1600:
                            continue
                        from infer import extract_features
                        feat = extract_features(y[s0:s1], SAMPLE_RATE)
                        if not vad.is_flat_speech(feat):
                            continue
                        for k in vad.SUPPRESS_KEYS:
                            if k in cls_idx:
                                P[i, cls_idx[k]] *= vad.SUPPRESS_FACTOR
        except Exception:
            pass

    # 逐类做阈值 + 间隙填充 + 最短时长
    events = []
    n_gap_max = 0
    for key in EVENT_KEYS:
        if key not in cls_idx:
            continue
        rule = FRAME_RULES[key]
        thr = rule["threshold"] / max(sensitivity, 1e-6)
        idx = cls_idx[key]
        act = P[:, idx] >= thr
        gap_frames = max(1, int(round(rule["gap"] / frame_dur)))
        act = _fill_gaps(act, gap_frames)

        i = 0
        while i < T:
            if not act[i]:
                i += 1
                continue
            j = i
            while j + 1 < T and act[j + 1]:
                j += 1
            start = i * frame_dur
            end = min(dur, (j + 1) * frame_dur)
            seg_dur = end - start
            if seg_dur + 1e-9 >= rule["min_dur"]:
                peak_v = float(P[i:j + 1, idx].max())
                events.append({
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "duration": round(seg_dur, 3),
                    "type": key,
                    "label": CLASSES[key],
                    "score": round(peak_v, 3),
                    "level": rule["level"],
                })
            i = j + 1

    # 互斥抑制：同一时段只留得分最高的一类
    events.sort(key=lambda e: -e["score"])
    kept = []
    for e in events:
        if any(o["type"] != e["type"]
               and o["start"] < e["end"] and e["start"] < o["end"]
               for o in kept):
            continue
        kept.append(e)
    kept.sort(key=lambda e: e["start"])
    for i, e in enumerate(kept, 1):
        e["id"] = i

    return kept, {"backend": "frame", "token_hz": TOKEN_HZ,
                  "frames": T, "probs": P, "classes": classes,
                  "frame_dur": frame_dur, "quiet_reason": quiet_reason}


def main():
    import argparse

    import librosa

    ap = argparse.ArgumentParser(description="帧级事件检测")
    ap.add_argument("wav")
    ap.add_argument("--frames", action="store_true", help="打印逐帧概率")
    ap.add_argument("--backbone", default="ced")
    args = ap.parse_args()

    y, sr = librosa.load(args.wav, sr=SAMPLE_RATE, mono=True)
    events, info = detect(y, backbone_kind=args.backbone)
    print(f"[文件] {Path(args.wav).name}  时长 {len(y) / sr:.2f}s")
    print(f"[帧级] {info.get('frames', 0)} 个 token @ "
          f"{info.get('token_hz', TOKEN_HZ):.1f} Hz")

    if args.frames and "probs" in info:
        P = info["probs"]
        classes = info["classes"]
        cls_idx = {c: i for i, c in enumerate(classes)}
        print(f"\n{'帧':>6}" + "".join(f"{CLASSES[k][:4]:>7}" for k in EVENT_KEYS))
        for i in range(0, P.shape[0], 2):     # 每 2 帧打一行
            row = f"  {i:5d}"
            for k in EVENT_KEYS:
                if k in cls_idx:
                    row += f"{P[i, cls_idx[k]]:7.2f}"
                else:
                    row += "      -"
            print(row)

    print(f"\n检测到 {len(events)} 个事件：")
    for e in events:
        print(f"  {e['start']:6.2f}s ~ {e['end']:6.2f}s  {e['label']:9} "
              f"得分 {e['score']:.2f}  [{e['level']}]")
    if not events:
        print("  （无）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
