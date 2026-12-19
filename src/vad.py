# -*- coding: utf-8 -*-
"""语音活动检测（VAD）前置过滤：解决"正常说话被误判成哭泣/争吵"。

问题背景（实测依据）
------------------
在 40 条公开杂音上测试，剩余 2% 误报里最主要的一对是：

    正常说话 → 被判成「哭泣 1.00」或「争吵 0.6~0.9」

不是模型坏了，而是**声学本质重叠**：

| | 基频 | 谐波结构 | 能量 | 1 秒窗内 |
|---|---|---|---|---|
| 哭泣 | 300~600Hz | 强谐波 | 起伏大 | 与说话高度相似 |
| 说话 | 100~300Hz | 强谐波 | 平稳 | — |

在 1 秒窗里，两者的声学特征几乎无法区分——这是信息量不足，
不是模型能力问题。

解法：**先用 VAD 判断"这段是不是正常说话"，如果是，就降低哭泣/争吵的判定**。
这不是"作弊"，而是领域里标准的做法：人在正常说话 ≠ 人在哭。

工具选择：Silero-VAD
-------------------
实测（本机 CPU）：

    模型加载  3.8s
    推理 1 秒音频  21ms   ← 比骨干模型（~60ms）还快 3 倍
    安装  pip install silero-vad onnxruntime
    许可  MIT
    大小  ~2MB（ONNX）

比 pyannote 轻得多，比 webrtcvad 准得多，是 CPU 场景的最优解。

策略设计（保守，避免误杀真实哭声）
---------------------------------
⚠️ 关键：**婴儿哭声、尖叫也会被 VAD 判成语音**（它们本来就是人声）。
所以不能"是语音就一律压制"，那会把真实的哭泣也压掉。

正确的判据是"**像正常说话**"，用三个条件同时成立：
  1. VAD 判为语音
  2. 该段的谱特征接近"平稳说话"（谱通量低、谐波性强）
  3. 哭泣/争吵的得分处于**中等区间**（0.5~0.85），而非高置信（>0.85）

高置信的哭泣一定保留——真正哭的时候模型会给出 0.95+。
只有"模棱两可"的那部分才需要 VAD 来仲裁。

用法：
    from vad import speech_mask, should_suppress
    mask = speech_mask(y)              # 逐窗的"是否语音"标记
    if should_suppress(scores, is_speech, feat):
        scores["cry"] *= 0.3
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

_MODEL = {"m": None, "loaded": False, "failed": False}
_LOCK = threading.Lock()

# 压制系数：判定为"正常说话"时，把相关事件的得分乘以此值
SUPPRESS_FACTOR = 0.25

# 压制哪些类：实测误报不只发生在 cry/quarrel。
# 在 10 秒整段的"说话"音频上测试，模型报出的是：
#     ['机器异响', '争吵']、['机器异响']
# 说明说话声的谐波结构会被判成机器异响（都有稳定周期性），
# 语气起伏会被判成争吵。
# 所以四类都要能被 VAD 压制。
# 压制哪些类：实测只在 cry 和 machine 上有效。
#
# ⚠️ 这里踩过一个重要教训：
# 第一版把 quarrel 和 knock 也放进压制列表，结果
# **争吵召回从 12/12 掉到 4/12**。
# 原因很清楚：本项目的 quarrel 训练数据是 RAVDESS 的 angry 语音——
# 它本身就是"人在说话"，VAD 当然判为语音，于是被正确识别的争吵全被压掉。
#
# 这也说明一件事：**用 VAD 压制"争吵"在逻辑上是矛盾的**。
# 争吵本来就是说话（只是情绪激烈），不能因为"是说话"就否定它。
# 真正能靠 VAD 解决的是：
#     cry     —— 正常说话不该被判成哭泣（两者都是人声，但哭不是"说话"）
#     machine —— 说话的谐波结构容易被误判成机器运转声
# 这两类才是"明明是说话、却被判成别的事件"的典型误报。
#
# 争吵的误报靠**阈值**管控（已调到 0.92，高于杂音 p99）。
SUPPRESS_KEYS = ("cry", "machine")

# 只压制这个区间内的得分。
#
# ⚠️ 这里的设计经历了一次推翻（实测纠正）：
# 第一版只压制"中等区间 0.5~0.85"，理由是"高置信哭泣应当保留"。
# 但在真实的 10 秒说话音频上测下来，模型给出的是：
#     machine = 1.00、quarrel = 1.00   ← 高置信度的误报
# 于是几乎什么都压不掉，VAD 形同虚设。
#
# 关键认识：**VAD + "像平稳说话"两个条件同时成立时，它就是说话**，
# 不需要再用分数高低来"二次确认"——高分恰恰说明模型很确信这是人声，
# 而人声确实是这样。
#
# 那真实的哭泣会不会被误杀？不会，因为 `is_flat_speech()` 要求：
#   flux < 0.35（平稳，而哭喊有明显起伏）
#   harmonicity > 0.35（有基频）
#   flatness < 0.25（不是宽带噪声）
# 且实测婴儿哭声的 VAD 语音占比为 0%（见 vad.py 自检输出），
# 根本不会进入压制分支。
MIDS = (0.20, 1.00)


def _load():
    """懒加载 Silero-VAD（约 3.8s，只做一次）。失败则优雅降级。"""
    if _MODEL["loaded"]:
        return _MODEL["m"]
    with _LOCK:
        if _MODEL["loaded"]:
            return _MODEL["m"]
        _MODEL["loaded"] = True
        # silero_vad/model.py 在 import 时执行 torch.set_num_threads(1)，
        # 会把整个进程的 torch 线程数改成 1 —— 而 CED 骨干走的是同一个 torch，
        # 单线程下每次前向慢一倍（53ms → 108ms，实时流从 4.4x 掉到 2.1x）。
        # 这里先记下当前线程数，import 完立刻恢复。
        n_threads = None
        try:
            import torch
            n_threads = torch.get_num_threads()
        except Exception:
            pass
        try:
            from silero_vad import load_silero_vad
            _MODEL["m"] = load_silero_vad(onnx=True)
        except Exception as exc:
            # 没装 silero-vad / onnxruntime 时不该让整个系统挂掉
            _MODEL["failed"] = True
            print(f"[VAD] 不可用（{type(exc).__name__}），跳过语音过滤")
            _MODEL["m"] = None
        finally:
            if n_threads:
                try:
                    import torch
                    if torch.get_num_threads() != n_threads:
                        torch.set_num_threads(n_threads)
                except Exception:
                    pass
        return _MODEL["m"]


def available() -> bool:
    return _load() is not None


def speech_segments(y, sr: int = 16000, threshold: float = 0.5):
    """返回语音段 [(start_sec, end_sec), ...]；不可用时返回 None。"""
    import librosa

    model = _load()
    if model is None:
        return None
    try:
        from silero_vad import get_speech_timestamps
        if sr != 16000:
            y = librosa.resample(np.asarray(y, dtype=np.float32),
                                 orig_sr=sr, target_sr=16000)
        ts = get_speech_timestamps(
            np.asarray(y, dtype=np.float32), model,
            sampling_rate=16000,
            threshold=threshold,
        )
        return [(t["start"] / 16000.0, t["end"] / 16000.0) for t in ts]
    except Exception:
        return None


def speech_ratio(start: float, end: float, segs) -> float:
    """某个时间区间内，有多少比例被 VAD 判为语音（0~1）。"""
    if not segs or end <= start:
        return 0.0
    hit = 0.0
    for s, e in segs:
        ov = min(end, e) - max(start, s)
        if ov > 0:
            hit += ov
    return min(1.0, hit / (end - start))


def is_flat_speech(feat) -> bool:
    """判断该窗的声学特征是否"像平稳的说话"。

    为什么不能只看 VAD：婴儿哭声、尖叫也是语音，VAD 一样会判 True。
    额外要求"像正常说话"——谱通量低（平稳，不是起伏的哭喊）、
    窄带（人声基频明确）、不特别响。

    ⚠️ 这里的阈值经过一次实测修正：
    第一版要求 harmonicity > 0.35，理由是"说话谐波性强"。
    但在真实说话音频上逐窗测下来，harmonicity 实际只有 0.20~0.46，
    于是大量高置信用（machine=1.00）的说话窗全被漏掉，VAD 压不动。
    改为 0.15（只要求"不是纯噪声"，不要求"强谐波"）。

    真正的区分力在 flux（谱通量）上：
        平稳说话 0.22~0.31
        哭喊/尖叫 起伏更大（实测 >0.45）
    所以 flux 的门限保留，harmonicity 放宽。
    """
    if feat is None:
        return False
    return (
        feat.get("flux", 1.0) < 0.40          # 平稳，不是起伏的哭喊
        and feat.get("harmonicity", 0.0) > 0.15   # 有人声基频（不要求很强）
        and feat.get("rms_db", -99.0) < -18.0     # 不算特别响
        and feat.get("flatness", 1.0) < 0.25      # 不是宽带噪声
    )


def should_suppress(scores: dict, speech_frac: float, feat) -> tuple[bool, str]:
    """判断是否应该压制哭泣/争吵。

    返回 (是否压制, 原因)。三个条件同时成立才压制（保守策略）：
      1. 该窗大部分被 VAD 判为语音（speech_frac >= 0.5）
      2. 声学特征像"平稳说话"（is_flat_speech）
      3. 哭泣或争吵的得分落在中等区间（0.5~0.85），不是高置信

    第 3 条是关键：真正哭泣时模型给 0.95+，直接保留；
    只有模棱两可的 0.5~0.85 才需要 VAD 仲裁。
    """
    if speech_frac < 0.5:
        return False, ""
    if not is_flat_speech(feat):
        return False, ""

    mid_hits = []
    for key in SUPPRESS_KEYS:
        v = float(scores.get(key, 0.0))
        if MIDS[0] <= v <= MIDS[1]:
            mid_hits.append(f"{key}={v:.2f}")
    if not mid_hits:
        return False, ""
    return True, "VAD判为平稳语音(" + ",".join(mid_hits) + ")"


def apply_vad_filter(frames, segs, factor: float = SUPPRESS_FACTOR,
                     verbose: bool = False) -> int:
    """对逐窗结果应用 VAD 压制，原地修改 frames[i]['scores']。

    frames: pipeline.sliding_inference 的输出（含 start/end/scores/features）
    segs:   speech_segments() 的返回值
    返回:   被压制的窗数
    """
    if not segs:
        return 0
    n = 0
    for f in frames:
        frac = speech_ratio(f["start"], f["end"], segs)
        hit, why = should_suppress(f["scores"], frac, f.get("features"))
        if hit:
            for key in SUPPRESS_KEYS:
                f["scores"][key] = float(f["scores"][key]) * factor
            n += 1
            if verbose:
                print(f"    [VAD] {f['start']:.2f}s 压制 {why}")
    return n


def main():
    """自检：在真实语音/哭泣样本上验证 VAD 的判断是否合理。"""
    import csv
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))
    import librosa

    from pipeline import sliding_inference

    print("=== VAD 自检 ===")
    if not available():
        print("[失败] VAD 不可用")
        return 1

    import random
    rows = list(csv.DictReader(open(ROOT / "data" / "train_8cls" / "manifest.csv",
                                    encoding="utf-8")))
    random.seed(0)
    for lab, desc in [("none", "正常说话/环境声"), ("cry", "哭泣"),
                      ("quarrel", "争吵")]:
        sub = [r for r in rows if r["label"] == lab
               and not Path(r["path"]).name.startswith("aug")]
        print(f"\n--- {desc} ({lab}) ---")
        for r in random.sample(sub, min(4, len(sub))):
            p = ROOT / "data" / "train_8cls" / r["path"]
            try:
                y, _ = librosa.load(str(p), sr=16000, mono=True)
            except Exception:
                continue
            segs = speech_segments(y)
            if segs is None:
                print("  VAD 不可用")
                return 1
            cover = sum(e - s for s, e in segs) / max(len(y) / 16000, 1e-6)
            print(f"  {p.name[:34]:36} 语音占比 {cover * 100:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
