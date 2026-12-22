# -*- coding: utf-8 -*-
"""阶段 3：时间轴事件判定（本项目的核心）

把一个音频文件变成一条条"可信的事件"：滑窗推理 → 时序平滑 → 规则判定 → 冷却去抖 → events.json

用法：
    python src/pipeline.py data/raw/cry_01.wav                  # 单文件，打印事件时间线
    python src/pipeline.py data/_selftest --json out/events.json # 整个目录
    python src/pipeline.py data/raw/cry_01.wav --save-clips      # 同时保存事件音频片段
    python src/pipeline.py data/raw/cry_01.wav --sensitivity 1.5 # 阈值放宽（做灵敏度实验用）
    python src/pipeline.py data/raw/cry_01.wav --fallback-only   # 不用模型，走信号处理降级

持续型（cry/quarrel/machine/water/alarm）要求连续多窗命中；
瞬态型（impact/glass/knock）走 detect_transients 逐峰检测。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import load_backbone  # noqa: E402
from config import (BACKBONE, CLASSES, HOP_SEC, REPORTS_DIR,  # noqa: E402
                    SAMPLE_RATE, WIN_SEC)
from infer import EVENT_KEYS, classify, resolve_map  # noqa: E402

# 判定规则表：阈值、最短持续时间、冷却时间、告警等级。
# 由 _tools/tune_pipeline.py 在 holdout 录音上坐标下降搜出（F1 0.664→0.802，
# 误报文件率 12.5%→0%）；刻意选高精确率，监测场景里频繁误报比偶尔漏报更糟。
RULES = {
    "cry":     {"threshold": 0.80, "min_duration": 1.5, "cooldown": 8.0,
                "level": "info",     "min_rms_db": -50.0},
    # 激烈人声：普通说话得分 0.6~0.9、杂音 p99=0.92，故阈值 0.92 + 持续 2s
    "quarrel": {"threshold": 0.92, "min_duration": 2.0, "cooldown": 15.0,
                "level": "warning",  "min_rms_db": -45.0},
    # 瞬态类：max_peaks 限制单段最多报几次，避免一记撞击被反复检出
    "impact":  {"threshold": 0.60, "min_duration": 0.4, "cooldown": 1.0,
                "level": "critical", "min_transient": 15.0,
                "peak_gate": -45.0, "min_gap": 0.25, "max_peaks": 2},
    # 机器异响：杂音 p99=0.75，阈值 0.80 留余量
    "machine": {"threshold": 0.80, "min_duration": 2.0, "cooldown": 20.0,
                "level": "warning"},
    "glass":   {"threshold": 0.80, "min_duration": 0.3, "cooldown": 3.0,
                "level": "critical", "min_transient": 12.0,
                "peak_gate": -42.0, "min_gap": 0.70, "max_peaks": 2},
    # 警报声：杂音 p99=0.44
    "alarm":   {"threshold": 0.80, "min_duration": 0.5, "cooldown": 25.0,
                "level": "critical", "min_rms_db": -55.0},
    "knock":   {"threshold": 0.80, "min_duration": 0.2, "cooldown": 2.0,
                "level": "info",     "min_transient": 10.0,
                "peak_gate": -40.0, "min_gap": 1.00, "max_peaks": 2},
    # 水声：max_gap 4（滴水声能量断续，间隙常达 3 窗）。
    # v6 针对宿舍静音误报加严：min_rms_db=-52（底噪频谱与水流相似，模型会给
    # 0.75~1.00）；max_transient=20（拍桌 31.5、真实水声 11.6）；
    # min_duration=3.0（挡掉 1 秒左右的偶发杂音）。
    "water":   {"threshold": 0.75, "min_duration": 3.0, "cooldown": 30.0,
                "level": "info",     "min_rms_db": -52.0, "max_gap": 4,
                "max_transient": 20.0},
}

# 哪些类走"逐峰检测"（瞬态），哪些走"连续命中"（持续型）
TRANSIENT_KEYS = ["impact", "glass", "knock"]
SUSTAINED_KEYS = ["cry", "quarrel", "machine", "alarm", "water"]

# 静音保护：整段太安静时无论模型给多少分都不报事件（环境杂音 24% 误报的来源之一）。
# 中位能量低于 SILENCE_FLOOR_DBFS，或安静窗占比过高，即判为静音场景。
SILENCE_FLOOR_DBFS = -58.0
SILENCE_WIN_DBFS = -52.0
LEVEL_CN = {"info": "提示", "warning": "警告", "critical": "紧急"}
LEVEL_ICON = {"info": "[i]", "warning": "[!]", "critical": "[!!!]"}

SMOOTH_WINDOWS = 3       # 平滑窗口数（3 窗 = 1.5 秒）
IMPACT_PEAK_DB = -45.0   # 撞击的绝对响度门限
IMPACT_MIN_GAP = 0.15    # 两次撞击的最小间隔


def refine_peak_time(y, sr, t0, t1):
    """在 [t0, t1) 内用 10ms 帧能量找出真正的峰值时刻。

    滑窗粒度为 0.5 秒，直接用窗口起点当事件时间会有半秒误差；
    这里回到原始波形做一次局部峰位精修，撞击时刻能精确到 10ms。
    """
    i0, i1 = int(t0 * sr), min(len(y), int(t1 * sr))
    seg = y[i0:i1]
    hop = 160                      # 10ms @16kHz
    n = len(seg) // hop
    if n < 1:
        return round(t0, 2)
    frames = seg[:n * hop].reshape(n, hop)
    energy = (frames ** 2).sum(axis=1)
    return round(i0 / sr + float(np.argmax(energy)) * hop / sr, 2)


def detect_transients(frames, key, sensitivity=1.0, y=None, sr=SAMPLE_RATE):
    """瞬态类事件（撞击/玻璃破碎/敲门）的逐峰检测。

    瞬态只影响一两个窗口，用"连续命中"会漏掉或合并（实测拍 18 下只报 1 个）；
    glass / knock 与 impact 共用，差别只在 RULES[key] 的参数。
    """
    rule = RULES[key]
    score_thr = rule["threshold"] / max(sensitivity, 1e-6)
    peak_gate = rule.get("peak_gate", IMPACT_PEAK_DB)
    transient_gate = rule.get("min_transient", 0.0)
    min_gap = rule.get("min_gap", IMPACT_MIN_GAP)
    # 单段最多报几次：一记撞击在重叠窗里会被算成多次（FP 主因）
    max_peaks = int(rule.get("max_peaks", 99))

    # 邻域验证：ESC-50 脚步声等会给出孤立单窗高分，要求有邻居也响应
    neighbor_ratio = float(rule.get("neighbor_ratio", 0.45))
    score_arr = np.array([float(fr["scores"].get(key, 0.0)) for fr in frames],
                          dtype=float)

    cands = []
    for idx, f in enumerate(frames):
        feat = f["features"]
        # 物理判据已在 infer.score_fallback 里算进得分，这里只留最低响度保护
        if feat["rms_db"] < peak_gate and \
                feat.get("peak_db", -120.0) < peak_gate:
            continue
        score = score_arr[idx]
        if score < score_thr:
            continue
        # 邻域验证（仅音频 >= 3 窗时做）：
        #   * 短音频只有 1~2 窗，要求邻居会全灭（impact 召回 90%→2/12）；
        #   * 静音窗不算邻居——它没内容，得分低不代表不支持。
        if neighbor_ratio > 0 and score_arr.size >= 3:
            silence_line = float(rule.get("neighbor_silence_db", -50.0))
            support = 0.0
            for nb in (idx - 1, idx + 1):
                if nb < 0 or nb >= score_arr.size:
                    continue
                if frames[nb]["features"]["rms_db"] < silence_line:
                    continue        # 静音邻居不算数
                support = max(support, score_arr[nb])
            need = max(score * neighbor_ratio, score_thr * 0.6)
            if support > 0 and support < need:
                continue        # 有声邻居全都不支持 → 孤立尖峰
            # support == 0 表示唯一的有声窗就是自己，放行
        # 瞬态特征门限同样只对 >= 3 窗的音频生效：
        # DESED 撞击切片中位 0.35s，补零后 transient 只有 1~5，会被误挡
        if transient_gate and score_arr.size >= 3 \
                and feat.get("transient", 0.0) < transient_gate \
                and score < score_thr * 1.8:
            continue
        peak_t = (refine_peak_time(y, sr, f["start"], f["end"])
                  if y is not None else f["start"])
        cands.append((peak_t, score, feat))

    cands.sort(key=lambda c: -c[1])
    picked = []
    for peak_t, score, feat in cands:
        if len(picked) >= max_peaks:
            break
        if any(abs(peak_t - p[0]) < min_gap for p in picked):
            continue        # 同一记事件在重叠窗里被重复检出
        picked.append((peak_t, score, feat))

    events = []
    for peak_t, score, feat in sorted(picked, key=lambda p: p[0]):
        start = max(0.0, peak_t - 0.1)
        end = peak_t + 0.4
        events.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2),
            "type": key,
            "label": CLASSES[key],
            "score": round(score, 3),
            "level": rule["level"],
            "peak_time": peak_t,
            "evidence": {
                "rms_db": round(feat["rms_db"], 1),
                "transient": round(feat["transient"], 1),
                "peak_db": round(feat.get("peak_db", 0.0), 1),
            },
        })
    return events


# ---------------------------------------------------------------- 逐窗推理
def sliding_inference(y, sr, backbone=None, label_map=None,
                      win=WIN_SEC, hop=HOP_SEC, force_fallback=False,
                      backbone_kind=None):
    """把整段音频切成滑动窗口，逐窗识别，返回每窗结果。"""
    n_win, n_hop = int(win * sr), int(hop * sr)
    frames = []
    for start in range(0, max(1, len(y) - n_win + 1), n_hop):
        seg = y[start:start + n_win]
        if seg.size < n_win // 4:
            break
        scores, info = classify(seg, sr, backbone, label_map,
                                force_fallback=force_fallback,
                                backbone_kind=backbone_kind)
        frames.append({
            "start": start / sr,
            "end": (start + len(seg)) / sr,
            "scores": scores,
            "features": info["features"],
            "mode": info["mode"],
            "backend": info.get("backend", info["mode"]),
        })
    return frames


def smooth(frames, key, k=SMOOTH_WINDOWS, use_median=False):
    """对某一类事件的得分做时序平滑，抑制单窗抖动。

    默认中值滤波：滴水声得分在 1.0 和 0.1 之间反复跳，中值能去掉孤立尖谷。
    """
    vals = np.array([f["scores"].get(key, 0.0) for f in frames], dtype=float)
    if vals.size == 0:
        return vals
    k = max(1, int(k))
    if k == 1:
        return vals
    out = np.empty_like(vals)
    for i in range(vals.size):
        lo = max(0, i - k + 1)
        window = vals[lo:i + 1]
        out[i] = np.median(window) if use_median else window.mean()
    return out


def fill_short_gaps(hits, max_gap=2):
    """把命中序列里的短空洞填平（前后都有命中、空洞 <= max_gap 视为同一次事件）。"""
    if max_gap <= 0 or hits.size == 0:
        return hits
    out = hits.copy()
    n = out.size
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        # [i, j) 是空洞；两侧都有命中才填
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = True
        i = j
    return out


# ---------------------------------------------------------------- 自定义类别支持
def _custom_rules():
    try:
        import custom_classes
        return custom_classes.rules()
    except Exception:
        return {}


def rule_for(key):
    """取某一类的判定规则：内置类别查 RULES，自定义类别查注册表。"""
    if key in RULES:
        return RULES[key]
    return _custom_rules().get(key) or {
        "threshold": 0.70, "min_duration": 1.0, "cooldown": 10.0,
        "level": "info", "label": key, "color": "#64748b"}


def label_for(key):
    if key in CLASSES:
        return CLASSES[key]
    return (_custom_rules().get(key) or {}).get("label") or key


# ---------------------------------------------------------------- 事件判定
def decide(frames, sensitivity=1.0, y=None, sr=SAMPLE_RATE):
    """把逐窗得分变成事件列表。sensitivity > 1 表示更灵敏（阈值更低）。

    按时间形态分两条路径：
      * 持续型（SUSTAINED_KEYS + 自定义新类）→ 连续命中 + 最短持续时间
      * 瞬态型（TRANSIENT_KEYS）→ 逐峰检测（1 秒窗里只有 1~2 窗命中，连续命中会全漏）
    """
    events = []
    if not frames:
        return events
    STATS["vad_suppressed"] = 0
    last_fire = {}

    # ---- 静音保护：太安静的环境不该报任何事件 ----
    # 只统计有声窗（静音窗 log10 下溢成 -200，会把中位数拉下去）；
    # 安静窗占比阈值放宽到 90%（"响 2 秒 + 静音 7 秒"的样本占 78%）。
    rms_arr = np.array([f["features"]["rms_db"] for f in frames])
    audible = rms_arr[rms_arr > -100.0]        # 过滤下溢的 -200
    if audible.size == 0:
        # 整段都是数字静音，肯定没有事件
        STATS["silence_skipped"] = True
        return events
    med_db = float(np.median(audible))
    quiet_frac = float(np.mean(rms_arr < SILENCE_WIN_DBFS))
    if med_db < SILENCE_FLOOR_DBFS or quiet_frac > 0.90:
        STATS["silence_skipped"] = True
        return events
    STATS["silence_skipped"] = False

    # ---- VAD 前置过滤：压制"正常说话被误判成哭泣/激烈人声" ----
    # 是平稳说话时把这两类得分压到 25%（见 vad.py）；VAD 不可用则自动跳过。
    try:
        import vad
        if vad.available():
            segs = vad.speech_segments(y) if y is not None else None
            if segs:
                n_sup = vad.apply_vad_filter(frames, segs)
                if n_sup:
                    STATS["vad_suppressed"] = n_sup
    except Exception:
        pass        # VAD 是增强项，失败不能影响识别

    # 自定义新类不在内置 RULES 里，只要它出现在逐窗得分中就按持续型判定
    custom_keys = [k for k in frames[0]["scores"] if k not in RULES]
    for key in list(SUSTAINED_KEYS) + custom_keys:
        rule = rule_for(key)
        thr = rule["threshold"] / max(sensitivity, 1e-6)
        # 内置持续型用中值滤波；自定义类命中较零散，不做平滑
        smoothed = smooth(frames, key, k=(SMOOTH_WINDOWS if key in RULES else 1),
                          use_median=True)

        # 先算每窗是否命中（含各类物理门限）
        hits = np.zeros(len(frames), dtype=bool)
        for i, f in enumerate(frames):
            if smoothed[i] < thr:
                continue
            feat = f["features"]
            if "min_rms_db" in rule and feat["rms_db"] < rule["min_rms_db"]:
                continue
            if "min_transient" in rule and feat["transient"] < rule["min_transient"] \
                    and smoothed[i] < thr * 1.6:
                continue
            if "min_harmonicity" in rule and\
                    feat["harmonicity"] < rule["min_harmonicity"]:
                continue
            # 物理约束：持续型事件不可能是瞬态。
            # 拍桌第一窗曾被误判成水声 0.92，但拍桌瞬态比 31.5、真实水声 11.6。
            if rule.get("max_transient") is not None \
                    and feat["transient"] > rule["max_transient"]:
                continue
            hits[i] = True

        # 填平短空洞，避免一个事件被切成碎片后反复报/全漏
        hits = fill_short_gaps(hits, int(rule.get("max_gap", 2)))

        run = []
        for i in range(len(frames)):
            if hits[i]:
                run.append(i)
                continue
            if run:
                events.extend(_emit(key, rule, frames, smoothed, run, last_fire))
                run = []
        if run:
            events.extend(_emit(key, rule, frames, smoothed, run, last_fire))

    for key in TRANSIENT_KEYS:
        if key in RULES:
            events.extend(detect_transients(frames, key, sensitivity, y=y, sr=sr))

    events.sort(key=lambda e: (e["start"], e["type"]))
    events = suppress_overlaps(events)
    for i, evt in enumerate(events, start=1):
        evt["id"] = i
    return events


STATS = {"suppressed": 0}

# 类型优先关系：值为"哪些类型比它更特异"，得分接近时优先保留更特异的那一类。
# 依据：婴儿哭声每窗会被额外判成争吵 0.36~0.53；玻璃碎裂必伴随冲击；
# 敲门是有节律的轻冲击；报警器常被家电运转模型误判。
PRIORITY_OVER = {
    "quarrel": ("cry", "machine"),
    "impact": ("glass", "knock"),
    "machine": ("alarm",),
}


def suppress_overlaps(events):
    """事件互斥：同一时间段只保留最可能的那一类事件。

    规则一：按得分从高到低遍历，与已保留的不同类型事件重叠时被抑制；
    规则二：更特异的类型有优先权（见 PRIORITY_OVER）。
    """
    STATS["suppressed"] = 0
    kept = []
    for evt in sorted(events, key=lambda e: -e["score"]):
        hit = any(o["type"] != evt["type"]
                  and o["start"] < evt["end"] and evt["start"] < o["end"]
                  for o in kept)
        if not hit and evt["type"] in PRIORITY_OVER:
            # 哭声/机器声比"激烈人声"更特异：得分不低于它时保留前者
            hit = any(o["type"] in PRIORITY_OVER[evt["type"]]
                      and o["score"] >= evt["score"]
                      and o["start"] < evt["end"] and evt["start"] < o["end"]
                      for o in events)
        if hit:
            STATS["suppressed"] += 1
            continue
        kept.append(evt)
    kept.sort(key=lambda e: (e["start"], e["type"]))
    return kept


def _emit(key, rule, frames, smoothed, run, last_fire):
    """持续型事件（哭泣/争吵/机器异响）：把一段连续命中的窗口合成一个事件。"""
    start = frames[run[0]]["start"]
    end = frames[run[-1]]["end"]
    peak_idx = max(run, key=lambda i: smoothed[i])
    duration = end - start

    # 短音频自适应：素材只有几秒时，最短持续时间按可用长度等比缩小，
    # 保底 0.5 秒（否则一两个窗的抖动就会报事件）。
    audio_cover = frames[-1]["end"] - frames[0]["start"] if frames else 0.0
    min_dur = rule["min_duration"]
    if audio_cover > 0 and audio_cover < min_dur:
        # 能容忍的最短时长：至少 0.5s，且不超过音频总长的 60%
        min_dur = max(0.5, min(min_dur, 0.6 * audio_cover))
    if duration + 1e-9 < min_dur:
        return []
    if start - last_fire.get(key, -1e9) < rule["cooldown"]:
        return []          # 冷却期内，视为同一次事件的延续
    last_fire[key] = end
    peak = float(smoothed[peak_idx])
    feat = frames[peak_idx]["features"]
    evt = {
        "start": round(start, 2),
        "end": round(end, 2),
        "duration": round(duration, 2),
        "type": key,
        "label": label_for(key),
        "score": round(peak, 3),
        "level": rule["level"],
        "peak_time": round(frames[peak_idx]["start"], 2),
        "evidence": {
            "rms_db": round(feat["rms_db"], 1),
            "transient": round(feat["transient"], 1),
            "harmonicity": round(feat["harmonicity"], 3),
            "flux": round(feat["flux"], 3),
        },
    }
    if rule.get("color"):
        evt["color"] = rule["color"]
    return [evt]


# ---------------------------------------------------------------- 输出
def print_timeline(frames, events):
    if not frames:
        print("  （音频太短，没有可分析的窗口）")
        return
    total = frames[-1]["end"]
    width = 60
    print(f"\n  事件时间线（总长 {total:.1f}s，每格 {total / width:.2f}s）")
    for key in frames[0]["scores"]:
        if key == "noise":
            continue
        smoothed = smooth(frames, key)
        thr = rule_for(key)["threshold"]
        line = "".join("#" if v >= thr else "." for v in
                       [smoothed[min(int(i * len(smoothed) / width),
                                     len(smoothed) - 1)] for i in range(width)])
        print(f"    {label_for(key):<9} |{line}|")
    print(f"    {'':<9} 检测到 {len(events)} 个事件：")
    for evt in events:
        icon = LEVEL_ICON[evt["level"]]
        print(f"      {icon} {evt['start']:>6.2f}s ~ {evt['end']:>6.2f}s  "
              f"{evt['label']}（{LEVEL_CN[evt['level']]}，得分 {evt['score']}，"
              f"持续 {evt['duration']}s）")


def process_file(path, backbone, label_map, sensitivity=1.0,
                 force_fallback=False, save_clips=False, backbone_kind=None):
    import librosa
    import soundfile as sf

    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    frames = sliding_inference(y, sr, backbone, label_map,
                               force_fallback=force_fallback,
                               backbone_kind=backbone_kind)
    events = decide(frames, sensitivity=sensitivity, y=y, sr=sr)
    mode = frames[0]["mode"] if frames else "n/a"

    print(f"=== {path.name} ===  时长 {len(y) / sr:.2f}s  窗口 {len(frames)} 个  模式 {mode}")
    print_timeline(frames, events)

    if save_clips and events:
        clip_dir = REPORTS_DIR / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
        for evt in events:
            i0, i1 = int(evt["start"] * sr), int(evt["end"] * sr)
            clip = clip_dir / f"{path.stem}_evt{evt['id']:02d}_{evt['type']}.wav"
            sf.write(clip, y[i0:i1], sr, subtype="PCM_16")
            evt["clip"] = str(clip.relative_to(REPORTS_DIR.parent))
    return {"file": path.name, "duration": round(len(y) / sr, 2),
            "mode": mode, "events": events,
            "windows": [{"start": round(f["start"], 2), "scores": f["scores"]}
                        for f in frames]}


def main():
    p = argparse.ArgumentParser(description="阶段3：时间轴事件判定")
    p.add_argument("targets", nargs="+", help="wav 文件或目录")
    p.add_argument("--json", help="结果写入的 json 路径")
    p.add_argument("--sensitivity", type=float, default=1.0, help="灵敏度，>1 更灵敏")
    p.add_argument("--save-clips", action="store_true", help="保存事件音频片段")
    p.add_argument("--fallback-only", action="store_true", help="只用信号处理降级路径")
    p.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"],
                   help=f"骨干网络（默认 {BACKBONE}）")
    args = p.parse_args()

    backbone = label_map = None
    mode_note = "信号处理降级（--fallback-only）"
    if not args.fallback_only:
        loaded, err = load_backbone(args.backbone)
        if loaded is None:
            mode_note = f"信号处理降级（原因：{err}）"
        else:
            backbone = loaded
            labels = backbone.labels()
            label_map, _ = resolve_map(labels, verbose=False)
            mode_note = f"{backbone.name} 骨干"
    print(f"[识别模式] {mode_note}")
    print(f"[判定参数] 灵敏度 {args.sensitivity}，平滑 {SMOOTH_WINDOWS} 窗，"
          f"冷却 " + "、".join(f"{CLASSES[k]}{int(RULES[k]['cooldown'])}s" for k in EVENT_KEYS))

    files = []
    for t in args.targets:
        path = Path(t)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.wav")))
        elif path.exists():
            files.append(path)
        else:
            print(f"[跳过] 找不到 {path}")
    if not files:
        print("[错误] 没有可处理的 wav 文件")
        return 1

    results = [process_file(f, backbone, label_map, args.sensitivity,
                            args.fallback_only, args.save_clips,
                            backbone_kind=args.backbone) for f in files]

    total_events = sum(len(r["events"]) for r in results)
    print(f"\n[汇总] 处理 {len(results)} 个文件，共检测到 {total_events} 个事件")
    if total_events:
        from collections import Counter
        cnt = Counter(e["type"] for r in results for e in r["events"])
        print("        按类型：" + "、".join(f"{label_for(k)} {v}" for k, v in cnt.items()))

    out = Path(args.json) if args.json else (REPORTS_DIR / "events.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[完成] 事件记录已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
