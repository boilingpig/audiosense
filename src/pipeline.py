# -*- coding: utf-8 -*-
"""阶段 3：时间轴事件判定（本项目的核心）

把一个音频文件变成一条条"可信的事件"：滑窗推理 → 时序平滑 → 规则判定 → 冷却去抖 → events.json

用法：
    python src/pipeline.py data/raw/cry_01.wav                  # 单文件，打印事件时间线
    python src/pipeline.py data/_selftest --json out/events.json # 整个目录
    python src/pipeline.py data/raw/cry_01.wav --save-clips      # 同时保存事件音频片段
    python src/pipeline.py data/raw/cry_01.wav --sensitivity 1.5 # 阈值放宽（做灵敏度实验用）
    python src/pipeline.py data/raw/cry_01.wav --fallback-only   # 不用模型，走信号处理降级

判定逻辑（对应文档1 的 4.2 节）：
    哭泣：哭声得分平滑后超阈值，且持续 >= 2 秒
    争吵：喊叫得分平滑后超阈值，且响度突增（rms_db 高）、持续 >= 1.5 秒
    撞击：瞬态比突增（>3.5）且撞击得分达标 —— 瞬态是瞬时的，不要求持续
    机器：异响得分持续 >= 3 秒（稳态异常），并要求谐波性/低频占比达标
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CLASSES, HOP_SEC, RAW_DIR, REPORTS_DIR,  # noqa: E402
                    SAMPLE_RATE, WIN_SEC)
from infer import EVENT_KEYS, classify, load_tagger, resolve_map  # noqa: E402

# 判定规则表：阈值、最短持续时间、冷却时间、告警等级
RULES = {
    "cry":     {"threshold": 0.28, "min_duration": 1.5, "cooldown": 8.0,
                "level": "info",     "min_rms_db": -50.0},
    "quarrel": {"threshold": 0.32, "min_duration": 1.5, "cooldown": 10.0,
                "level": "warning",  "min_rms_db": -38.0},
    "impact":  {"threshold": 0.30, "min_duration": 0.4, "cooldown": 1.0,
                "level": "critical", "min_transient": 40.0},
    "machine": {"threshold": 0.35, "min_duration": 3.0, "cooldown": 20.0,
                "level": "warning",  "min_harmonicity": 0.25},
}
LEVEL_CN = {"info": "提示", "warning": "警告", "critical": "紧急"}
LEVEL_ICON = {"info": "[i]", "warning": "[!]", "critical": "[!!!]"}

SMOOTH_WINDOWS = 3   # 滑动平均窗口数（3 窗 = 覆盖 1.5 秒）
IMPACT_PEAK_DB = -45.0   # 撞击的绝对响度门限（安静房间里的呼吸声不该算撞击）
IMPACT_MIN_GAP = 0.15    # 两次撞击的最小时间间隔（超过这个才算两记）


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


def detect_impacts(frames, sensitivity=1.0, y=None, sr=SAMPLE_RATE):
    """撞击/掉落：逐峰检测，而不是"连续命中"。

    为什么不复用持续型事件的判定：一记拍手只影响一两个窗口，
    一串密集撞击在"连续命中"逻辑下会被合并成一个超长事件（实测拍 18 下只报了 1 个）。
    """
    rule = RULES["impact"]
    score_thr = rule["threshold"] / max(sensitivity, 1e-6)
    cands = []
    for i, f in enumerate(frames):
        feat = f["features"]
        # 判定只看融合得分（物理判据已经在 infer.score_fallback 里算进得分了，
        # 这里再卡一次硬门限会把模型识别出的碎玻璃/掌声挡掉）。
        # 只保留一个最低响度保护，避免把静音窗里的数值噪声当事件。
        if feat["rms_db"] < IMPACT_PEAK_DB and feat.get("peak_db", -120.0) < IMPACT_PEAK_DB:
            continue
        if f["scores"]["impact"] < score_thr:
            continue
        peak_t = refine_peak_time(y, sr, f["start"], f["end"]) if y is not None else f["start"]
        cands.append((peak_t, float(f["scores"]["impact"]), feat))

    cands.sort(key=lambda c: -c[1])
    picked = []
    for peak_t, score, feat in cands:
        if any(abs(peak_t - p[0]) < IMPACT_MIN_GAP for p in picked):
            continue        # 同一记撞击在重叠窗里被重复检出
        picked.append((peak_t, score, feat))

    events = []
    for peak_t, score, feat in sorted(picked, key=lambda p: p[0]):
        start = max(0.0, peak_t - 0.1)
        end = peak_t + 0.4
        events.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2),
            "type": "impact",
            "label": CLASSES["impact"],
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
def sliding_inference(y, sr, tagger=None, labels=None, label_map=None,
                      win=WIN_SEC, hop=HOP_SEC, force_fallback=False):
    """把整段音频切成滑动窗口，逐窗识别，返回每窗结果。"""
    n_win, n_hop = int(win * sr), int(hop * sr)
    frames = []
    for start in range(0, max(1, len(y) - n_win + 1), n_hop):
        seg = y[start:start + n_win]
        if seg.size < n_win // 4:
            break
        scores, info = classify(seg, sr, tagger, labels, label_map,
                                force_fallback=force_fallback)
        frames.append({
            "start": start / sr,
            "end": (start + len(seg)) / sr,
            "scores": scores,
            "features": info["features"],
            "mode": info["mode"],
        })
    return frames


def smooth(frames, key, k=SMOOTH_WINDOWS):
    """对某一类事件的得分做滑动平均，抑制单窗抖动（降低误报的关键）。"""
    vals = np.array([f["scores"][key] for f in frames], dtype=float)
    if vals.size == 0:
        return vals
    out = np.empty_like(vals)
    for i in range(vals.size):
        lo = max(0, i - k + 1)
        out[i] = vals[lo:i + 1].mean()
    return out


# ---------------------------------------------------------------- 自定义类别支持
def _custom_rules():
    try:
        import custom_classes
        return custom_classes.rules()
    except Exception:
        return {}


def rule_for(key):
    """取某一类的判定规则：内置四类查 RULES，自定义类别查注册表，都没有用默认值。"""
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

    撞击/掉落走逐峰检测（detect_impacts），其余（含自定义新类）走持续型判定。
    """
    events = []
    if not frames:
        return events
    last_fire = {}

    for key in list(frames[0]["scores"].keys()):
        if key == "impact":
            continue
        rule = rule_for(key)
        thr = rule["threshold"] / max(sensitivity, 1e-6)
        # 自定义类（不在内置 RULES 里）命中往往比较零散，不做平滑，最短 0.5 秒即可
        smoothed = smooth(frames, key, k=(SMOOTH_WINDOWS if key in RULES else 1))

        run = []
        for i, f in enumerate(frames):
            hit = smoothed[i] >= thr
            if hit:
                feat = f["features"]
                if "min_rms_db" in rule and feat["rms_db"] < rule["min_rms_db"]:
                    hit = False
                if "min_transient" in rule and feat["transient"] < rule["min_transient"] \
                        and smoothed[i] < thr * 1.6:
                    hit = False
                if "min_harmonicity" in rule and feat["harmonicity"] < rule["min_harmonicity"]:
                    hit = False
            if hit:
                run.append(i)
                continue
            if run:
                events.extend(_emit(key, rule, frames, smoothed, run, last_fire))
                run = []
        if run:
            events.extend(_emit(key, rule, frames, smoothed, run, last_fire))

    events.extend(detect_impacts(frames, sensitivity, y=y, sr=sr))
    events.sort(key=lambda e: (e["start"], e["type"]))
    events = suppress_overlaps(events)
    for i, evt in enumerate(events, start=1):
        evt["id"] = i
    return events


STATS = {"suppressed": 0}

# 类型优先关系：值为"哪些类型比它更特异"。争吵最容易和其他类混淆，
# 因此哭泣、机器异响在得分接近时优先保留。
PRIORITY_OVER = {"quarrel": ("cry", "machine")}


def suppress_overlaps(events):
    """事件互斥：同一时间段只保留最可能的那一类事件。

    规则一：按得分从高到低遍历，与已保留的**不同类型**事件重叠时被抑制
            （同一段声音不该同时报成"哭泣 + 撞击 + 争吵"）。
    规则二：哭泣对争吵有优先权 —— 哭声与喊叫在声学上高度重叠，
            实测真实婴儿哭声会被额外报成争吵（每窗 0.36~0.53），
            因此在哭泣得分达到争吵得分的 80% 时，优先保留哭泣。
    """
    STATS["suppressed"] = 0
    kept = []
    for evt in sorted(events, key=lambda e: -e["score"]):
        hit = any(o["type"] != evt["type"]
                  and o["start"] < evt["end"] and evt["start"] < o["end"]
                  for o in kept)
        if not hit and evt["type"] in PRIORITY_OVER:
            # 哭声/机器声比"争吵"更特异：得分不低于它时优先保留前者（原来的 80% 门槛会压掉真实争吵，已修正）。
            # 依据：实测真实婴儿哭声每窗被额外判成争吵 0.36~0.53；
            #       引擎声（模型给出 Engine 0.54）会被信号处理判成争吵 0.475。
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
    if duration + 1e-9 < rule["min_duration"]:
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
def print_timeline(path, frames, events):
    if not frames:
        print("  （音频太短，没有可分析的窗口）")
        return
    total = frames[-1]["end"]
    width = 60
    print(f"\n  事件时间线（总长 {total:.1f}s，每格 {total / width:.2f}s）")
    for key in list(frames[0]["scores"].keys()):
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


def process_file(path, tagger, labels, label_map, sensitivity=1.0,
                 force_fallback=False, save_clips=False):
    import librosa
    import soundfile as sf

    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    frames = sliding_inference(y, sr, tagger, labels, label_map,
                               force_fallback=force_fallback)
    events = decide(frames, sensitivity=sensitivity, y=y, sr=sr)
    mode = frames[0]["mode"] if frames else "n/a"

    print(f"=== {path.name} ===  时长 {len(y) / sr:.2f}s  窗口 {len(frames)} 个  模式 {mode}")
    print_timeline(path, frames, events)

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
    args = p.parse_args()

    tagger = labels = label_map = None
    mode_note = "信号处理降级（--fallback-only）"
    if not args.fallback_only:
        loaded, err = load_tagger()
        if loaded is None:
            mode_note = f"信号处理降级（原因：{err}）"
        else:
            tagger, labels = loaded
            label_map, _ = resolve_map(labels)
            mode_note = "PANNs CNN14 预训练模型"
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

    results = [process_file(f, tagger, labels, label_map, args.sensitivity,
                            args.fallback_only, args.save_clips) for f in files]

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
