# -*- coding: utf-8 -*-
"""方案 0：对带标签样本做漏报 / 误判 / 误报归因。

读取 data/feedback/<标签>/*.wav（由 _tools/collect_samples.py 采集），
也支持 --include-uploads 把 data/uploads 里带 label 的上传录音一起诊断。

输出：
  * 每个文件：期望类别、是否命中/漏报/误判/误报、期望类最高分/中位分、
    Top-3 类别得分、最终事件、未命中的原因（分数不够 / 哪条物理门控 /
    被环境校准当底噪 / 投票或最短持续不足）
  * 每个标签的汇总表与归因结论
  * reports/diagnose_feedback.json

用法：
    python _tools\diagnose_samples.py
    python _tools\diagnose_samples.py --include-uploads
    python _tools\diagnose_samples.py --no-calibration
    python _tools\diagnose_samples.py --dir data\feedback
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from backbones import load_backbone  # noqa: E402
from calibration import apply_to_frame, get_active_profile  # noqa: E402
from config import SAMPLE_RATE  # noqa: E402
from infer import resolve_map  # noqa: E402
from pipeline import (TRANSIENT_KEYS, decide,  # noqa: E402
                      sliding_inference)
from policy import PolicyEngine, rule_for  # noqa: E402

FEEDBACK_DIR = ROOT / "data" / "feedback"
UPLOADS_DIR = ROOT / "data" / "uploads"

# 中文/英文标签别名 -> 内置类别 key；none 表示负样本（不该报任何事件）
LABEL_ALIASES = {
    "cry": "cry", "哭泣": "cry", "哭声": "cry", "哭": "cry",
    "quarrel": "quarrel", "交谈": "quarrel", "谈话": "quarrel",
    "激烈人声": "quarrel", "争吵": "quarrel",
    "impact": "impact", "撞击": "impact", "撞击/掉落": "impact",
    "拍桌": "impact", "拍手": "impact", "掉落": "impact",
    "machine": "machine", "机器": "machine", "机器异响": "machine",
    "风扇": "machine",
    "glass": "glass", "玻璃": "glass", "玻璃破碎": "glass",
    "alarm": "alarm", "警报": "alarm", "警报声": "alarm",
    "knock": "knock", "敲门": "knock", "敲桌子": "knock",
    "water": "water", "水声": "water", "水声/漏水": "water", "流水": "water",
    "none": "none", "noise": "none", "negative": "none",
    "安静": "none", "静音": "none", "背景": "none", "底噪": "none",
    "负样本": "none", "正常说话": "none", "说话": "none", "环境音": "none",
}

LABEL_CN = {
    "cry": "哭泣", "quarrel": "交谈", "impact": "撞击", "machine": "机器",
    "glass": "玻璃", "alarm": "警报", "knock": "敲门", "water": "水声",
    "none": "负样本",
}


def map_label(raw: str):
    s = str(raw or "").strip()
    if not s:
        return None
    low = s.lower()
    if s in LABEL_ALIASES:
        return LABEL_ALIASES[s]
    if low in LABEL_ALIASES:
        return LABEL_ALIASES[low]
    if s.startswith("custom:"):
        return s
    try:
        import custom_classes as cc
        for c in cc.list_classes():
            if s == c.get("name") or s == c.get("key"):
                return c["key"]
    except Exception:
        pass
    return None


def collect_files(feedback_dir: Path, include_uploads: bool):
    """返回 [(path, expected_key, label_dir)]；未知标签会被跳过。"""
    items = []
    if feedback_dir.exists():
        for p in sorted(feedback_dir.rglob("*.wav")):
            raw = p.parent.name if p.parent != feedback_dir else p.stem.split("_")[0]
            key = map_label(raw)
            if key is None:
                print(f"[跳过] {p.name}：无法识别标签「{raw}」")
                continue
            items.append((p, key, raw))
    if include_uploads:
        idx = UPLOADS_DIR / "index.csv"
        if idx.exists():
            with open(idx, encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    f = UPLOADS_DIR / row.get("file", "")
                    if not f.exists():
                        continue
                    key = map_label(row.get("label", ""))
                    if key is None:
                        continue
                    items.append((f, key, row.get("label", "")))
    return items


def analyze_file(path: Path, expected: str, bb, lm, profile):
    import librosa

    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    frames = sliding_inference(y, sr, bb, lm, backbone_kind="ced")
    if not frames:
        return None

    # 与实时流一致：先按当前环境画像调整得分
    work, amb_flags = [], []
    for f in frames:
        if profile:
            nf, amb = apply_to_frame(f, profile)
        else:
            nf, amb = f, False
        work.append(nf)
        amb_flags.append(bool(amb))

    # 最终事件（与离线 pipeline 一致：策略引擎 + 瞬态 + 互斥）
    events = decide(frames, sensitivity=1.0, y=None, sr=sr)
    ev_types = [e["type"] for e in events]

    # 诊断：逐窗检查期望类别的分数、门控、状态机
    scores = [float(f["scores"].get(expected, 0.0)) for f in work] \
        if expected != "none" else []
    max_score = float(max(scores)) if scores else 0.0
    med_score = float(np.median(scores)) if scores else 0.0

    top_classes = []
    for k in frames[0]["scores"]:
        if k == "noise":
            continue
        vals = [float(f["scores"].get(k, 0.0)) for f in work]
        top_classes.append((k, max(vals)))
    top_classes.sort(key=lambda x: -x[1])

    verdict = ""
    reason = ""
    hits = 0
    ever_candidate = False
    ever_active = False
    reason_counter = Counter()

    if expected == "none":
        verdict = "正确拒识" if not events else "误报"
        if events:
            reason = "出现事件:" + ",".join(sorted(set(ev_types)))
    else:
        rule = rule_for(expected)
        thr = float(rule.get("threshold", 0.7))
        eng = PolicyEngine(profile=profile, emit_mode="end")
        is_transient = expected in TRANSIENT_KEYS
        for f, amb in zip(work, amb_flags):
            eng.step(f, emit_mode="end")
            st = eng.states.get(expected)
            if st is not None:
                if st.state == "CANDIDATE":
                    ever_candidate = True
                elif st.state == "ACTIVE":
                    ever_active = True
            if not is_transient:
                ok, why = eng._gate(f["features"], rule, amb, expected)
                sc = float(f["scores"].get(expected, 0.0))
                if ok and sc >= thr:
                    hits += 1
                else:
                    reason_counter[why if not ok else "score_below_threshold"] += 1
        if expected in ev_types:
            verdict = "命中"
        elif events:
            verdict = "误判"
            reason = "判成:" + ",".join(sorted(set(ev_types)))
        else:
            verdict = "漏报"
            if is_transient:
                reason = "分数低于阈值" if max_score < thr else "瞬态门控/邻域/峰值未通过"
            elif hits == 0:
                why = reason_counter.most_common(1)[0][0] if reason_counter else "无窗"
                reason = "窗口未命中:" + why
            elif ever_active:
                reason = "已激活但被互斥抑制"
            elif ever_candidate:
                reason = "候选未确认(投票/最短持续不足)"
            else:
                reason = "其他"

    return {
        "file": path.name,
        "path": str(path),
        "expected": expected,
        "verdict": verdict,
        "reason": reason,
        "max_score": round(max_score, 3),
        "median_score": round(med_score, 3),
        "top": [(k, round(v, 3)) for k, v in top_classes[:3]],
        "events": [{"type": e["type"], "start": e["start"], "end": e["end"],
                    "score": e["score"]} for e in events],
        "hits": hits,
        "windows": len(frames),
        "reason_counts": dict(reason_counter),
    }


def _label_name(key: str) -> str:
    if key in LABEL_CN:
        return LABEL_CN[key]
    return key


def main():
    ap = argparse.ArgumentParser(description="带标签样本漏报/误判/误报归因")
    ap.add_argument("--dir", default=str(FEEDBACK_DIR), help="反馈样本目录")
    ap.add_argument("--include-uploads", action="store_true",
                    help="同时诊断 data/uploads 里带 label 的上传录音")
    ap.add_argument("--no-calibration", action="store_true",
                    help="忽略当前启用的环境校准画像（默认使用）")
    ap.add_argument("--json", default=str(ROOT / "reports" / "diagnose_feedback.json"))
    ap.add_argument("--limit", type=int, default=0, help="最多分析多少个文件")
    args = ap.parse_args()

    items = collect_files(Path(args.dir), args.include_uploads)
    if args.limit > 0:
        items = items[:args.limit]
    if not items:
        print("[空] 没有找到带标签样本。")
        print("先采集：python _tools\\collect_samples.py --label 哭泣 --seconds 3 --count 5")
        print("或加 --include-uploads 诊断上传过的录音")
        return 1

    profile = None if args.no_calibration else get_active_profile()
    if profile:
        print(f"[校准] 使用当前环境画像：{profile.get('name')} "
              f"(底噪中位 {profile.get('rms_db_median')} dBFS)")
    else:
        print("[校准] 未启用")

    bb, err = load_backbone("ced")
    if bb is None:
        print(f"[错误] 骨干加载失败：{err}")
        return 1
    lm, _ = resolve_map(bb.labels(), verbose=False)
    print(f"[模型] {bb.name}，样本 {len(items)} 个\n")

    results = []
    for i, (path, expected, raw) in enumerate(items, 1):
        try:
            res = analyze_file(path, expected, bb, lm, profile)
        except Exception as exc:
            print(f"[{i}/{len(items)}] {path.name} 分析失败：{type(exc).__name__}: {exc}")
            continue
        if res is None:
            print(f"[{i}/{len(items)}] {path.name} 太短，跳过")
            continue
        res["label_raw"] = raw
        results.append(res)
        exp_cn = _label_name(expected)
        top_txt = " ".join(f"{_label_name(k)}={v:.2f}" for k, v in res["top"])
        ev_txt = "；".join(f"{_label_name(e['type'])}@{e['start']}-{e['end']}({e['score']})"
                           for e in res["events"]) or "无"
        line = (f"[{i}/{len(items)}] {res['verdict']}  {path.name}\n"
                f"    期望={exp_cn}  期望类最高/中位={res['max_score']:.3f}/{res['median_score']:.3f}"
                f"  命中窗={res['hits']}/{res['windows']}\n"
                f"    Top3: {top_txt}\n"
                f"    事件: {ev_txt}")
        if res["reason"]:
            line += f"\n    归因: {res['reason']}"
        print(line + "\n")

    if not results:
        return 1

    # ---- 汇总表 ----
    by_label = defaultdict(lambda: {"n": 0, "命中": 0, "漏报": 0, "误判": 0,
                                    "正确拒识": 0, "误报": 0, "scores": [],
                                    "reasons": Counter()})
    fail_reasons = Counter()
    for r in results:
        d = by_label[r["expected"]]
        d["n"] += 1
        d[r["verdict"]] += 1
        if r["expected"] != "none":
            d["scores"].append(r["max_score"])
        if r["reason"]:
            d["reasons"][r["reason"]] += 1
            fail_reasons[r["reason"]] += 1

    print("=" * 86)
    print(f"{'标签':<10}{'样本':>5}{'命中':>5}{'漏报':>5}{'误判':>5}{'正确拒识':>8}{'误报':>5}"
          f"  {'最高分中位':>8}  主要失败原因")
    print("-" * 86)
    for key, d in sorted(by_label.items()):
        med = float(np.median(d["scores"])) if d["scores"] else 0.0
        main_reason = d["reasons"].most_common(1)[0][0] if d["reasons"] else "-"
        print(f"{_label_name(key):<10}{d['n']:>5}{d['命中']:>5}{d['漏报']:>5}{d['误判']:>5}"
              f"{d['正确拒识']:>8}{d['误报']:>5}  {med:>8.3f}  {main_reason}")
    print("=" * 86)

    # ---- 归因结论 ----
    print("\n[归因结论]")
    gate_cnt = sum(v for k, v in fail_reasons.items()
                   if k.startswith("窗口未命中:") and "gate" not in k
                   and k != "窗口未命中:score_below_threshold")
    score_cnt = fail_reasons.get("窗口未命中:score_below_threshold", 0)
    ambient_cnt = sum(v for k, v in fail_reasons.items()
                      if "ambient_like" in k or "min_rms_db" in k)
    gate_specific = Counter()
    for k, v in fail_reasons.items():
        if k.startswith("窗口未命中:"):
            why = k.split(":", 1)[1]
            if why != "score_below_threshold":
                gate_specific[why] += v
    vote_cnt = fail_reasons.get("候选未确认(投票/最短持续不足)", 0)
    wrong_cnt = sum(d["误判"] for d in by_label.values())
    fp_cnt = sum(d["误报"] for d in by_label.values())
    print(f"  · 模型分数不够（所有窗都低于阈值）：{score_cnt} 个样本")
    print(f"  · 物理门控/环境校准挡住：{ambient_cnt + gate_cnt} 个样本；"
          f"主要门控：{dict(gate_specific.most_common(4))}")
    print(f"  · 候选未确认（投票/最短持续）：{vote_cnt} 个样本")
    print(f"  · 类别判错：{wrong_cnt} 个样本；负样本误报：{fp_cnt} 个样本")
    if score_cnt >= max(1, len(results) // 3):
        print("  → 主要是模型分数低（域偏移/模仿声分布外）：优先补样本做反馈重训（方案2），"
              "或缩小到物理特征明显的类别（方案5）。")
    elif gate_cnt + ambient_cnt >= max(1, len(results) // 3):
        print("  → 主要是被门控/校准挡住：优先放宽对应门控或校准设置（方案3）。")
    elif vote_cnt >= max(1, len(results) // 3):
        print("  → 主要是投票/最短持续太严：放宽 N-of-M 或 min_duration（方案3）。")
    elif wrong_cnt or fp_cnt:
        print("  → 主要是类别混淆/误报：补对应负样本或调整类别仲裁（方案2/3）。")
    else:
        print("  → 当前样本基本都能命中，继续扩大样本量复测。")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "calibration": profile.get("name") if profile else None,
            "total": len(results),
            "summary": {k: {**{kk: vv for kk, vv in d.items()
                               if kk not in ("reasons", "scores")},
                            "reasons": dict(d["reasons"])}
                        for k, d in by_label.items()},
            "fail_reasons": dict(fail_reasons),
            "files": results,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[报告] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
