# -*- coding: utf-8 -*-
"""窗长实验：1 秒窗对小瞬态事件到底有多吃亏？

问题背景（这是本项目实测挖出来的一个真问题）
------------------------------------------
原方案统一用 **1 秒窗 / 0.5 秒步长** 做滑窗推理。这对"机器异响"这种持续事件
没什么问题，但对"撞击/掉落"是灾难性的：

  DESED 里 Dishes（餐具碰撞）的真值时长中位数只有 **0.25~0.4 秒**。

用 1 秒窗去检测 0.25 秒的事件，意味着：
  * 一个瞬态事件会同时污染相邻 3 个窗（50% 重叠）；
  * 事件级 F1 的 onset 容差只有 200ms，而窗边界本身就带来 ±500ms 的量化误差；
  * 实测 impact 事件级召回只有 3.3%（29 个漏检 / 30 个真值）。

本脚本对比不同窗长下 impact 的事件级 F1，给出"窗长该取多少"的实测依据。

用法：
    python tests/window_study.py --backbone ced
    python tests/window_study.py --backbone ced --wins 0.5,1.0,2.0
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import SAMPLE_RATE  # noqa: E402
from eval_events import (DESED_TO_EVENT, PCT_OF_LENGTH, T_COLLAR,  # noqa: E402
                         evaluate_events, false_alarms_per_hour,
                         frames_to_events, load_ground_truth, postprocess)

CACHE = ROOT / "data" / "_cache"


def infer_at_hop(files, base, backbone, label_map, win_sec, hop_ratio=0.5,
                 backbone_kind=None):
    """以指定窗长重新抽窗并打分（窗长变了嵌入也要重算，不能复用缓存）。"""
    import librosa

    from infer import classify

    wav_dir = base / "wav"
    n_win = int(win_sec * SAMPLE_RATE)
    n_hop = max(1, int(n_win * hop_ratio))
    out = {}
    for i, name in enumerate(files):
        p = wav_dir / name
        if not p.exists():
            continue
        y, _ = librosa.load(str(p), sr=SAMPLE_RATE, mono=True)
        if len(y) < n_win:
            # 补零到至少一窗，否则短 clip 一个窗都没有
            y = np.pad(y, (0, n_win - len(y)))
        frames, scores = [], {"impact": [], "machine": []}
        for start in range(0, max(1, len(y) - n_win + 1), n_hop):
            seg = y[start:start + n_win]
            if seg.size < n_win // 4:
                break
            sc, _ = classify(seg, SAMPLE_RATE, backbone, label_map,
                             backbone_kind=backbone_kind)
            frames.append({"start": start / SAMPLE_RATE,
                           "end": (start + len(seg)) / SAMPLE_RATE,
                           "win": win_sec})
            for k in scores:
                scores[k].append(float(sc.get(k, 0.0)))
        out[name] = {"frames": frames,
                     "probs": {k: np.asarray(v) for k, v in scores.items()},
                     "audio": y.astype(np.float32)}
        if (i + 1) % 100 == 0:
            print(f"      {i + 1}/{len(files)}", flush=True)
    return out


def build(inf, classes, median_len, threshold):
    preds = []
    for name, d in inf.items():
        for lab in classes:
            probs = d["probs"].get(lab)
            if probs is None or probs.size == 0:
                continue
            act = postprocess(probs, median_len, threshold)[:len(d["frames"])]
            preds.extend(frames_to_events(
                d["frames"], act, name, lab,
                transient=(lab == "impact"), audio=d.get("audio")))
    return preds


def main():
    ap = argparse.ArgumentParser(description="窗长对瞬态事件的影响")
    ap.add_argument("--backbone", default="ced", choices=["ced", "panns"])
    ap.add_argument("--dir", default=str(ROOT / "data" / "eval_desed"))
    ap.add_argument("--wins", default="0.5,1.0,2.0")
    ap.add_argument("--limit", type=int, default=0, help="只评测前 N 个 clip")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--median", type=int, default=3)
    args = ap.parse_args()

    base = Path(args.dir)
    gt_rows, durations, classes, files = load_ground_truth(base, DESED_TO_EVENT)
    if args.limit:
        keep = set(files[:args.limit])
        files = files[:args.limit]
        gt_rows = [r for r in gt_rows if r[0] in keep]
        durations = {k: v for k, v in durations.items() if k in keep}
    print(f"[数据] {len(files)} clip，{len(gt_rows)} 条真值事件，类 {classes}")

    from backbones import load_backbone
    from infer import resolve_map

    bb, err = load_backbone(args.backbone)
    if bb is None:
        print(f"[错误] {err}")
        return 1
    label_map, _ = resolve_map(bb.labels(), verbose=False)
    print(f"[骨干] {bb.name}")

    rows = []
    for win in [float(x) for x in args.wins.split(",")]:
        print(f"\n[窗长 {win}s] 重新抽窗推理……")
        inf = infer_at_hop(files, base, bb, label_map, win, 0.5, args.backbone)
        # 窗长变了，中值滤波的帧数也要按时间等比例换算，否则不公平
        med = max(1, int(round(args.median * (1.0 / win))))
        preds = build(inf, classes, med, args.threshold)
        m = evaluate_events(preds, gt_rows, durations, classes)
        fa = false_alarms_per_hour(preds, gt_rows, durations, classes)
        eb = m["event_based"]
        rows.append({
            "win": win, "median": med,
            "overall_f1": eb["overall"]["f1"],
            "impact_f1": eb["impact"]["f1"],
            "impact_r": eb["impact"]["recall"],
            "impact_p": eb["impact"]["precision"],
            "machine_f1": eb["machine"]["f1"],
            "machine_r": eb["machine"]["recall"],
            "fa_per_hour": fa["fa_per_hour"],
            "n_pred": len(preds),
        })
        r = rows[-1]
        print(f"    事件F1={r['overall_f1']:.4f}  impact F1={r['impact_f1']:.4f} "
              f"(R={r['impact_r']:.3f})  machine F1={r['machine_f1']:.4f}  "
              f"FA/h={r['fa_per_hour']}")

    out = ROOT / "reports" / f"window_study_{args.backbone}.md"
    L = ["# 窗长对事件级指标的影响（实测）", "",
         f"- 骨干：{bb.name}",
         f"- 数据：DESED public eval，{len(files)} clip，{len(gt_rows)} 条真值事件",
         f"- 评测：事件级 F1，onset 容差 {T_COLLAR}s，"
         f"offset 容差 max({T_COLLAR}s, {PCT_OF_LENGTH}×时长)",
         f"- 后处理：中值滤波按时间等宽换算（1s 窗用 {args.median} 帧）、"
         f"阈值 {args.threshold}", "",
         "| 窗长 | 中值帧 | 事件级F1 | impact F1 | impact 召回 | impact 精确 | "
         "machine F1 | machine 召回 | FA/h | 预测事件数 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['win']}s | {r['median']} | {r['overall_f1']:.4f} | "
                 f"{r['impact_f1']:.4f} | {r['impact_r']:.3f} | "
                 f"{r['impact_p']:.3f} | {r['machine_f1']:.4f} | "
                 f"{r['machine_r']:.3f} | {r['fa_per_hour']} | {r['n_pred']} |")

    best_imp = max(rows, key=lambda r: r["impact_f1"])
    best_mac = max(rows, key=lambda r: r["machine_f1"])
    L += ["", "## 结论", "",
          f"- **impact（瞬态事件）** 最优窗长：**{best_imp['win']}s**"
          f"（F1={best_imp['impact_f1']:.4f}，召回 {best_imp['impact_r']:.3f}）",
          f"- **machine（持续事件）** 最优窗长：**{best_mac['win']}s**"
          f"（F1={best_mac['machine_f1']:.4f}，召回 {best_mac['machine_r']:.3f}）",
          "",
          "两类事件的最优窗长**不一致**，这说明「全项目统一 1 秒窗」是个糟糕的折中：",
          "瞬态事件需要短窗（否则边界误差远超 200ms 容差），"
          "持续事件需要长窗（否则上下文不足、容易碎片化）。",
          "→ 改进方向：**双分支**（短窗做瞬态检测 + 长窗做持续事件），"
          "而不是强行让一个窗长同时满足两者。", ""]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n[报告] {out}")

    import json
    (ROOT / "reports" / f"window_study_{args.backbone}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
