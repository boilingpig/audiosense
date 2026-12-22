# -*- coding: utf-8 -*-
"""阶段 5：评测脚本 —— 文件级召回率 + 误报统计 + 窗口级混淆矩阵

用法：
    python tests/evaluate.py                      # 评测 data/raw 下全部素材
    python tests/evaluate.py --dir data/raw --sensitivity 1.3
    python tests/evaluate.py --fallback-only      # 只评测信号处理降级路径

输出：
    终端打印评测表
    reports/evaluation.md    ← 报告/PPT 直接引用
    reports/evaluation.json  ← 详细数据（每文件的窗口得分）

指标口径（报告里要写清楚）：
  * 真值：文件名前缀即类别（ESC-50 素材见 data/raw/SOURCES.csv）。
  * 文件级召回率：该类文件中"检出对应事件"的比例。
  * 文件级误报：检出的事件里，类型与真值不符的条数。
  * 窗口级混淆矩阵：每个 1 秒窗口取融合得分最高的一类作为预测；
    响度低于 -55dBFS 的窗口视为静音，不参与统计（避免用静音刷准确率）。
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]      # = audio-sense/
sys.path.insert(0, str(ROOT / "src"))

from backbones import load_backbone  # noqa: E402
from config import CLASSES, HOP_SEC, RAW_DIR, REPORTS_DIR, SAMPLE_RATE, WIN_SEC  # noqa: E402
from infer import EVENT_KEYS, classify, resolve_map  # noqa: E402
from pipeline import RULES, decide, sliding_inference  # noqa: E402

SILENT_DBFS = -55.0


def true_label(path):
    key = path.stem.split("_")[0]
    return key if key in CLASSES else "unknown"


def evaluate(files, backbone, label_map, sensitivity=1.0, force_fallback=False,
             backbone_kind=None):
    per_file, window_rows = [], []
    for path in files:
        import librosa
        y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        frames = sliding_inference(y, sr, backbone, label_map,
                                   force_fallback=force_fallback,
                                   backbone_kind=backbone_kind)
        events = decide(frames, sensitivity=sensitivity, y=y, sr=sr)
        true = true_label(path)
        detected = [e["type"] for e in events]
        mean_scores = {k: float(np.mean([f["scores"][k] for f in frames])) if frames else 0.0
                       for k in EVENT_KEYS}
        pred = max(mean_scores, key=mean_scores.get) if frames else "none"
        per_file.append({
            "file": path.name, "true": true, "detected": detected,
            "hit": true in detected, "false_positives": [t for t in detected if t != true],
            "mean_scores": {k: round(v, 3) for k, v in mean_scores.items()},
            "file_level_pred": pred,
        })
        for f in frames:
            if f["features"]["rms_db"] < SILENT_DBFS:
                continue
            window_rows.append({
                "true": true,
                "pred": max(f["scores"], key=f["scores"].get),
                "scores": f["scores"], "rms_db": f["features"]["rms_db"],
            })
    return per_file, window_rows


def confusion(window_rows, keys):
    mat = {t: Counter() for t in keys}
    for row in window_rows:
        if row["true"] in mat:
            mat[row["true"]][row["pred"]] += 1
    return mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(RAW_DIR))
    ap.add_argument("--sensitivity", type=float, default=1.0)
    ap.add_argument("--fallback-only", action="store_true")
    ap.add_argument("--per-class", type=int, default=0,
                    help="每类最多评测多少个文件（分层抽样，0=全部）。大评测集建议 50")
    ap.add_argument("--out", default="",
                    help="输出文件名后缀：reports/evaluation_<后缀>.md（避免覆盖）")
    ap.add_argument("--no-clf", action="store_true",
                    help="禁用训练好的分类器，走规则版（用于对照实验）")
    ap.add_argument("--backbone", default="ced", choices=["ced", "panns"],
                    help="骨干网络（默认 ced）")
    args = ap.parse_args()

    # 评测只针对内置四类，关闭「少样本自定义类别」旁路，避免污染混淆矩阵
    import infer as _infer
    _infer.USE_CUSTOM = False

    if args.no_clf:
        _infer.USE_CLASSIFIER = False
        print("[对照] 已禁用嵌入分类器，使用规则版")

    all_files = sorted(Path(args.dir).rglob("*.wav"))
    if not all_files:
        print(f"[错误] {args.dir} 里没有 wav")
        return 1

    files = all_files
    if args.per_class > 0:
        import random
        rng = random.Random(20260101)      # 固定种子，保证可复现
        buckets = defaultdict(list)
        for f in all_files:
            buckets[true_label(f)].append(f)
        files = []
        for key in sorted(buckets):
            pool = buckets[key]
            rng.shuffle(pool)
            files.extend(sorted(pool[:args.per_class]))
        print(f"[抽样] 分层抽样：每类最多 {args.per_class} 个，"
              f"共 {len(files)}/{len(all_files)} 个文件")

    backbone = label_map = None
    mode = "信号处理降级"
    if not args.fallback_only:
        loaded, err = load_backbone(args.backbone)
        if loaded is None:
            print(f"[警告] 模型不可用（{err}），改用降级路径")
        else:
            backbone = loaded
            label_map, _ = resolve_map(backbone.labels(), verbose=False)
            mode = f"{backbone.name} 骨干 + 信号处理融合"
    print(f"[评测] {len(files)} 个文件 | 灵敏度 {args.sensitivity} | 识别模式：{mode}\n")

    per_file, window_rows = evaluate(files, backbone, label_map,
                                     args.sensitivity, args.fallback_only,
                                     args.backbone)

    # ---- 文件级结果 ----
    by_true = defaultdict(list)
    for r in per_file:
        by_true[r["true"]].append(r)
    print(f"{'类别':<9} {'文件数':>5} {'检出':>5} {'召回率':>7} {'误报条数':>8}  命中示例")
    print("-" * 92)
    for key in CLASSES:
        rows = by_true.get(key, [])
        if not rows:
            continue
        hits = sum(1 for r in rows if r["hit"])
        fps = sum(len(r["false_positives"]) for r in rows)
        # 只展示前 5 个命中、前 3 个漏检，避免大评测集刷屏
        hit_rows = [r for r in rows if r["hit"]][:5]
        miss_rows = [r for r in rows if not r["hit"]][:3]
        detail = "命中 " + ("、".join(r["file"] for r in hit_rows) if hit_rows else "无")
        if miss_rows:
            detail += "；漏检 " + "、".join(r["file"] for r in miss_rows) + (
                f" 等 {len(rows) - hits} 个" if len(rows) - hits > len(miss_rows) else "")
        print(f"{CLASSES[key]:<9} {len(rows):>5} {hits:>5} "
              f"{hits / len(rows) * 100:>6.0f}% {fps:>8}  {detail}")

    # ---- 误报来源分布（谁被误判成了谁）----
    fp_counter = Counter()
    for r in per_file:
        for t in r["false_positives"]:
            fp_counter[(r["true"], t)] += 1
    if fp_counter:
        print("\n误报来源（真值 -> 误报成）:")
        for (true_k, wrong_k), n in fp_counter.most_common(8):
            print(f"  {CLASSES.get(true_k, true_k):<9} -> {CLASSES.get(wrong_k, wrong_k):<9} {n:>4} 条")

    # ---- 窗口级混淆矩阵 ----
    mat = confusion(window_rows, EVENT_KEYS)
    print(f"\n窗口级混淆矩阵（行=真值，列=预测，静音窗已排除，共 {len(window_rows)} 窗）")
    header = "真值\\预测".ljust(10) + "".join(f"{CLASSES[k]:>10}" for k in EVENT_KEYS) + f"{'合计':>8}"
    print(header)
    print("-" * len(header))
    for t in EVENT_KEYS:
        row = mat[t]
        cells = "".join(f"{row.get(k, 0):>10}" for k in EVENT_KEYS)
        print(f"{CLASSES[t]:<10}{cells}{sum(row.values()):>8}")
    # 窗口级召回率
    print("\n窗口级召回率（真值窗口中被正确预测的比例）：")
    recalls = {}
    for t in EVENT_KEYS:
        total = sum(mat[t].values())
        if total:
            recalls[t] = mat[t].get(t, 0) / total
            print(f"  {CLASSES[t]:<9} {mat[t].get(t, 0)}/{total} = {recalls[t] * 100:.0f}%")

    # ---- 落盘 ----
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.out}" if args.out else ""
    (REPORTS_DIR / f"evaluation{suffix}.json").write_text(
        json.dumps({"mode": mode, "sensitivity": args.sensitivity,
                    "dataset": str(Path(args.dir).resolve()),
                    "per_class_limit": args.per_class,
                    "per_file": per_file,
                    "window_confusion": {t: dict(mat[t]) for t in EVENT_KEYS},
                    "window_recall": recalls}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    lines = ["# 系统评测结果（自动生成，请勿手改）", "",
             f"- 识别模式：{mode}",
             f"- 数据集：`{Path(args.dir).resolve()}`",
             f"- 灵敏度：{args.sensitivity}",
             f"- 样本：{len(files)} 个文件"
             + (f"（分层抽样，每类 ≤{args.per_class}）" if args.per_class else "")
             + f"；参与统计的窗口 {len(window_rows)} 个"
             f"（低于 {SILENT_DBFS}dBFS 的静音窗已排除）", "",
             "## 文件级结果", "",
             "| 类别 | 文件数 | 检出 | 召回率 | 误报条数 |", "|---|---|---|---|---|"]
    for key in CLASSES:
        rows = by_true.get(key, [])
        if not rows:
            continue
        hits = sum(1 for r in rows if r["hit"])
        fps = sum(len(r["false_positives"]) for r in rows)
        lines.append(f"| {CLASSES[key]} | {len(rows)} | {hits} | "
                     f"{hits / len(rows) * 100:.0f}% | {fps} |")
    lines += ["", "## 窗口级混淆矩阵（行=真值，列=预测）", "",
              "| 真值\\预测 | " + " | ".join(CLASSES[k] for k in EVENT_KEYS) + " | 合计 |",
              "|---|" + "---|" * (len(EVENT_KEYS) + 1)]
    for t in EVENT_KEYS:
        row = mat[t]
        lines.append(f"| {CLASSES[t]} | " +
                     " | ".join(str(row.get(k, 0)) for k in EVENT_KEYS) +
                     f" | {sum(row.values())} |")
    lines += ["", "## 窗口级召回率", ""]
    for t, v in recalls.items():
        lines.append(f"- {CLASSES[t]}：{v * 100:.0f}%")
    (REPORTS_DIR / f"evaluation{suffix}.md").write_text("\n".join(lines) + "\n",
                                                       encoding="utf-8")
    print(f"\n[完成] 报告写入 {REPORTS_DIR / ('evaluation' + suffix + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
