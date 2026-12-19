# -*- coding: utf-8 -*-
"""稳健性检查：换分组划分的随机种子，看骨干对比的结论是否稳定。

⚠️ 一个容易踩的坑（值得写进报告）：
    `GroupKFold(n_splits=5)` **没有 shuffle 参数**，划分完全由样本顺序决定，
    「换 seed 结果不变」是假象，不是稳定性证据。
    真正衡量稳定性要用 `GroupShuffleSplit`（按文件分组、可随机）或
    `StratifiedGroupKFold(shuffle=True)`。

本脚本用 GroupShuffleSplit 做 5 次独立的 80/20 分组划分，
报告 mAP 的均值 ± 标准差，以及每次 CED 是否都优于 PANNs。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CACHE = ROOT / "data" / "_emb_cache"
sys.path.insert(0, str(ROOT / "_tools"))
from eval_clip import file_level_features  # noqa: E402


def run_split(F, Y, y_first, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    groups = np.arange(len(Y))
    tr, te = next(gss.split(F, y_first, groups))

    clf = OneVsRestClassifier(
        make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=2000, class_weight="balanced")),
        n_jobs=-1)
    clf.fit(F[tr], Y[tr])
    p = clf.predict_proba(F[te])
    full = np.zeros((len(te), Y.shape[1]))
    for j, c in enumerate(clf.classes_):
        full[:, c] = p[:, j]

    aps = [average_precision_score(Y[te, j], full[:, j])
           for j in range(Y.shape[1]) if Y[te, j].sum() not in (0, len(te))]
    return float(np.mean(aps)) if aps else float("nan")


def prep(bk):
    d = np.load(CACHE / (bk + ".npz"), allow_pickle=True)
    F = file_level_features(d)
    flabels = list(d["file_labels"])
    classes = sorted({c for labs in flabels for c in labs})
    Y = np.zeros((len(flabels), len(classes)), dtype=np.int8)
    for i, labs in enumerate(flabels):
        for c in labs:
            Y[i, classes.index(c)] = 1
    y_first = np.array([classes.index(labs[0]) if labs else 0 for labs in flabels])
    return F, Y, y_first


if __name__ == "__main__":
    data = {bk: prep(bk) for bk in ("panns", "ced")}
    rows = {"panns": [], "ced": []}
    for seed in (1, 2, 3, 4, 5):
        for bk in ("panns", "ced"):
            F, Y, yf = data[bk]
            aps = run_split(F, Y, yf, seed)
            rows[bk].append(aps)
            print(f"seed={seed}  {bk:5}  mAP={aps:.4f}")

    print("\n== 汇总（5 次独立分组划分，80/20）==")
    summary = {}
    for bk, vals in rows.items():
        a = np.array(vals)
        summary[bk] = {"mAP_mean": float(a.mean()),
                       "mAP_std": float(a.std(ddof=1)),
                       "mAP_min": float(a.min()), "mAP_max": float(a.max())}
        print(f"{bk:5}  mAP = {a.mean():.4f} ± {a.std(ddof=1):.4f}  "
              f"[{a.min():.4f}, {a.max():.4f}]")

    wins = sum(1 for p, c in zip(rows["panns"], rows["ced"]) if c > p)
    delta = summary["ced"]["mAP_mean"] - summary["panns"]["mAP_mean"]
    print(f"\nCED 在 {wins}/5 次划分中优于 PANNs；mAP 平均提升 {delta:+.4f}")
    print(f"CED 最差一次 ({summary['ced']['mAP_min']:.4f}) "
          f"仍高于 PANNs 最好一次 ({summary['panns']['mAP_max']:.4f})："
          f"{'是' if summary['ced']['mAP_min'] > summary['panns']['mAP_max'] else '否'}")

    out = ROOT / "reports" / "robustness.json"
    out.write_text(json.dumps({"per_seed": rows, "summary": summary,
                               "ced_wins": wins, "delta_mAP": delta},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] -> {out}")
