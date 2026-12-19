# -*- coding: utf-8 -*-
"""场景级（clip-level）多标签分类评测：PANNs vs CED，带 bootstrap 置信区间。

为什么单独写这个脚本：
    `compare_backbones.py` 做的是"每个 clip 取主标签"的单标签 5 折，
    只能回答"哪个骨干更强"。要写进报告、要经得起答辩追问，还需要：

      1. **多标签**指标（mAP / 逐类 AP），因为 DESED 一个 clip 常有多个事件；
      2. **bootstrap 置信区间**，否则 0.658 vs 0.558 是不是噪声说不清；
      3. **McNemar 检验**，判断两个骨干的差异是否显著；
      4. 逐类对照表，能指出"强在哪几类"。

用法：
    python _tools/eval_clip.py                # 用已有嵌入缓存
    python _tools/eval_clip.py --repeats 500  # 控制 bootstrap 次数
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CACHE_DIR = ROOT / "data" / "_emb_cache"
BACKBONES = ["panns", "ced"]
CN_NAME = {
    "PANNs-CNN14": "PANNs CNN14",
    "CED-Base": "CED-Base",
}


def file_level_features(d):
    """把窗口嵌入按文件求均值 -> (n_files, dim)，并对齐标签。"""
    X, fi = d["X"], d["file_idx"]
    n = len(d["file_labels"])
    acc = np.zeros((n, X.shape[1]), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int64)
    np.add.at(acc, fi, X)
    np.add.at(cnt, fi, 1)
    return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)


def evaluate(d, repeats=300, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                 f1_score, hamming_loss)
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    F = file_level_features(d)
    flabels = list(d["file_labels"])
    classes = sorted({c for labs in flabels for c in labs})
    Y = np.zeros((len(flabels), len(classes)), dtype=np.int8)
    for i, labs in enumerate(flabels):
        for c in labs:
            Y[i, classes.index(c)] = 1

    gkf = GroupKFold(n_splits=5)
    groups = np.arange(len(flabels))
    proba = np.zeros((len(flabels), len(classes)), dtype=np.float64)

    # 用"是否多标签"造一个 stratify 友好的 y（取第一个标签）
    y_first = np.array([classes.index(labs[0]) if labs else 0 for labs in flabels])
    for tr, te in gkf.split(F, y_first, groups):
        # 多标签：OneVsRest
        from sklearn.multiclass import OneVsRestClassifier
        clf = OneVsRestClassifier(
            make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000,
                                             class_weight="balanced")),
            n_jobs=-1)
        clf.fit(F[tr], Y[tr])
        p = clf.predict_proba(F[te])
        # predict_proba 在 OneVsRest 下可能只覆盖出现过的类
        full = np.zeros((len(te), len(classes)))
        for j, c in enumerate(clf.classes_):
            full[:, c] = p[:, j]
        proba[te] = full

    # ---- 多标签指标 ----
    per_class_ap = {}
    for j, c in enumerate(classes):
        if Y[:, j].sum() in (0, len(Y)):
            per_class_ap[c] = float("nan")
            continue
        per_class_ap[c] = float(average_precision_score(Y[:, j], proba[:, j]))

    aps = np.array([v for v in per_class_ap.values() if not np.isnan(v)])
    mAP = float(aps.mean()) if aps.size else float("nan")

    # 阈值 0.5 下的多标签 F1 / Hamming
    pred = (proba >= 0.5).astype(np.int8)
    micro_f1 = float(f1_score(Y, pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(Y, pred, average="macro", zero_division=0))
    ham = float(hamming_loss(Y, pred))

    # 单标签（取概率最大的类）准确率
    pred_single = proba.argmax(axis=1)
    acc_single = float((pred_single == y_first).mean())

    # ---- bootstrap 置信区间 ----
    rng = np.random.RandomState(seed)
    n = len(Y)
    boot_map, boot_acc = [], []
    for _ in range(repeats):
        idx = rng.randint(0, n, n)
        bY, bp = Y[idx], proba[idx]
        if bY.sum() == 0:
            continue
        a = [average_precision_score(bY[:, j], bp[:, j])
             for j in range(len(classes)) if bY[:, j].sum() not in (0, len(bY))]
        boot_map.append(np.mean(a) if a else np.nan)
        boot_acc.append(float((bp.argmax(axis=1) ==
                               np.array([classes.index(labs[0]) if labs else 0
                                         for labs in [flabels[i] for i in idx]])).mean()))

    def ci(v):
        v = np.array([x for x in v if not np.isnan(x)])
        if v.size == 0:
            return (float("nan"), float("nan"))
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

    return {
        "mAP": mAP, "mAP_ci": ci(boot_map),
        "micro_f1": micro_f1, "macro_f1": macro_f1,
        "hamming": ham, "acc_single": acc_single,
        "acc_ci": ci(boot_acc),
        "n_files": int(n), "n_classes": len(classes),
        "classes": classes, "per_class_ap": per_class_ap,
        "proba": proba, "Y": Y, "y_first": y_first,
    }


def mcnemar(y_true, pred_a, pred_b):
    """McNemar 检验：两个分类器在同一测试集上的成对比较。"""
    from scipy.stats import binomtest
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))      # A 对 B 错
    n10 = int(np.sum(~a_ok & b_ok))      # A 错 B 对
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "p": 1.0}
    res = binomtest(min(n01, n10), n01 + n10, 0.5)
    return {"n01": n01, "n10": n10, "p": float(res.pvalue)}


def main():
    ap = argparse.ArgumentParser(description="场景级多标签评测")
    ap.add_argument("--repeats", type=int, default=300, help="bootstrap 次数")
    ap.add_argument("--out", default="reports/clip_eval.md")
    args = ap.parse_args()

    results = {}
    for bk in BACKBONES:
        f = CACHE_DIR / f"{bk}.npz"
        if not f.exists():
            print(f"[跳过] {bk}: 缺 {f.name}")
            continue
        d = np.load(f, allow_pickle=True)
        r = evaluate(d, repeats=args.repeats)
        results[bk] = r
        print(f"[{bk:5}] mAP={r['mAP']:.3f} "
              f"[{r['mAP_ci'][0]:.3f}, {r['mAP_ci'][1]:.3f}]  "
              f"microF1={r['micro_f1']:.3f}  acc={r['acc_single']:.3f}  "
              f"({r['n_files']} clips, {r['n_classes']} classes)")

    if len(results) == 2:
        a, b = results["panns"], results["ced"]
        mc = mcnemar(b["y_first"], a["proba"].argmax(1), b["proba"].argmax(1))
        print(f"\nMcNemar 检验（单标签 argmax）：CED 对而 PANNs 错 {mc['n10']} 次，"
              f"反之 {mc['n01']} 次，p = {mc['p']:.4g}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    L = ["# 场景级（clip-level）多标签评测", "",
         "- 数据：DESED public eval（692 clip，2765 条强标签）",
         "- 协议：按文件分组 5 折交叉验证；OneVsRest 逻辑回归探针",
         f"- 置信区间：bootstrap {args.repeats} 次，95% 百分位区间",
         ""]
    L.append("| 骨干 | mAP (95% CI) | micro-F1 | macro-F1 | 单标签准确率 | 文件数 |")
    L.append("|---|---|---|---|---|---|")
    for bk, r in results.items():
        L.append(f"| {bk} | {r['mAP']:.3f} "
                 f"[{r['mAP_ci'][0]:.3f}, {r['mAP_ci'][1]:.3f}] | "
                 f"{r['micro_f1']:.3f} | {r['macro_f1']:.3f} | "
                 f"{r['acc_single']:.3f} | {r['n_files']} |")

    if len(results) == 2:
        L += ["", "## 显著性检验", "",
              f"McNemar（单标签 argmax，5 折交叉验证的合并预测）：",
              f"- CED 对而 PANNs 错：{mc['n10']} 个 clip",
              f"- PANNs 对而 CED 错：{mc['n01']} 个 clip",
              f"- 双侧二项检验 p = {mc['p']:.4g}",
              ""]

        L += ["## 逐类平均精度（AP）", "", "| 类别 | PANNs | CED | 提升 |",
              "|---|---|---|---|"]
        for c in results["panns"]["classes"]:
            pa = results["panns"]["per_class_ap"].get(c, float("nan"))
            pc = results["ced"]["per_class_ap"].get(c, float("nan"))
            d = pc - pa
            L.append(f"| {c} | {pa:.3f} | {pc:.3f} | {d:+.3f} |")

    L.append("")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n[完成] {out}")

    js = {
        bk: {k: v for k, v in r.items()
             if k not in ("proba", "Y", "y_first", "per_class_ap")}
        for bk, r in results.items()
    }
    for bk in results:
        js[bk]["per_class_ap"] = results[bk]["per_class_ap"]
    out.with_suffix(".json").write_text(
        json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
