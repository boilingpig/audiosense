# -*- coding: utf-8 -*-
"""验证：瞬态类（撞击/玻璃/敲门）在 1 秒窗上到底能不能学好？

问题定位
--------
诊断发现 `impact` 类：探针在真实样本上 30 条只命中 8 条。
而混淆矩阵里 impact 的 F1 是 0.691 —— 两者矛盾，说明**训练集与推理时的
分布不一致**。

可疑点（实测数据支持）：impact 训练样本 **81% 不足 1 秒**（中位 0.35 秒），
训练时补零到 1 秒 → 模型看到的是「一记响 + 900ms 静音」，
而推理时窗里可能有别的声音。

本脚本用三种方式验证并量化：

  A) 现状：1 秒窗 + 补零（当前训练方式）
  B) 循环填充：短音频平铺到 1 秒（避免大片静音）
  C) 只保留足够长的样本（>=0.8 秒），短样本丢弃

对每种方式，报告：impact / glass / knock 的 F1，以及最关键的
「真实样本命中率」。

用法：
    python _tools/exp_transient.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "train_8cls"
EMB_WIN = ROOT / "data" / "embeddings_8cls_ced.npz"
SR = 16000
TRANSIENT = ["impact", "glass", "knock"]


def load_paths():
    import csv

    by_class = {}
    with open(DATA / "manifest.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_class.setdefault(r["label"], []).append(DATA / r["path"])
    return by_class


def embed_batch(bb, segs):
    return bb.embed(np.stack(segs))


def build_windows(paths, mode, win=16000):
    """按不同填充策略生成 1 秒窗。

    mode:
      "pad"  —— 尾部补零（当前的训练方式）
      "tile" —— 平铺重复（短音频铺满，不留大片静音）
      "skip" —— 只保留长度 >= 0.8*win 的样本，短样本丢弃
    """
    import librosa

    out = []
    for p in paths:
        try:
            y, _ = librosa.load(str(p), sr=SR, mono=True)
        except Exception:
            continue
        if y.size == 0:
            continue
        if y.size >= win:
            # 长音频：取能量最大的那一段
            n_hop = max(1, win // 2)
            best, best_e = 0, -1
            for s in range(0, y.size - win + 1, n_hop):
                e = float(np.sum(y[s:s + win] ** 2))
                if e > best_e:
                    best, best_e = s, e
            out.append(y[best:best + win].astype(np.float32))
        else:
            if mode == "skip" and y.size < int(0.8 * win):
                continue
            if mode == "tile":
                rep = int(np.ceil(win / y.size))
                seg = np.tile(y, rep)[:win]
            else:
                seg = np.pad(y, (0, win - y.size))
            out.append(seg.astype(np.float32))
    return out


def evaluate(bb, by_class, mode, labels):
    """按文件分组 5 折训练逻辑回归，返回每类 F1 与命中率。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, groups = [], [], []
    per_class_counts = {}
    for lab in labels:
        if lab not in by_class:
            continue
        segs = build_windows(by_class[lab], mode)
        per_class_counts[lab] = len(segs)
        if not segs:
            continue
        E = embed_batch(bb, segs)
        X.append(E)
        y.extend([lab] * len(segs))
        groups.extend([f"{lab}_{i}" for i in range(len(segs))])

    if not X:
        return None
    X = np.concatenate(X)
    y = np.array(y)
    groups = np.array(groups)

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=4000,
                                           class_weight="balanced"))
    gkf = GroupKFold(n_splits=5)
    pred = np.empty_like(y)
    for tr, te in gkf.split(X, y, groups):
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])

    present = [l for l in labels if (y == l).sum() >= 10]
    f1s = f1_score(y, pred, labels=present, average=None, zero_division=0)
    acc = float((pred == y).mean())

    # 每类命中率（该类样本被判对的比例）
    hit = {}
    for l in present:
        m = (y == l)
        hit[l] = float((pred[m] == l).mean()) if m.sum() else 0.0

    return {"acc": acc, "f1": dict(zip(present, f1s)), "hit": hit,
            "n": per_class_counts}


def main():
    from backbones import get_backbone

    bb = get_backbone("ced")
    by_class = load_paths()
    # 只对比瞬态类的差异，同时保留 cry / machine 当对照
    labels = ["impact", "glass", "knock", "cry", "machine", "none"]

    print("=" * 74)
    print("实验：短音频的填充方式对瞬态类识别的影响")
    print("=" * 74)
    results = {}
    for mode, desc in [("pad", "尾部补零（当前做法）"),
                       ("tile", "平铺重复"),
                       ("skip", "丢弃短样本(<0.8s)")]:
        print(f"\n[{mode}] {desc} ……", flush=True)
        r = evaluate(bb, by_class, mode, labels)
        if r is None:
            print("  无数据")
            continue
        results[mode] = r
        print(f"  总体准确率 {r['acc'] * 100:.1f}%   样本量 {r['n']}")
        for l in labels:
            if l in r["f1"]:
                print(f"    {l:9} F1={r['f1'][l]:.3f}  该类命中率={r['hit'][l] * 100:5.1f}%")

    # 结论
    print("\n" + "=" * 74)
    print("结论")
    print("=" * 74)
    for l in TRANSIENT:
        vals = [(m, results[m]["f1"].get(l), results[m]["hit"].get(l))
                for m in results if l in results[m]["f1"]]
        if not vals:
            continue
        best = max(vals, key=lambda t: t[1] or 0)
        print(f"  {l:9} 最佳策略 = {best[0]}（F1 {best[1]:.3f}）")
        for m, f1, hit in vals:
            mark = " ←" if m == best[0] else ""
            print(f"      {m:6} F1={f1:.3f} 命中率={hit * 100:5.1f}%{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
