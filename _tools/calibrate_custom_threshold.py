# -*- coding: utf-8 -*-
"""用已有嵌入标定「新类注册」的相似度阈值。

做法：拿 data/embeddings.npz 里的 5 类窗口，
      算每个窗口与"自己类的质心"、与"别类质心"的余弦相似度，
      看两者的分布在哪里能分开 —— 分界点就是默认阈值。

用法： <python> _tools/calibrate_custom_threshold.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
d = np.load(ROOT / "data" / "embeddings.npz", allow_pickle=True)
X, y = d["X"], d["y"]
# L2 归一化
X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

classes = sorted(set(y))
centroids = {}
for c in classes:
    m = X[y == c].mean(axis=0)
    centroids[c] = m / (np.linalg.norm(m) + 1e-9)

print("类别           窗口数   与自类质心相似度(p5/p50/p95)   与别类质心最大相似度(p50/p95)")
for c in classes:
    idx = y == c
    same = X[idx] @ centroids[c]
    others = np.stack([X[idx] @ centroids[o] for o in classes if o != c], axis=1).max(axis=1)
    print(f"{c:<10} {idx.sum():>7}   "
          f"{np.percentile(same, 5):.3f} / {np.percentile(same, 50):.3f} / {np.percentile(same, 95):.3f}      "
          f"{np.percentile(others, 50):.3f} / {np.percentile(others, 95):.3f}")

# 找一个能把"自类"和"别类"分开的阈值
same_all, other_all = [], []
for c in classes:
    idx = y == c
    same_all.append(X[idx] @ centroids[c])
    others = np.stack([X[idx] @ centroids[o] for o in classes if o != c], axis=1).max(axis=1)
    other_all.append(others)
same_all = np.concatenate(same_all)
other_all = np.concatenate(other_all)
print("\n全体：自类相似度 p5/p25/p50 = "
      f"{np.percentile(same_all,5):.3f} / {np.percentile(same_all,25):.3f} / {np.percentile(same_all,50):.3f}")
print("      别类最大相似度 p50/p75/p95 = "
      f"{np.percentile(other_all,50):.3f} / {np.percentile(other_all,75):.3f} / {np.percentile(other_all,95):.3f}")

best_t, best_acc = None, -1
for t in np.arange(0.30, 0.95, 0.01):
    tpr = (same_all >= t).mean()
    fpr = (other_all >= t).mean()
    acc = tpr - fpr
    if acc > best_acc:
        best_acc, best_t = acc, t
print(f"\n建议阈值（自类命中率 - 别类误命中率 最大）：{best_t:.2f}  "
      f"自类命中 {(same_all>=best_t).mean()*100:.1f}%  别类误命中 {(other_all>=best_t).mean()*100:.1f}%")
