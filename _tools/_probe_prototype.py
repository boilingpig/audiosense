# -*- coding: utf-8 -*-
"""验证「少样本新类注册」（方案A：嵌入原型法）到底行不行。

做法：用 data/embeddings.npz 已有嵌入，按文件分层划分：
      每类注册 k 个文件 → 用它们的窗口嵌入做原型
      在剩余文件（从未参与注册）上测试：
        预测规则一：最近质心（余弦）
        预测规则二：最近单个窗口（KNN）
      对比：现有逻辑回归分类器（同样数据划分）的准确率

用法： <python> _tools/_probe_prototype.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
d = np.load(ROOT / "data" / "embeddings.npz", allow_pickle=True)
X, y, files = d["X"], d["y"], d["files"]
X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
classes = sorted(set(y))

rng = np.random.default_rng(2026)


def split(k_per_class):
    """每类抽 k 个文件注册，其余做测试。"""
    reg, test = [], []
    for c in classes:
        fs = sorted(set(files[y == c]))
        rng.shuffle(fs)
        reg_files = set(fs[:k_per_class])
        m_reg = np.array([f in reg_files for f in files])
        m_test = (y == c) & ~m_reg
        reg.append((c, X[m_reg]))
        test.append((c, X[m_test]))
    return reg, test


def eval_proto(reg, test):
    """最近质心 + 最近邻 两种预测。"""
    cents = {c: (Z.mean(axis=0) / (np.linalg.norm(Z.mean(axis=0)) + 1e-9))
             for c, Z in reg if len(Z)}
    all_proto = np.concatenate([Z for _, Z in reg if len(Z)])
    all_lab = np.concatenate([[c] * len(Z) for c, Z in reg if len(Z)])
    cent_names = list(cents.keys())
    cent_mat = np.stack([cents[c] for c in cent_names]).T      # (2048, n_class)
    hit_c, hit_nn, total = 0, 0, 0
    for c, Z in test:
        if not len(Z):
            continue
        total += len(Z)
        hit_c += (np.argmax(Z @ cent_mat, axis=1) == cent_names.index(c)).sum()
        hit_nn += (all_lab[np.argmax(Z @ all_proto.T, axis=1)] == c).sum()
    return hit_c / total, hit_nn / total


for k in (1, 3, 5):
    reg, test = split(k)
    acc_c, acc_nn = eval_proto(reg, test)
    print(f"注册 {k} 段/类 → 最近质心 {acc_c*100:.1f}%  最近邻 {acc_nn*100:.1f}%")

# 对照：逻辑回归（同样的按文件划分，k=5 的划分）
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

reg, test = split(5)
reg_files_masks = []
reg_X, reg_y, test_X, test_y = [], [], [], []
for c, Z in reg:
    reg_X.append(Z); reg_y += [c] * len(Z)
for c, Z in test:
    test_X.append(Z); test_y += [c] * len(Z)
reg_X = np.concatenate(reg_X); reg_y = np.array(reg_y)
test_X = np.concatenate(test_X); test_y = np.array(test_y)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
clf.fit(reg_X, reg_y)
print(f"对照：逻辑回归（注册部分训练）准确率 {clf.score(test_X, test_y)*100:.1f}%")
