# -*- coding: utf-8 -*-
"""识别准确率诊断：找出"哪几类互相混淆"以及"为什么"。

背景（用户的真实反馈）
----------------------
界面上分不清「哭泣 / 争吵 / 撞击」这三类。这不是感觉问题，是可以量化的：
三者在声学上都属于"突然变响的宽带人声类事件"，有真实的物理重叠：

  * 哭泣：谐波丰富的高唤醒人声，基频 300~600Hz
  * 争吵：多人重叠说话 + 喊叫，基频 100~300Hz，响度起伏大
  * 撞击：瞬态冲击，宽带噪声，衰减极快

本脚本做三件事：
  1. 跑混淆矩阵，找出最容易互相误判的类别对
  2. 对每一对"高混淆"的类别，输出它们在 15 个声学特征上的分布差异
  3. 给出可操作的改进建议（改特征 / 改阈值 / 补数据）

用法：
    python _tools/diagnose_confusion.py
    python _tools/diagnose_confusion.py --top 8
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA_DIR = ROOT / "data" / "train_8cls"
EMB = ROOT / "data" / "embeddings_8cls_ced.npz"

CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击/掉落",
      "machine": "机器异响", "glass": "玻璃破碎", "alarm": "警报声",
      "knock": "敲门", "water": "水声/漏水", "none": "无事件"}

FEATURES = ["rms_db", "transient", "peak_db", "crest_p95", "burst_frac",
            "env_cv", "decay", "centroid", "flatness", "zcr",
            "low_ratio", "speech_ratio", "high_ratio", "harmonicity", "flux"]


def load_embeddings():
    if not EMB.exists():
        raise SystemExit(f"[错误] 缺少 {EMB}\n先跑：python _tools/train_8cls.py --extract")
    d = np.load(EMB, allow_pickle=True)
    return d["X"], d["y"], d["files"]


def confusion_report(X, y, files, n_splits=5):
    """按文件分组交叉验证，输出混淆矩阵与最易混淆的类别对。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = [k for k in CN if (y == k).sum() >= 20]
    mask = np.isin(y, labels)
    X, y, files = X[mask], y[mask], files[mask]

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=4000,
                                           class_weight="balanced"))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=2026)

    pred = np.empty_like(y)
    for tr, te in cv.split(X, y, groups=files):
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])

    cm = confusion_matrix(y, pred, labels=labels)
    print("\n" + "=" * 78)
    print("混淆矩阵（行=真实，列=预测；数字是窗口数）")
    print("=" * 78)
    head = "真值\\预测".ljust(11) + "".join(CN[k][:4].rjust(8) for k in labels)
    print(head)
    for i, k in enumerate(labels):
        row = CN[k].ljust(11)
        for j in range(len(labels)):
            v = cm[i, j]
            # 对角加星，非对角且 >10% 的标警告
            if i == j:
                cell = f"{v}★"
            elif v > 0.10 * cm[i].sum():
                cell = f"{v}!"
            else:
                cell = str(v)
            row += cell.rjust(8)
        print(row)

    print("\n" + "=" * 78)
    print("逐类指标")
    print("=" * 78)
    print(classification_report(y, pred, labels=labels,
                                target_names=[CN[k] for k in labels],
                                digits=3, zero_division=0))

    # 找出最容易混淆的类别对
    print("=" * 78)
    print("最易混淆的类别对（真实 A 被判成 B 的比例）")
    print("=" * 78)
    pairs = []
    for i, a in enumerate(labels):
        total = cm[i].sum()
        if total == 0:
            continue
        for j, b in enumerate(labels):
            if i == j or cm[i, j] == 0:
                continue
            rate = cm[i, j] / total
            if rate >= 0.05:
                pairs.append((rate, a, b, int(cm[i, j]), int(total)))
    pairs.sort(reverse=True)
    if not pairs:
        print("  没有超过 5% 的混淆对")
    for rate, a, b, n, total in pairs[:12]:
        print(f"  {CN[a]} → {CN[b]:8}  {rate*100:5.1f}%  "
              f"（{n}/{total} 窗）")
    return labels, cm, pairs


def feature_contrast(labels, top_pairs):
    """对混淆严重的类别对，比较它们的声学特征分布。

    目的：判断是"模型区分不了"还是"这两类在这批数据上本来就该不同"。
    如果特征分布本身高度重叠 → 需要更长时间上下文或更细的特征；
    如果特征分布明显可分但模型判错 → 是分类器/数据量问题。
    """
    import csv
    import librosa

    from infer import extract_features

    # 每类取 30 条算特征
    by_class = {}
    with open(DATA_DIR / "manifest.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_class.setdefault(r["label"], []).append(DATA_DIR / r["path"])

    rng = np.random.RandomState(0)
    feats = {}
    for lab in labels:
        paths = by_class.get(lab, [])
        if not paths:
            continue
        pick = rng.choice(len(paths), size=min(30, len(paths)), replace=False)
        rows = []
        for i in pick:
            try:
                y, _ = librosa.load(str(paths[i]), sr=16000, mono=True)
                seg = y[:16000] if len(y) >= 16000 else np.pad(
                    y, (0, 16000 - len(y)))
                rows.append(extract_features(seg))
            except Exception:
                continue
        if rows:
            feats[lab] = {f: np.array([r[f] for r in rows]) for f in FEATURES}

    # 只看真正高混淆的对
    seen = set()
    targets = []
    for rate, a, b, _, _ in top_pairs:
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        targets.append((a, b))
        if len(targets) >= 3:
            break

    for a, b in targets:
        if a not in feats or b not in feats:
            continue
        print("\n" + "=" * 78)
        print(f"特征对比：{CN[a]} vs {CN[b]}")
        print("=" * 78)
        print(f"{'特征':16}" + f"{CN[a]+'均值':>14}{CN[b]+'均值':>14}"
              f"{'重叠度':>10}")
        for f in FEATURES:
            va, vb = feats[a][f], feats[b][f]
            ma, mb = float(np.mean(va)), float(np.mean(vb))
            # 用标准化均值差衡量可分性（0=完全重叠，>1=明显分开）
            pooled = np.sqrt((np.std(va) ** 2 + np.std(vb) ** 2) / 2) + 1e-9
            sep = abs(ma - mb) / pooled
            flag = "  ← 可区分" if sep > 0.8 else ("  ← 重叠大" if sep < 0.35 else "")
            print(f"{f:16}{ma:14.3f}{mb:14.3f}{sep:10.2f}{flag}")

        # 总结
        seps = []
        for f in FEATURES:
            va, vb = feats[a][f], feats[b][f]
            pooled = np.sqrt((np.std(va) ** 2 + np.std(vb) ** 2) / 2) + 1e-9
            seps.append(abs(float(np.mean(va)) - float(np.mean(vb))) / pooled)
        good = sum(1 for s in seps if s > 0.8)
        print(f"\n  → {len(FEATURES)} 个特征中，{good} 个能明显区分这两类")


def main():
    ap = argparse.ArgumentParser(description="识别准确率诊断")
    ap.add_argument("--top", type=int, default=6, help="展示多少对混淆")
    args = ap.parse_args()

    X, y, files = load_embeddings()
    print(f"[数据] {X.shape[0]} 窗 × {X.shape[1]} 维，"
          f"{len(set(files))} 文件，{len(set(y))} 类")

    labels, cm, pairs = confusion_report(X, y, files)
    if pairs:
        feature_contrast(labels, pairs[:args.top])

    print("\n" + "=" * 78)
    print("改进建议")
    print("=" * 78)
    print("""
  如果混淆对的特征重叠度很低（特征可分但模型判错）：
      → 是分类器/数据量问题。补该类样本，或换更强的分类头。

  如果特征本身高度重叠：
      → 1 秒窗对这三类信息不足。需要：
         a) 更长的上下文（3~5 秒窗，或对相邻窗做时序建模）
         b) 人工设计区分特征（哭=高基频+强谐波；吵=低基频+高响度起伏；
            撞击=极短衰减+低谐波）
         c) 明确告知用户这三类的固有混淆，并给出"最可能"而非"确定"的判断
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
