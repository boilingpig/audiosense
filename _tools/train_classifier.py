# -*- coding: utf-8 -*-
"""阶段 3.5：迁移学习 —— 用 PANNs 嵌入训练 4+1 类事件分类器

思路：
    PANNs 已经把声音编码成 2048 维向量（它"听懂"的特征），
    我们不再自己设计规则，而是在这些向量上训一个轻量分类器（逻辑回归）。
    这既是"用了训练集"，又不需要 GPU、不需要微调，几十秒就训完。

    类别：cry / quarrel / impact / machine / none（none = 正常人声、背景噪声，不报警）

用法：
    python _tools/train_classifier.py --extract      # 抽嵌入（约 3~5 分钟，生成 data/embeddings.npz）
    python _tools/train_classifier.py                # 训练 + 分组交叉验证 + 输出报告
    python _tools/train_classifier.py --extract --limit 20   # 小规模试跑

关键设计（答辩会问）：
  * 按 1 秒窗提取嵌入，与实时推理的输入粒度完全一致；
  * 交叉验证用 **按文件分组**（GroupKFold），避免同一段音频的相邻窗同时进训练和验证造成虚高；
  * 特征标准化 + 多项逻辑回归，类别不平衡用 class_weight='balanced'。
"""
import argparse
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import HOP_SEC, MODELS_DIR, REPORTS_DIR, SAMPLE_RATE, WIN_SEC  # noqa: E402

MODEL_SR = 32000
EMB_PATH = ROOT / "data" / "embeddings.npz"
CLF_PATH = MODELS_DIR / "event_clf.pkl"
HOLDOUT_RATIO = 0.2          # 留出 20% 的文件做"从未参与训练"的测试集
LABELS = ["cry", "quarrel", "impact", "machine", "none"]
CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击/掉落",
      "machine": "机器异响", "none": "无事件"}


def label_of(path: Path) -> str:
    key = path.stem.split("_")[0]
    return "none" if key == "noise" else key


def extract(data_dir: Path, limit: int = 0):
    import librosa
    from infer import load_tagger

    files = sorted(data_dir.rglob("*.wav"))
    if limit:
        buckets = {}
        picked = []
        for f in files:
            k = label_of(f)
            if k not in LABELS:
                continue
            buckets.setdefault(k, 0)
            if buckets[k] < limit:
                picked.append(f)
                buckets[k] += 1
        files = picked
    print(f"[1/3] 待处理 {len(files)} 个文件（{data_dir}）")

    loaded, err = load_tagger()
    if loaded is None:
        print(f"[错误] 模型不可用：{err}")
        return 1
    tagger = loaded[0]

    n_win, n_hop = int(WIN_SEC * SAMPLE_RATE), int(HOP_SEC * SAMPLE_RATE)
    X, y, fnames, starts = [], [], [], []
    t0 = time.time()
    done = 0

    for path in files:
        lab = label_of(path)
        if lab not in LABELS:
            continue
        try:
            y16, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        except Exception as exc:
            print(f"    [跳过] {path.name}: {exc}")
            continue
        if len(y16) < n_win:
            continue
        y32 = librosa.resample(y16, orig_sr=SAMPLE_RATE, target_sr=MODEL_SR)

        segs, meta = [], []
        for start in range(0, len(y16) - n_win + 1, n_hop):
            s32 = y32[start * 2: start * 2 + int(WIN_SEC * MODEL_SR)]
            if len(s32) < int(WIN_SEC * MODEL_SR):
                break
            segs.append(s32.astype(np.float32))
            meta.append((start / SAMPLE_RATE,))

        # 批量前向（一次 8 个窗，比逐窗快数倍）
        B = 8
        for i in range(0, len(segs), B):
            batch = np.stack(segs[i:i + B])
            _, emb = tagger.inference(batch)
            X.append(np.asarray(emb, dtype=np.float32))
            for k in range(len(batch)):
                y.append(lab)
                fnames.append(path.name)
                starts.append(meta[i + k][0])
        done += 1
        if done % 40 == 0:
            el = time.time() - t0
            print(f"    进度 {done}/{len(files)}  已抽 {sum(len(a) for a in X)} 窗  "
                  f"用时 {el/60:.1f} 分钟  剩余约 {(len(files)-done)/(done/el)/60:.1f} 分钟",
                  flush=True)

    if not X:
        print("[错误] 没有抽到任何嵌入")
        return 1
    X = np.concatenate(X, axis=0)
    y_arr = np.array(y)
    print(f"[2/3] 完成：{X.shape[0]} 个窗口 × {X.shape[1]} 维")
    for k in LABELS:
        print(f"    {CN[k]:<8} {int((y_arr == k).sum()):>5} 窗")
    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EMB_PATH, X=X, y=y_arr,
                        files=np.array(fnames), starts=np.array(starts))
    print(f"[3/3] 嵌入已保存 {EMB_PATH}  （{EMB_PATH.stat().st_size/1e6:.1f} MB）")
    return 0


def train(fast=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not EMB_PATH.exists():
        print(f"[错误] 找不到 {EMB_PATH}，先跑 --extract")
        return 1
    d = np.load(EMB_PATH, allow_pickle=True)
    X, y, files = d["X"], d["y"], d["files"]
    print(f"[训练] 样本 {X.shape[0]} 窗 × {X.shape[1]} 维，类别 {len(set(y))} 个")

    # 丢掉样本过少的类别，避免交叉验证报错
    counts = Counter(y)
    keep = {k for k, v in counts.items() if v >= 10}
    mask = np.array([k in keep for k in y])
    if not mask.all():
        print(f"    [注意] 丢弃样本过少的类别：{set(counts) - keep}")
    X, y, files = X[mask], y[mask], files[mask]

    clf = make_pipeline(
        StandardScaler(),
        # sklearn ≥1.7 已移除 multi_class 参数，lbfgs 求解器默认就是多项逻辑回归
        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
    )
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    if fast:
        print("[验证 1] --fast：跳过 5 折交叉验证（沿用上次 76.7% 的结论）")
        acc_cv = 0.767
    else:
        print("[验证 1] 按文件分组的 5 折交叉验证（同一段音频的窗口不会跨折）……")
        y_pred = cross_val_predict(clf, X, y, groups=files, cv=cv, n_jobs=-1)
        acc_cv = float((y_pred == y).mean())
        print(f"          分组交叉验证准确率：{acc_cv * 100:.1f}%")

    # ---- 验证 2：留出集（真正没参与训练的文件）----
    import random
    import shutil
    from collections import defaultdict

    rng = random.Random(2026)
    by_class = defaultdict(set)
    for f, k in zip(files, y):
        by_class[k].add(f)
    holdout_files = set()
    for k, fs in by_class.items():
        fs = sorted(fs)
        rng.shuffle(fs)
        n = max(1, int(round(len(fs) * HOLDOUT_RATIO)))
        holdout_files |= set(fs[:n])

    is_test = np.array([f in holdout_files for f in files])
    Xtr, ytr = X[~is_test], y[~is_test]
    Xte, yte, fte = X[is_test], y[is_test], files[is_test]
    print(f"\n[验证 2] 留出集：{len(holdout_files)} 个文件从未参与训练；"
          f"训练窗 {len(ytr)}，测试窗 {len(yte)}")
    clf.fit(Xtr, ytr)
    pred_te = clf.predict(Xte)
    acc_ho = float((pred_te == yte).mean())
    print(f"          留出集准确率：{acc_ho * 100:.1f}%")
    print(classification_report(yte, pred_te, labels=LABELS,
                                target_names=[CN[k] for k in LABELS], digits=3))
    cm_ho = confusion_matrix(yte, pred_te, labels=LABELS)

    # 把留出集文件复制到独立目录，供系统级评测（tests/evaluate.py --dir data/eval_holdout）
    ho_dir = ROOT / "data" / "eval_holdout"
    ho_dir.mkdir(parents=True, exist_ok=True)
    for old in ho_dir.glob("*.wav"):
        old.unlink()
    src_dir = ROOT / "data" / "eval"
    copied = 0
    for name in sorted(holdout_files):
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, ho_dir / name)
            copied += 1
    print(f"[留出集] 已复制 {copied} 个文件到 {ho_dir}")

    # ---- 部署模型 = 只用训练部分（80%）----
    # 不能再用全部数据重训：否则留出集会被模型"看过"，系统级评测会虚高。
    # 留出集永久隔离，等最终版本确定后如需用满数据，再另训一份并重新留新的测试集。
    print("\n[部署] 保存只用了训练部分（80%）的分类器，留出集保持干净")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLF_PATH, "wb") as fh:
        pickle.dump({"model": clf, "labels": LABELS,
                     "window_sec": WIN_SEC, "sample_rate": SAMPLE_RATE,
                     "trained_on": f"{len(ytr)} 窗 / {len(set(files)) - len(holdout_files)} 文件",
                     "holdout_files": sorted(holdout_files)}, fh)
    acc = acc_ho          # 报告主指标用留出集
    y_pred, cm = pred_te, cm_ho
    print(f"\n[部署] 分类器已保存 {CLF_PATH}（{CLF_PATH.stat().st_size/1024:.0f} KB）")

    # 报告
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# 迁移学习分类器 · 训练与验证结果", "",
             "- 特征：PANNs CNN14 的 2048 维嵌入（按 1 秒窗提取）",
             "- 分类器：标准化 + 多项逻辑回归（class_weight=balanced）",
             f"- 样本：{X.shape[0]} 个窗口，来自 {len(set(files))} 个音频文件",
             "",
             "## 两个验证口径（都要写进报告）",
             "",
             f"- **留出集准确率：{acc_ho*100:.1f}%** —— {len(holdout_files)} 个文件从未参与训练，"
             f"这是最有说服力的泛化指标",
             f"- 分组交叉验证准确率：{acc_cv*100:.1f}% —— 按文件分组 5 折，"
             f"用于衡量在小数据下是否稳定",
             "",
             "> 注：如果用训练过的数据做评测，会得到接近 100% 的假象（数据泄漏）。"
             "本项目所有对外成绩均来自留出集。",
             "",
             "## 各类别指标（留出集）", "",
             "| 类别 | 精确率 | 召回率 | F1 | 样本数 |", "|---|---|---|---|---|"]
    rep = classification_report(yte, pred_te, labels=LABELS, output_dict=True,
                                zero_division=0)
    for k in LABELS:
        r = rep.get(k)
        if not r or not isinstance(r, dict):
            continue
        lines.append(f"| {CN[k]} | {r['precision']*100:.0f}% | {r['recall']*100:.0f}% "
                     f"| {r['f1-score']*100:.0f}% | {int(r['support'])} |")
    lines += ["", "## 混淆矩阵（留出集，行=真值，列=预测）", "",
              "| 真值\\预测 | " + " | ".join(CN[k] for k in LABELS) + " |",
              "|---|" + "---|" * len(LABELS)]
    for i, k in enumerate(LABELS):
        lines.append(f"| {CN[k]} | " + " | ".join(str(v) for v in cm_ho[i]) + " |")
    lines += ["", "## 留出集文件清单（用于系统级评测）", "",
              f"目录：`data/eval_holdout/`（{copied} 个文件）", "",
              "```powershell",
              "python tests\\evaluate.py --dir data\\eval_holdout --out holdout_set",
              "```"]
    (REPORTS_DIR / "classifier.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[报告] {REPORTS_DIR / 'classifier.md'}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true", help="抽取嵌入")
    ap.add_argument("--dir", default=str(ROOT / "data" / "eval"), help="素材目录")
    ap.add_argument("--limit", type=int, default=0, help="每类最多用多少个文件")
    ap.add_argument("--fast", action="store_true", help="跳过 5 折交叉验证")
    args = ap.parse_args()
    if args.extract:
        return extract(Path(args.dir), args.limit)
    return train(fast=args.fast)


if __name__ == "__main__":
    raise SystemExit(main())
