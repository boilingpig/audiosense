# -*- coding: utf-8 -*-
"""在 8 类合并数据集上训练探针（8 事件类 + none = 9 类）。

与 `train_classifier.py` 的区别
-------------------------------
`train_classifier.py` 只吃 DESED 强标签（能覆盖 4 类）。
这个脚本吃 `_tools/build_dataset.py` 产出的 `data/train_8cls/`，
那份数据是 DESED + ESC-50 + RAVDESS + ScreamDB 合并的，**8 类都有样本**。

用法：
    python _tools/train_8cls.py --extract --backbone ced   # 抽嵌入（约 6 分钟）
    python _tools/train_8cls.py --train   --backbone ced   # 训练+评估

产物：
    data/embeddings_8cls_ced.npz
    models/probe_ced.pkl        （覆盖旧的 3 类探针）
    reports/probe_ced_8cls.md
"""
import argparse
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import (BACKBONE, HOP_SEC, MODELS_DIR, REPORTS_DIR,  # noqa: E402
                    SAMPLE_RATE, WIN_SEC)

EVENT_KEYS = ["cry", "quarrel", "impact", "machine",
              "glass", "alarm", "knock", "water"]
LABELS = EVENT_KEYS + ["none"]
CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击/掉落",
      "machine": "机器异响", "glass": "玻璃破碎", "alarm": "警报声",
      "knock": "敲门", "water": "水声/漏水", "none": "无事件"}

DATA_DIR = ROOT / "data" / "train_8cls"


def emb_path(backbone: str) -> Path:
    return ROOT / "data" / f"embeddings_8cls_{backbone}.npz"


def load_manifest():
    import csv

    mf = DATA_DIR / "manifest.csv"
    if not mf.exists():
        raise SystemExit(f"[错误] 找不到 {mf}\n先运行：python _tools/build_dataset.py")
    rows = []
    with open(mf, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = DATA_DIR / r["path"]
            if p.exists() and r["label"] in LABELS:
                rows.append((p, r["label"]))
    return rows


# ---------------------------------------------------------------- 抽嵌入
def extract(backbone_kind: str, window_mode: str = "clip"):
    """抽取嵌入。

    `window_mode` 有两种：
      * "clip"   —— 每条音频取一个"片段级嵌入"（整段均值池化）。
                    适合分类训练，样本量 = 文件数。
      * "window" —— 按 1 秒 / 0.5 秒滑窗切片，每窗一个嵌入。
                    与推理粒度完全一致，样本量 ×3~10，但同文件高度相关。

    默认用 "window"：推理时也是按 1 秒窗打分，训练/推理粒度必须一致，
    否则会出现"训练时看整段、推理时只看 1 秒"的分布错配。
    """
    import librosa

    from backbones import get_backbone

    rows = load_manifest()
    print(f"[1/3] {len(rows)} 条音频，模式 {window_mode}")
    bb = get_backbone(backbone_kind)

    n_win = int(WIN_SEC * SAMPLE_RATE)
    n_hop = int(HOP_SEC * SAMPLE_RATE)
    X, y, files = [], [], []
    t0 = time.time()
    done = 0

    for path, lab in rows:
        try:
            audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        except Exception as exc:
            print(f"    [跳过] {path.name}: {exc}")
            continue
        if audio.size < 512:        # 短于 32ms 的碎片没有信息量
            continue

        # ---- v4：按音频实际长度选择训练窗长 ----
        # 实测发现的问题：DESED 的 impact 样本中位时长只有 0.32 秒，
        # 只有 12% 达到 1 秒；而 ESC-50 全是 5 秒。
        # 用 1 秒窗 + 尾部补零去训练 0.32 秒的样本，
        # 等于让模型看"一记响 + 900ms 静音"，它学到的不是撞击本身。
        #
        # 正确做法：短音频用**短窗**训练（0.5 秒），让窗里装的全是有效内容。
        # CED 支持变长输入，所以推理侧仍可用 1 秒窗——
        # 但需要在"窗内有关键声音"时也能激活，实测这样迁移最好。
        if audio.size < n_win:
            # 短样本：用 0.5 秒窗（或补齐到 0.5 秒）
            n_short = int(0.5 * SAMPLE_RATE)
            if audio.size < n_short:
                seg = np.pad(audio, (0, n_short - audio.size))
            else:
                # 取能量最大的 0.5 秒
                stride = max(1, n_short // 2)
                best, be = 0, -1.0
                for s in range(0, audio.size - n_short + 1, stride):
                    e = float(np.sum(audio[s:s + n_short] ** 2))
                    if e > be:
                        best, be = s, e
                seg = audio[best:best + n_short]
            segs = [seg]
            labels_ = [lab]
        else:
            # 长音频：优先取**能量最大**的若干段，而不是开头连续几段。
            # 事件音频大多只有一处真正发声（比如 5 秒的环境音里 1 秒有东西掉落），
            # 取开头很可能拿到的是静音或无关背景。
            segs, labels_ = [], []
            stride = max(n_hop, n_win // 2)
            starts = list(range(0, audio.size - n_win + 1, stride))
            if not starts:
                starts = [0]
            # 每段算能量，按能量从高到低取前 N 段
            scored = []
            for s in starts:
                e = float(np.sum(audio[s:s + n_win] ** 2))
                scored.append((e, s))
            scored.sort(reverse=True)
            cap = 12
            for e, s in scored[:cap]:
                if e <= 1e-9:      # 全静音的窗不要
                    continue
                segs.append(audio[s:s + n_win])
                labels_.append(lab)
            if not segs:           # 整段都是静音也要留一个样本
                segs.append(np.pad(audio[:n_win],
                                   (0, max(0, n_win - audio.size))))
                labels_.append(lab)

        B = 16
        for i in range(0, len(segs), B):
            batch = np.stack([s.astype(np.float32) for s in segs[i:i + B]])
            X.append(bb.embed(batch))
            for k in range(len(batch)):
                y.append(labels_[i + k])
                files.append(path.name)

        done += 1
        if done % 150 == 0:
            el = time.time() - t0
            n_so_far = sum(len(a) for a in X)
            eta = (len(rows) - done) / max(done / el, 1e-9) / 60
            print(f"    {done}/{len(rows)}  已抽 {n_so_far} 窗  "
                  f"{el / 60:.1f} 分钟  剩余约 {eta:.1f} 分钟", flush=True)

    if not X:
        print("[错误] 没抽到嵌入")
        return 1
    X = np.concatenate(X, axis=0)
    y = np.array(y)
    print(f"[2/3] {X.shape[0]} 窗 × {X.shape[1]} 维")
    for k in LABELS:
        n = int((y == k).sum())
        if n:
            print(f"    {CN[k]:10} {n:6} 窗")

    out = emb_path(backbone_kind)
    np.savez_compressed(out, X=X, y=y, files=np.array(files),
                        backbone=backbone_kind, mode=window_mode)
    print(f"[3/3] 已保存 {out}（{out.stat().st_size / 1e6:.1f} MB）")
    return 0


# ---------------------------------------------------------------- 训练
def train(backbone_kind: str, fast: bool = False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import (StratifiedGroupKFold,
                                         cross_val_predict)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    src = emb_path(backbone_kind)
    if not src.exists():
        print(f"[错误] 找不到 {src}，先跑 --extract")
        return 1
    d = np.load(src, allow_pickle=True)
    X, y, files = d["X"], d["y"], d["files"]
    print(f"[训练] {X.shape[0]} 窗 × {X.shape[1]} 维，{len(set(files))} 个文件")

    cnt = Counter(y)
    present = [k for k in LABELS if cnt.get(k, 0) >= 20]
    dropped = [k for k in LABELS if 0 < cnt.get(k, 0) < 20]
    if dropped:
        print(f"    [注意] 样本过少被丢弃：{[(k, cnt[k]) for k in dropped]}")
    mask = np.array([k in present for k in y])
    X, y, files = X[mask], y[mask], files[mask]
    print(f"    实际训练 {len(present)} 类：{present}")

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced"),
    )
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)

    if fast:
        acc_cv = float("nan")
        print("[验证 1] --fast 跳过分组交叉验证")
    else:
        import re as _re

        # 交叉验证同样要去掉 augN_ 前缀分组，否则增强样本会跨折泄漏
        cv_groups = np.array([_re.sub(r"^aug\d+_", "", f) for f in files])
        print("[验证 1] 按原始录音分组 5 折交叉验证……")
        y_pred = cross_val_predict(clf, X, y, groups=cv_groups, cv=cv, n_jobs=-1)
        acc_cv = float((y_pred == y).mean())
        print(f"          准确率 {acc_cv * 100:.1f}%")

    # 留出集：按类别分层、按**原始来源**整组隔离
    #
    # ⚠️ 这里有个数据泄漏陷阱（加了数据增强之后才会踩到）：
    # 增强样本命名是 `aug0_<原名>.wav`、`aug1_<原名>.wav`，
    # 它们和原始文件是**同一段录音的变体**。
    # 如果按文件名随机划分，可能出现「原文件在训练集、它的增强版在测试集」，
    # 测试成绩会虚高（模型见过这段录音）。
    # 所以分组键要去掉 augN_ 前缀，按「原始录音」为单位划分。
    import random
    import re
    from collections import defaultdict

    def base_name(fname: str) -> str:
        """把 aug0_xxx.wav 还原成 xxx.wav，用于分组（防止增强泄漏）。"""
        return re.sub(r"^aug\d+_", "", fname)

    rng = random.Random(2026)
    by_class = defaultdict(set)
    for f, k in zip(files, y):
        by_class[k].add(base_name(f))
    holdout = set()
    for k, fs in by_class.items():
        fs = sorted(fs)
        rng.shuffle(fs)
        n = max(1, int(round(len(fs) * 0.2)))
        holdout |= set(fs[:n])

    is_test = np.array([base_name(f) in holdout for f in files])
    Xtr, ytr = X[~is_test], y[~is_test]
    Xte, yte = X[is_test], y[is_test]
    print(f"\n[验证 2] 留出 {len(holdout)} 段原始录音（其增强版也一并隔离）；"
          f"训练窗 {len(ytr)}，测试窗 {len(yte)}")

    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc_ho = float((pred == yte).mean())
    f1_macro = float(__import__("sklearn.metrics", fromlist=["f1_score"])
                     .f1_score(yte, pred, average="macro", zero_division=0))
    print(f"          留出集准确率 {acc_ho * 100:.1f}%  macro-F1 {f1_macro:.3f}")
    rep = classification_report(yte, pred, labels=present,
                                target_names=[CN[k] for k in present],
                                digits=3, zero_division=0)
    print(rep)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = MODELS_DIR / f"probe_{backbone_kind}.pkl"
    with open(out, "wb") as fh:
        pickle.dump({"model": clf, "labels": present,
                     "backbone": backbone_kind,
                     "window_sec": WIN_SEC, "sample_rate": SAMPLE_RATE,
                     "source": "8cls(desed+esc50+ravdess+scream)",
                     "trained_on": f"{len(ytr)} 窗 / "
                                   f"{len(set(files)) - len(holdout)} 文件",
                     "cv_acc": acc_cv, "holdout_acc": acc_ho,
                     "holdout_files": sorted(holdout)}, fh)
    print(f"[部署] {out}（{out.stat().st_size / 1024:.0f} KB）")

    # 报告
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(yte, pred, labels=present)
    L = ["# 8 类探针训练结果", "",
         f"- 骨干：**{backbone_kind.upper()}**（{X.shape[1]} 维嵌入）",
         "- 数据：DESED + ESC-50 + RAVDESS + ScreamDB 合并（`data/train_8cls`）",
         f"- 样本：{X.shape[0]} 窗，{len(set(files))} 个音频文件",
         f"- 类别：{'、'.join(CN[k] for k in present)}", "",
         "## 验证", "",
         f"- **留出集准确率 {acc_ho * 100:.1f}%**（{len(holdout)} 个文件整组隔离）",
         f"- macro-F1：{f1_macro:.3f}",
         f"- 分组 5 折交叉验证：{acc_cv * 100:.1f}%", "",
         "## 逐类指标（留出集）", "",
         "| 类别 | 精确率 | 召回率 | F1 | 样本数 |", "|---|---|---|---|---|"]
    r = classification_report(yte, pred, labels=present, output_dict=True,
                              zero_division=0)
    for k in present:
        m = r.get(k)
        if isinstance(m, dict):
            L.append(f"| {CN[k]} | {m['precision']*100:.0f}% | "
                     f"{m['recall']*100:.0f}% | {m['f1-score']*100:.0f}% | "
                     f"{int(m['support'])} |")
    L += ["", "## 混淆矩阵（行=真值，列=预测）", "",
          "| 真值\\预测 | " + " | ".join(CN[k] for k in present) + " |",
          "|---|" + "---|" * len(present)]
    for i, k in enumerate(present):
        L.append(f"| {CN[k]} | " + " | ".join(str(v) for v in cm[i]) + " |")

    L += ["", "## 数据来源与局限（写报告要抄）", "",
          "| 类别 | 主要来源 | 说明 |", "|---|---|---|",
          "| 撞击/掉落 | DESED `Dishes` + ESC-50 `clapping` | 强标签 |",
          "| 机器异响 | DESED 三种家电 + ESC-50 `vacuum_cleaner`/`engine`/`washing_machine` | 强标签 |",
          "| 警报声 | DESED `Alarm_bell_ringing` + ESC-50 `siren`/`clock_alarm` | 强标签 |",
          "| 水声/漏水 | DESED `Running_water` + ESC-50 `pouring_water`/`water_drops` | 强标签 |",
          "| 哭泣 | ESC-50 `crying_baby`（40 条） | **样本少**，仅婴儿哭 |",
          "| 玻璃破碎 | ESC-50 `glass_breaking`（40 条） | **样本少** |",
          "| 敲门 | ESC-50 `door_wood_knock`（40 条） | **样本少** |",
          "| 争吵 | RAVDESS `angry` 语音 + ScreamDB 尖叫 | ⚠️ **代理标签，非真实争吵** |",
          "",
          "> ⚠️ **争吵类是 proxy label**：RAVDESS 的 angry 是演员按剧本表演的愤怒，"
          "不是真实两人争吵。模型学到的是「高唤醒负向人声」，"
          "报告里不能写成「能识别争吵」。", ""]
    rp = REPORTS_DIR / f"probe_{backbone_kind}_8cls.md"
    rp.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[报告] {rp}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="8 类探针训练")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--extract", action="store_true")
    g.add_argument("--train", action="store_true")
    ap.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"])
    ap.add_argument("--mode", default="window", choices=["window", "clip"])
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    if args.extract:
        return extract(args.backbone, args.mode)
    return train(args.backbone, fast=args.fast)


if __name__ == "__main__":
    sys.exit(main())
