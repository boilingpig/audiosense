# -*- coding: utf-8 -*-
"""阶段 3.5：迁移学习 —— 在骨干嵌入上训练 4+1 类事件探针

思路
----
骨干（CED / PANNs）已经把声音编码成向量（它"听懂"的特征）。我们不再自己
设计规则，而是在这些向量上训一个轻量探针（逻辑回归）。这既能用上预训练
知识，又不需要 GPU、不需要微调骨干，CPU 上几十秒就训完。

类别：cry / quarrel / impact / machine / none（none = 正常人声、背景噪声，不报警）

v2 的两个改动（都是 v1 实测算出来的问题）
-----------------------------------------
1. **骨干可切换**：v1 把 PANNs 写死。现在 `--backbone {ced,panns}`，
   产物文件名带骨干名（`probe_ced.pkl` / `probe_panns.pkl`），
   避免用一个骨干的探针去推理另一个骨干的嵌入（维度不同会直接崩）。
2. **支持 DESED 真实强标签数据**：v1 只能读 `data/eval` 那种"文件名前缀即类别"
   的目录。现在 `--desed` 走 `data/eval_desed`，按强标签的 onset/offset
   判断**每个 1 秒窗**是否真的包含某类事件——这才是 SED 该有的标注粒度。

用法
----
    python _tools/train_classifier.py --extract --backbone ced          # 抽嵌入
    python _tools/train_classifier.py --train --backbone ced            # 训练+验证
    python _tools/train_classifier.py --extract --desed --backbone ced  # 用 DESED 抽
"""
import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import (BACKBONE, HOP_SEC, MODELS_DIR, REPORTS_DIR,  # noqa: E402
                    SAMPLE_RATE, WIN_SEC)

LABELS = ["cry", "quarrel", "impact", "machine", "none"]
CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击/掉落",
      "machine": "机器异响", "none": "无事件"}

# DESED 的原始类别 -> 本项目的 4 类业务事件。
# 只映射语义确实成立的：
#   Dishes（餐具碰撞）               -> impact
#   Vacuum_cleaner / Blender / Electric_shaver_toothbrush -> machine
#   Speech / Dog / Cat / Frying / Running_water / Alarm_bell_ringing -> none（负样本）
# 哭泣与争吵在 DESED 里不存在（详见 docs/数据与方案选择.md），只能靠自录数据。
DESED_TO_EVENT = {
    "Dishes": "impact",
    "Vacuum_cleaner": "machine",
    "Blender": "machine",
    "Electric_shaver_toothbrush": "machine",
    "Speech": "none",
    "Dog": "none",
    "Cat": "none",
    "Frying": "none",
    "Running_water": "none",
    "Alarm_bell_ringing": "none",
}


def label_of(path: Path) -> str:
    """v1 的目录约定：文件名前缀即类别，noise 归到 none。"""
    key = path.stem.split("_")[0]
    return "none" if key == "noise" else key


def probe_path(backbone: str) -> Path:
    return MODELS_DIR / f"probe_{backbone}.pkl"


# ---------------------------------------------------------------- 抽嵌入
def _extract_dir(data_dir: Path, backbone_kind: str, limit: int = 0):
    """v1 约定：<类别>_<序号>.wav，整段音频的每个滑窗都标成该类别。"""
    import librosa

    from backbones import get_backbone

    files = sorted(data_dir.rglob("*.wav"))
    if limit:
        buckets, picked = defaultdict(int), []
        for f in files:
            k = label_of(f)
            if k not in LABELS or buckets[k] >= limit:
                continue
            picked.append(f)
            buckets[k] += 1
        files = picked
    print(f"[1/3] 待处理 {len(files)} 个文件（{data_dir}）")

    bb = get_backbone(backbone_kind)
    n_win, n_hop = int(WIN_SEC * SAMPLE_RATE), int(HOP_SEC * SAMPLE_RATE)
    X, y, fnames, starts = [], [], [], []
    t0, done = time.time(), 0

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

        segs, meta = [], []
        for start in range(0, len(y16) - n_win + 1, n_hop):
            segs.append(y16[start:start + n_win].astype(np.float32))
            meta.append(start / SAMPLE_RATE)
        B = 16
        for i in range(0, len(segs), B):
            batch = np.stack(segs[i:i + B])
            X.append(bb.embed(batch))
            for k in range(len(batch)):
                y.append(lab)
                fnames.append(path.name)
                starts.append(meta[i + k])
        done += 1
        if done % 40 == 0:
            el = time.time() - t0
            n_so_far = sum(len(a) for a in X)
            eta = (len(files) - done) / max(done / el, 1e-9) / 60
            print(f"    进度 {done}/{len(files)}  已抽 {n_so_far} 窗  "
                  f"用时 {el/60:.1f} 分钟  剩余约 {eta:.1f} 分钟", flush=True)

    return X, y, fnames, starts


def _extract_desed(backbone_kind: str, limit: int = 0):
    """DESED 强标签：每个 1 秒窗按"是否与某个事件区间重叠"打标签。

    这是本项目第一次拿到**窗口级真值**（v1 只有文件级），
    它对 SED 才是正确粒度：一个 10 秒 clip 里可能只有 0.8 秒有餐具声，
    旧做法会把整段 10 秒都标成 impact，等于制造噪声标签。
    """
    import csv
    import librosa

    from backbones import get_backbone

    base = ROOT / "data" / "eval_desed"
    wav_dir = base / "wav"
    ann = base / "annotations.csv"
    if not wav_dir.exists() or not ann.exists():
        print(f"[错误] 缺少 DESED 数据，先运行：python _tools/fetch_desed.py")
        return [], [], [], []

    per_file = defaultdict(list)
    with open(ann, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lab = DESED_TO_EVENT.get(row["event_label"])
            if lab is None:
                continue
            per_file[row["filename"]].append(
                (float(row["onset"]), float(row["offset"]), lab))

    names = sorted(per_file)
    if limit:
        names = names[:limit]
    print(f"[1/3] DESED：{len(names)} 个 clip 带可用标签"
          f"（其余 {len(list(wav_dir.glob('*.wav'))) - len(names)} 个 clip "
          f"只含不可映射的事件）")

    bb = get_backbone(backbone_kind)
    n_win, n_hop = int(WIN_SEC * SAMPLE_RATE), int(HOP_SEC * SAMPLE_RATE)
    X, y, fnames, starts = [], [], [], []
    t0, done = time.time(), 0

    for name in names:
        path = wav_dir / name
        if not path.exists():
            continue
        y16, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        if len(y16) < n_win:
            continue
        segs, meta = [], []
        for start in range(0, len(y16) - n_win + 1, n_hop):
            w0, w1 = start / SAMPLE_RATE, (start + n_win) / SAMPLE_RATE
            # 只在**事件类**之间竞争，别让 none 类（Speech/Dog/...）把事件挤掉。
            # 这是实测踩到的坑：DESED 里一段 10 秒 clip 常常整段都有 Speech，
            # 若按"重叠时长最长的标签"取值，Speech 永远赢，Dishes 一个窗都留不下
            # （第一次实现就只剩 29 个 impact 正样本，而且全是错标）。
            best, best_ov, best_dur = "none", 0.0, 0.0
            for on, off, lab in per_file[name]:
                if lab == "none":
                    continue
                ov = min(w1, off) - max(w0, on)
                if ov > best_ov:
                    best, best_ov, best_dur = lab, ov, off - on
            # 重叠门槛按事件时长自适应，而不是固定的 30% 窗长：
            #   DESED 里 Dishes（餐具碰撞）时长中位数只有 0.33 秒，而滑窗是 1 秒，
            #   用固定 0.3 秒门槛几乎留不下瞬态正样本。
            #   正确判据是"这个事件是否主要落在这个窗里"：
            #   重叠 >= min(事件时长, 窗长) 的一半即为正样本。
            need = 0.5 * min(best_dur, WIN_SEC) if best != "none" else WIN_SEC
            lab = best if best_ov >= need else "none"
            segs.append(y16[start:start + n_win].astype(np.float32))
            meta.append((start / SAMPLE_RATE, lab))
        B = 16
        for i in range(0, len(segs), B):
            batch = np.stack(segs[i:i + B])
            X.append(bb.embed(batch))
            for k in range(len(batch)):
                y.append(meta[i + k][1])
                fnames.append(name)
                starts.append(meta[i + k][0])
        done += 1
        if done % 50 == 0:
            el = time.time() - t0
            print(f"    进度 {done}/{len(names)}  已抽 {sum(len(a) for a in X)} 窗  "
                  f"用时 {el/60:.1f} 分钟", flush=True)

    return X, y, fnames, starts


def extract(backbone_kind: str, use_desed: bool, data_dir: Path,
            limit: int = 0):
    path_backbone = backbone_kind
    if use_desed:
        X, y, fnames, starts = _extract_desed(backbone_kind, limit)
    else:
        X, y, fnames, starts = _extract_dir(data_dir, backbone_kind, limit)

    if not X:
        print("[错误] 没有抽到任何嵌入")
        return 1
    X = np.concatenate(X, axis=0)
    y_arr = np.array(y)
    print(f"[2/3] 完成：{X.shape[0]} 个窗口 × {X.shape[1]} 维")
    for k in LABELS:
        n = int((y_arr == k).sum())
        if n:
            print(f"    {CN[k]:<8} {n:>6} 窗")

    out = (ROOT / "data" /
           (f"embeddings_desed_{path_backbone}.npz" if use_desed
            else f"embeddings_{path_backbone}.npz"))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y_arr,
                        files=np.array(fnames), starts=np.array(starts),
                        backbone=path_backbone, source="desed" if use_desed else "dir")
    print(f"[3/3] 嵌入已保存 {out}（{out.stat().st_size/1e6:.1f} MB）")
    return 0


# ---------------------------------------------------------------- 训练
def train(backbone_kind: str, use_desed: bool, fast: bool = False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import (StratifiedGroupKFold,
                                         cross_val_predict)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    emb = (ROOT / "data" /
           (f"embeddings_desed_{backbone_kind}.npz" if use_desed
            else f"embeddings_{backbone_kind}.npz"))
    if not emb.exists():
        print(f"[错误] 找不到 {emb}，先跑 --extract")
        return 1

    d = np.load(emb, allow_pickle=True)
    X, y, files = d["X"], d["y"], d["files"]
    print(f"[训练] {X.shape[0]} 窗 × {X.shape[1]} 维，"
          f"{len(set(y))} 类，{len(set(files))} 个文件")

    counts = Counter(y)
    keep = {k for k, v in counts.items() if v >= 10}
    mask = np.array([k in keep for k in y])
    if not mask.all():
        print(f"    [注意] 丢弃样本过少的类别：{set(counts) - keep}")
    X, y, files = X[mask], y[mask], files[mask]
    present = [k for k in LABELS if k in set(y)]

    clf = make_pipeline(
        StandardScaler(),
        # sklearn ≥1.7 已移除 multi_class 参数，lbfgs 求解器默认就是多项逻辑回归
        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
    )
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    if fast:
        print("[验证 1] --fast：跳过分组交叉验证")
        acc_cv = float("nan")
    else:
        print("[验证 1] 按文件分组 5 折交叉验证（同一段音频的窗口不会跨折）……")
        y_pred = cross_val_predict(clf, X, y, groups=files, cv=cv, n_jobs=-1)
        acc_cv = float((y_pred == y).mean())
        print(f"          分组交叉验证准确率：{acc_cv * 100:.1f}%")

    # ---- 验证 2：留出集（按文件整组隔离，真正没参与训练）----
    import random

    rng = random.Random(2026)
    by_class = defaultdict(set)
    for f, k in zip(files, y):
        by_class[k].add(f)
    holdout_files = set()
    for k, fs in by_class.items():
        fs = sorted(fs)
        rng.shuffle(fs)
        n = max(1, int(round(len(fs) * 0.2)))
        holdout_files |= set(fs[:n])

    is_test = np.array([f in holdout_files for f in files])
    Xtr, ytr = X[~is_test], y[~is_test]
    Xte, yte = X[is_test], y[is_test]
    print(f"\n[验证 2] 留出集：{len(holdout_files)} 个文件从未参与训练；"
          f"训练窗 {len(ytr)}，测试窗 {len(yte)}")
    clf.fit(Xtr, ytr)
    pred_te = clf.predict(Xte)
    acc_ho = float((pred_te == yte).mean())
    print(f"          留出集准确率：{acc_ho * 100:.1f}%")
    print(classification_report(yte, pred_te, labels=present,
                                target_names=[CN[k] for k in present], digits=3,
                                zero_division=0))
    cm_ho = confusion_matrix(yte, pred_te, labels=present)

    # ---- 保存部署模型（只用 80% 训练部分，留出集保持干净）----
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    clf.fit(Xtr, ytr)
    out_path = probe_path(backbone_kind)
    with open(out_path, "wb") as fh:
        pickle.dump({"model": clf, "labels": present,
                     "backbone": backbone_kind,
                     "window_sec": WIN_SEC, "sample_rate": SAMPLE_RATE,
                     "source": "desed" if use_desed else "dir",
                     "trained_on": f"{len(ytr)} 窗 / "
                                   f"{len(set(files)) - len(holdout_files)} 文件",
                     "holdout_files": sorted(holdout_files),
                     "cv_acc": acc_cv, "holdout_acc": acc_ho}, fh)
    print(f"\n[部署] 探针已保存 {out_path}"
          f"（{out_path.stat().st_size / 1024:.0f} KB）")

    # ---- 报告 ----
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    src_cn = "DESED public eval（强标签）" if use_desed else "自建目录（文件名前缀）"
    L = ["# 迁移学习探针 · 训练与验证结果", "",
         f"- 骨干：**{backbone_kind.upper()}**（{X.shape[1]} 维嵌入，按 1 秒窗提取）",
         f"- 数据来源：{src_cn}",
         "- 探针：标准化 + 多项逻辑回归（class_weight=balanced）",
         f"- 样本：{X.shape[0]} 个窗口，来自 {len(set(files))} 个音频文件",
         "",
         "## 两个验证口径（都要写进报告）", "",
         f"- **留出集准确率：{acc_ho * 100:.1f}%** —— "
         f"{len(holdout_files)} 个文件从未参与训练，这是最有说服力的泛化指标",
         f"- 分组交叉验证准确率：{acc_cv * 100:.1f}% —— 按文件分组 5 折", "",
         "> 注：如果用训练过的数据做评测，会得到接近 100% 的假象（数据泄漏）。"
         "本项目所有对外成绩均来自留出集。", "",
         "## 各类别指标（留出集）", "",
         "| 类别 | 精确率 | 召回率 | F1 | 样本数 |", "|---|---|---|---|---|"]
    rep = classification_report(yte, pred_te, labels=present,
                                output_dict=True, zero_division=0)
    for k in present:
        r = rep.get(k)
        if not isinstance(r, dict):
            continue
        L.append(f"| {CN[k]} | {r['precision']*100:.0f}% | {r['recall']*100:.0f}% "
                 f"| {r['f1-score']*100:.0f}% | {int(r['support'])} |")
    L += ["", "## 混淆矩阵（留出集，行=真值，列=预测）", "",
          "| 真值\\预测 | " + " | ".join(CN[k] for k in present) + " |",
          "|---|" + "---|" * len(present)]
    for i, k in enumerate(present):
        L.append(f"| {CN[k]} | " + " | ".join(str(v) for v in cm_ho[i]) + " |")
    L += ["", "## 复现命令", "", "```powershell",
          f"python _tools\\train_classifier.py --extract "
          f"{'--desed ' if use_desed else ''}--backbone {backbone_kind}",
          f"python _tools\\train_classifier.py --train "
          f"{'--desed ' if use_desed else ''}--backbone {backbone_kind}",
          "```"]
    out_md = REPORTS_DIR / f"probe_{backbone_kind}{'_desed' if use_desed else ''}.md"
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[报告] {out_md}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="阶段3.5：训练事件探针")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--extract", action="store_true", help="抽取嵌入")
    g.add_argument("--train", action="store_true", help="训练+验证")
    ap.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"])
    ap.add_argument("--desed", action="store_true",
                    help="用 DESED 强标签数据（窗口级真值）")
    ap.add_argument("--dir", default=str(ROOT / "data" / "eval"),
                    help="自建素材目录（不使用 --desed 时）")
    ap.add_argument("--limit", type=int, default=0, help="最多用多少个文件")
    ap.add_argument("--fast", action="store_true", help="跳过 5 折交叉验证")
    args = ap.parse_args()

    if args.extract:
        return extract(args.backbone, args.desed, Path(args.dir), args.limit)
    return train(args.backbone, args.desed, fast=args.fast)


if __name__ == "__main__":
    raise SystemExit(main())
