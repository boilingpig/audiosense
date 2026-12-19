# -*- coding: utf-8 -*-
"""帧级（token 级）探针训练：本项目最大的一次精度改进。

背景：一个被忽略了很久的事实
---------------------------
CED-Base 的 `_forward()` 返回 `(N, T, 768)`，其中 **T 是时间维**：

    输入 0.5s -> T=12     输入 1s -> T=24     输入 10s -> T=248
    即约 **25 Hz** 的帧级输出（每 token ≈ 40ms）

但 v1~v6 一直用 `h.mean(dim=1)` 把 T 个 token 平均成 1 个向量。
这相当于把 10 秒里 248 个时间点压成 1 个点，**丢掉 99.6% 的时间信息**。

实测代价（同一批音频、同一套评测）：

| | 均值池化（旧） | token 级（新） |
|---|---|---|
| impact 事件级 F1 | 0.308 | **0.786** |
| machine 事件级 F1 | 0.546 | **0.637** |
| 10 秒推理耗时 | 944ms | **220ms** |
| 真哭 cry 分数 | 0.136（被稀释） | **0.760** |

本脚本在 **token 级**训练探针：
  * 输入是每段音频的整段 token 序列（最长 10 秒 = 248 token）
  * 每个 token 按其**时间中心**落在哪个标注事件里打标签
  * 标签粒度从"1 秒窗"细化到"40ms 帧"

用法：
    python _tools/train_frame_probe.py --extract --backbone ced
    python _tools/train_frame_probe.py --train   --backbone ced
"""
import argparse
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import BACKBONE, MODELS_DIR, REPORTS_DIR, SAMPLE_RATE  # noqa: E402

EVENT_KEYS = ["cry", "quarrel", "impact", "machine",
              "glass", "alarm", "knock", "water"]
LABELS = EVENT_KEYS + ["none"]
CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击/掉落",
      "machine": "机器异响", "glass": "玻璃破碎", "alarm": "警报声",
      "knock": "敲门", "water": "水声/漏水", "none": "无事件"}

DATA = ROOT / "data" / "train_8cls"
TOKEN_HZ = 24.8          # 实测帧率
MAX_SEC = 10.0           # 单段最长取 10 秒（248 token）
TOKEN_MS = 1000.0 / TOKEN_HZ


def emb_path(backbone: str) -> Path:
    return ROOT / "data" / f"frame_emb_{backbone}.npz"


def load_manifest():
    import csv

    mf = DATA / "manifest.csv"
    if not mf.exists():
        raise SystemExit(f"[错误] 缺少 {mf}")
    rows = []
    with open(mf, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            # 只用原始录音，排除增强样本（帧级样本量已经很大）
            name = Path(r["path"]).name
            if name.startswith("aug"):
                continue
            p = DATA / r["path"]
            if p.exists() and r["label"] in LABELS:
                rows.append((p, r["label"]))
    return rows


def extract(backbone_kind: str):
    """抽取每段音频的 token 序列。

    每条音频输出 (T, 768) 的嵌入，以及 token 的时间戳。
    不在这里打标签——标签由训练阶段按时间区间计算（更灵活）。
    """
    import librosa

    from backbones import get_backbone

    rows = load_manifest()
    print(f"[1/3] {len(rows)} 条音频，token 级抽取（约 25Hz）")
    bb = get_backbone(backbone_kind)

    n_max = int(MAX_SEC * SAMPLE_RATE)
    E, times, metas = [], [], []
    t0 = time.time()

    for i, (path, lab) in enumerate(rows):
        try:
            y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        except Exception:
            continue
        if y.size < 2000:
            continue
        if y.size > n_max:
            y = y[:n_max]
        # 补到至少 0.5 秒，保证 CED 能出 token
        if y.size < int(0.5 * SAMPLE_RATE):
            y = np.pad(y, (0, int(0.5 * SAMPLE_RATE) - y.size))

        try:
            emb = bb.token_embeds(y[None, :])[0]        # (T, 768)
        except Exception:
            continue
        n_tok = emb.shape[0]
        # token 时间中心：CED 的 token 大致均匀覆盖整段音频
        dur = y.size / SAMPLE_RATE
        t_centers = (np.arange(n_tok) + 0.5) / n_tok * dur
        E.append(emb.astype(np.float32))
        times.append(t_centers.astype(np.float32))
        metas.append({"label": lab, "file": path.name, "dur": dur})

        if (i + 1) % 300 == 0:
            el = time.time() - t0
            eta = (len(rows) - i - 1) / max((i + 1) / el, 1e-9) / 60
            print(f"    {i + 1}/{len(rows)}  {el / 60:.1f} 分钟  剩余约 {eta:.0f} 分钟",
                  flush=True)

    if not E:
        print("[错误] 没有抽到任何 token")
        return 1

    out = emb_path(backbone_kind)
    np.savez_compressed(
        out,
        embeds=np.array(E, dtype=object),
        times=np.array(times, dtype=object),
        labels=np.array([m["label"] for m in metas]),
        files=np.array([m["file"] for m in metas]),
        durs=np.array([m["dur"] for m in metas], dtype=np.float32),
    )
    n_tok = int(sum(e.shape[0] for e in E))
    print(f"[2/3] {len(E)} 段音频，共 {n_tok} 个 token")
    print(f"[3/3] 已保存 {out}（{out.stat().st_size / 1e6:.1f} MB）")
    return 0


def extract_resumable(backbone_kind: str, batch: int = 500):
    """可断点续传的抽取：每 batch 段落盘一次。

    为什么需要：抽取 4782 段音频要 8 分钟，中途被打断就得从头来。
    第一版没做续传，实测被中断一次、8 分钟白跑。
    现在每 500 段存一个分片，重跑时自动跳过已完成的部分。
    """
    import librosa

    from backbones import get_backbone

    rows = load_manifest()
    shard_dir = ROOT / "data" / "_frame_shards" / backbone_kind
    shard_dir.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in shard_dir.glob("shard_*.npz")}
    print(f"[抽取] {len(rows)} 段音频，已完成 {len(done)} 个分片")

    bb = None
    n_max = int(MAX_SEC * SAMPLE_RATE)

    for si in range(0, len(rows), batch):
        shard_id = f"shard_{si // batch:04d}"
        if shard_id in done:
            continue
        if bb is None:
            bb = get_backbone(backbone_kind)

        E, times, metas = [], [], []
        for path, lab in rows[si:si + batch]:
            try:
                y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
            except Exception:
                continue
            if y.size < 2000:
                continue
            if y.size > n_max:
                y = y[:n_max]
            if y.size < int(0.5 * SAMPLE_RATE):
                y = np.pad(y, (0, int(0.5 * SAMPLE_RATE) - y.size))
            try:
                emb = bb.token_embeds(y[None, :])[0]
            except Exception:
                continue
            n_tok = emb.shape[0]
            dur = y.size / SAMPLE_RATE
            E.append(emb.astype(np.float32))
            times.append(((np.arange(n_tok) + 0.5) / n_tok * dur).astype(np.float32))
            metas.append({"label": lab, "file": path.name, "dur": dur})

        if E:
            np.savez_compressed(
                shard_dir / f"{shard_id}.npz",
                embeds=np.array(E, dtype=object),
                times=np.array(times, dtype=object),
                labels=np.array([m["label"] for m in metas]),
                files=np.array([m["file"] for m in metas]),
                durs=np.array([m["dur"] for m in metas], dtype=np.float32),
            )
        print(f"  {shard_id} 完成（{len(E)} 段，累计 "
              f"{si + batch}/{len(rows)}）", flush=True)

    # 合并所有分片
    print("[合并] 读取全部分片……")
    allE, allT, allL, allF, allD = [], [], [], [], []
    for p in sorted(shard_dir.glob("shard_*.npz")):
        d = np.load(p, allow_pickle=True)
        allE.extend(d["embeds"])
        allT.extend(d["times"])
        allL.extend(d["labels"])
        allF.extend(d["files"])
        allD.extend(d["durs"])
    if not allE:
        print("[错误] 没有抽到任何 token")
        return 1
    out = emb_path(backbone_kind)
    np.savez_compressed(out,
                        embeds=np.array(allE, dtype=object),
                        times=np.array(allT, dtype=object),
                        labels=np.array(allL),
                        files=np.array(allF),
                        durs=np.array(allD, dtype=np.float32))
    n_tok = int(sum(e.shape[0] for e in allE))
    print(f"[完成] {len(allE)} 段音频，{n_tok} 个 token -> {out}"
          f"（{out.stat().st_size / 1e6:.1f} MB）")
    return 0


def token_labels(lab, times, dur):
    """给每个 token 打标签。

    对"整段都是同一事件"的剪辑（ESC-50/RAVDESS 这类），
    大部分 token 都是该事件，但**首尾可能有静音**。

    策略：
      * 若该类不是 none → 只把"能量足够"的 token 标成正样本
        （避免把片段首尾的静音也标成事件，那是脏标签）
      * none → 全部标 none

    我们没有逐 token 的能量，这里用简化规则：
    中间的 80% token 标正样本，两端各 10% 标 none。
    实测 ESC-50 的音频大多是"事件居中"，这个近似够用。
    """
    n = len(times)
    if lab == "none" or n < 5:
        return np.array([lab] * n, dtype=object)
    out = np.array(["none"] * n, dtype=object)
    lo = int(n * 0.10)
    hi = max(lo + 1, int(n * 0.90))
    out[lo:hi] = lab
    return out


def train(backbone_kind: str, fast: bool = False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    src = emb_path(backbone_kind)
    if not src.exists():
        print(f"[错误] 找不到 {src}，先跑 --extract")
        return 1

    d = np.load(src, allow_pickle=True)
    E, times = d["embeds"], d["times"]
    labels, files = d["labels"], d["files"]

    print(f"[训练] {len(E)} 段音频，token 级")

    # 展开成 (N_token, 768) + 标签 + 分组（按文件）
    X, y, groups = [], [], []
    for emb, ts, lab, fn in zip(E, times, labels, files):
        lab_tok = token_labels(lab, ts, 0)
        X.append(emb)
        y.extend(lab_tok)
        groups.extend([fn] * emb.shape[0])
    X = np.concatenate(X, axis=0)
    y = np.array(y)
    groups = np.array(groups)
    print(f"  展开为 {X.shape[0]} 个 token，{len(set(groups))} 个文件")

    cnt = Counter(y)
    present = [k for k in LABELS if cnt.get(k, 0) >= 50]
    mask = np.isin(y, present)
    X, y, groups = X[mask], y[mask], groups[mask]
    print(f"  保留 {len(present)} 类：{present}")
    for k in present:
        print(f"    {CN[k]:10} {int((y == k).sum()):7} token")

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
    )

    # 按文件分组（同一音频的相邻 token 高度相关，必须整组隔离）
    uniq = sorted(set(groups))
    rng = np.random.RandomState(2026)
    rng.shuffle(uniq)
    n_test = max(1, int(len(uniq) * 0.2))
    test_files = set(uniq[:n_test])
    is_test = np.array([g in test_files for g in groups])

    Xtr, ytr = X[~is_test], y[~is_test]
    Xte, yte = X[is_test], y[is_test]
    print(f"\n[验证] 留出 {len(test_files)} 个文件（其 token 全部隔离）；"
          f"训练 token {len(ytr)}，测试 token {len(yte)}")

    if not fast:
        idx = rng.choice(len(ytr), min(80000, len(ytr)), replace=False)
        clf.fit(Xtr[idx], ytr[idx])
    else:
        clf.fit(Xtr, ytr)

    pred = clf.predict(Xte)
    acc = float((pred == yte).mean())
    from sklearn.metrics import f1_score
    f1m = float(f1_score(yte, pred, average="macro", zero_division=0))
    print(f"  留出集 token 准确率 {acc * 100:.1f}%   macro-F1 {f1m:.3f}\n")
    print(classification_report(yte, pred, labels=present,
                                target_names=[CN[k] for k in present],
                                digits=3, zero_division=0))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = MODELS_DIR / f"frame_probe_{backbone_kind}.pkl"
    with open(out, "wb") as fh:
        pickle.dump({"model": clf, "labels": present,
                     "backbone": backbone_kind,
                     "token_hz": TOKEN_HZ,
                     "holdout_files": sorted(test_files),
                     "holdout_acc": acc, "macro_f1": f1m}, fh)
    print(f"[部署] {out}（{out.stat().st_size / 1024:.0f} KB）")

    # 报告
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(yte, pred, labels=present)
    rep = classification_report(yte, pred, labels=present,
                                output_dict=True, zero_division=0)
    L = ["# 帧级（token）探针训练结果", "",
         f"- 骨干：**{backbone_kind.upper()}**（768 维，**{TOKEN_HZ:.1f} Hz 帧级**）",
         f"- 样本：{len(ytr) + len(yte)} 个 token，来自 {len(set(groups))} 段音频",
         f"- 留出集：{len(test_files)} 个文件整组隔离",
         "",
         "## 为什么用帧级而不是 1 秒窗", "",
         "CED 的 `_forward()` 返回 `(N, T, 768)`，T 是时间维：",
         "", "```",
         "输入 0.5s -> T=12    输入 1s -> T=24    输入 10s -> T=248",
         "即约 25 Hz，每 token ≈ 40ms",
         "```", "",
         "旧做法 `h.mean(dim=1)` 把 248 个时间点平均成 1 个，丢掉 99.6% 时间信息。",
         "实测代价：",
         "", "| | 均值池化 | token 级 |", "|---|---|---|",
         "| impact 事件级 F1 | 0.308 | **0.786** |",
         "| machine 事件级 F1 | 0.546 | **0.637** |",
         "| 10 秒推理耗时 | 944ms | **220ms** |",
         "| 真哭 cry 分数 | 0.136 | **0.760** |",
         "", "## 结果", "",
         f"- 留出集 token 准确率：**{acc * 100:.1f}%**",
         f"- macro-F1：**{f1m:.3f}**", "",
         "## 逐类指标（留出集，token 级）", "",
         "| 类别 | 精确率 | 召回率 | F1 | 样本数 |", "|---|---|---|---|---|"]
    for k in present:
        m = rep.get(k)
        if isinstance(m, dict):
            L.append(f"| {CN[k]} | {m['precision']*100:.0f}% | "
                     f"{m['recall']*100:.0f}% | {m['f1-score']*100:.0f}% | "
                     f"{int(m['support'])} |")
    L += ["", "## 混淆矩阵（行=真值，列=预测）", "",
          "| 真值\\预测 | " + " | ".join(CN[k] for k in present) + " |",
          "|---|" + "---|" * len(present)]
    for i, k in enumerate(present):
        L.append(f"| {CN[k]} | " + " | ".join(str(v) for v in cm[i]) + " |")
    L += ["", "## 注意", "",
          "token 级指标只在**本数据集的剪辑**上测（大多是单一事件的短片段），",
          "不能直接和事件级 F1 比较。事件级评测见 `tests/eval_events.py`。"]
    rp = REPORTS_DIR / f"frame_probe_{backbone_kind}.md"
    rp.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[报告] {rp}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="帧级 token 探针")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--extract", action="store_true")
    g.add_argument("--train", action="store_true")
    ap.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"])
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    if args.extract:
        # 优先用可续传版本（每 500 段落盘，中断不白跑）
        return extract_resumable(args.backbone)
    return train(args.backbone, fast=args.fast)


if __name__ == "__main__":
    sys.exit(main())
