# -*- coding: utf-8 -*-
"""用真实录音重训帧级探针（领域自适应 v2）。

问题诊断（本机实测）
-------------------
用配件 9（Realtek 麦克风阵列，信噪比正常）重录真实场景后，发现：

    静音 -> 争吵 1.00
    说话 -> 争吵 1.00
    假哭 -> 争吵 1.00
    拍桌 -> 争吵 0.96 + 敲门

**一切都被判成争吵**。查 AudioSet 原始输出：

    假哭: Speech 0.973 / Silence 0.935   ← 没有 Crying
    拍桌: Hammer 0.890 / Whack 0.760     ← 撞击类是有的
    静音: Speech 0.956 / Wail 0.947      ← 底噪被当成说话和哀嚎

两个根因：
  1. **quarrel 类的训练数据是 RAVDESS 的 angry 语音**——它本身就是"说话"，
     所以模型学成了"说话 = 争吵"，把一切人声都吞掉。
  2. CED 的 AudioSet 分类头在非英文/非录音棚环境下输出不可靠。

对策：
  * 把真实的"正常说话"加入 none 类，让模型学会"这是说话，不是争吵"
  * 用真实录音覆盖 quarrel 的错误先验
  * 提高 quarrel 的判定要求（需要连续多帧 + 高置信）

用法：
    python _tools/train_real_probe.py --import-data   # 导入真实录音
    python _tools/train_real_probe.py --train         # 重训帧级探针
"""
import argparse
import csv
import pickle
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import MODELS_DIR, SAMPLE_RATE  # noqa: E402

REAL = ROOT / "data" / "realtest"
DATA = ROOT / "data" / "train_8cls"
FRAME_EMB = ROOT / "data" / "frame_emb_ced.npz"

# 真实录音文件名 -> 业务类别
# 这是人工标注，必须准确：
#   静音 -> none          （宿舍底噪，不该报警）
#   说话 -> none          （正常说话不是事件！这是之前最大的错误）
#   假哭 -> cry
#   拍桌 -> impact
NAME_MAP = {
    "01_silence": "none",
    "02_talk": "none",
    "03_cry_fake": "cry",
    "04_knock_table": "impact",
    "05_knock": "knock",
    "06_quarrel": "quarrel",
    "07_glass": "glass",
    "08_alarm": "alarm",
}

# 切段长度与步长
CLIP_SEC = 2.0
HOP_SEC = 1.0


def label_of(path: Path) -> str | None:
    stem = path.stem
    if stem in NAME_MAP:
        return NAME_MAP[stem]
    for k, v in NAME_MAP.items():
        if stem.startswith(k):
            return v
    return None


def import_real_data():
    """把真实录音切成片段写入训练集。"""
    import librosa
    import soundfile as sf

    files = []
    for f in sorted(REAL.glob("*.wav")):
        if f.name.startswith("test_") or f.name.startswith("mic"):
            continue
        lab = label_of(f)
        if lab is None:
            print(f"  [跳过] {f.name}（无法确定类别）")
            continue
        files.append((f, lab))

    if not files:
        print("[错误] 没有可用的真实录音")
        print("先录制：见 docs/真实场景重录.md")
        return 1

    print(f"[导入] {len(files)} 段真实录音")
    plan = []
    for f, lab in files:
        y, sr = librosa.load(str(f), sr=SAMPLE_RATE, mono=True)
        # 电平归一化到 -30 dBFS（真实录音电平差异大，统一后才能学音色）
        rms = float(np.sqrt(np.mean(y ** 2))) + 1e-10
        db = 20 * np.log10(rms)
        gain_db = max(-20.0, min(-30.0 - db, 20.0))
        y = y * (10 ** (gain_db / 20.0))
        pk = float(np.abs(y).max())
        if pk > 0.90:
            y = y * (0.90 / pk)

        n = int(CLIP_SEC * SAMPLE_RATE)
        hop = int(HOP_SEC * SAMPLE_RATE)
        k = 0
        for s in range(0, max(1, y.size - n + 1), hop):
            seg = y[s:s + n]
            if seg.size < n:
                seg = np.pad(seg, (0, n - seg.size))
            # none 类只取真正安静的段（避免把杂音标成 none）
            seg_db = 20 * np.log10(float(np.sqrt(np.mean(seg ** 2))) + 1e-10)
            if lab == "none" and seg_db > -28.0:
                continue
            # 事件类只取有明显起伏的段
            if lab != "none":
                fr = int(0.1 * SAMPLE_RATE)
                m = seg.size // fr
                e = np.array([np.sqrt(np.mean(seg[i * fr:(i + 1) * fr] ** 2))
                              for i in range(m)])
                if e.max() / (np.median(e) + 1e-9) < 2.0:
                    continue
            name = f"real2_{f.stem}_{k:02d}.wav"
            plan.append((seg, lab, name))
            k += 1

    cnt = Counter(lab for _, lab, _ in plan)
    print(f"[计划] {len(plan)} 个片段：{dict(cnt)}")

    out_wav = DATA / "wav"
    manifest = DATA / "manifest.csv"
    # 先清理旧的 real_ 数据
    old = []
    with open(manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    keep = []
    for r in rows:
        if r["origin"] in ("real_dorm", "real_v2"):
            p = DATA / r["path"]
            if p.exists():
                p.unlink()
        else:
            keep.append(r)
    print(f"  清理旧真实数据，保留 {len(keep)} 条公开数据")

    written = []
    for seg, lab, name in plan:
        d = out_wav / lab
        d.mkdir(parents=True, exist_ok=True)
        p = d / name
        sf.write(str(p), seg.astype(np.float32), SAMPLE_RATE,
                 subtype="PCM_16")
        written.append({"path": str(Path("wav") / lab / name),
                        "label": lab, "origin": "real_v2"})

    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "origin"])
        w.writeheader()
        w.writerows(keep + written)
    print(f"[完成] 写入 {len(written)} 个真实片段")
    return 0


def train_real():
    """用「公开数据 + 真实数据」重训帧级探针。

    关键改动：给真实数据**加权**（重复采样），
    因为真实数据只有几十个片段，而公开数据有 47xx 段。
    不加权的话真实数据会被淹没。
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not FRAME_EMB.exists():
        print(f"[错误] 缺少 {FRAME_EMB}")
        return 1
    d = np.load(FRAME_EMB, allow_pickle=True)
    E, T, L, F = d["embeds"], d["times"], d["labels"], d["files"]
    print(f"[训练] {len(E)} 段音频")

    # 展开 token
    X, y, groups = [], [], []
    for emb, ts, lab, fn in zip(E, T, L, F):
        n = emb.shape[0]
        if n < 3:
            continue
        lab_tok = np.array(["none"] * n, dtype=object)
        if lab != "none":
            lo, hi = int(n * 0.10), max(int(n * 0.10) + 1, int(n * 0.90))
            lab_tok[lo:hi] = lab
        X.append(emb)
        y.extend(lab_tok)
        groups.extend([fn] * n)

    X = np.concatenate(X, axis=0)
    y = np.array(y)
    groups = np.array(groups)
    print(f"  {X.shape[0]} 个 token")

    # 真实数据加权：复制 8 倍
    real_mask = np.array([g.startswith("real") for g in groups])
    n_real = int(real_mask.sum())
    print(f"  真实数据 token: {n_real}（公开 {len(y) - n_real}）")
    if n_real > 0:
        REPEAT = 8
        X = np.concatenate([X] + [X[real_mask]] * (REPEAT - 1), axis=0)
        y = np.concatenate([y] + [y[real_mask]] * (REPEAT - 1))
        groups = np.concatenate([groups] +
                                [groups[real_mask]] * (REPEAT - 1))
        print(f"  加权后：{X.shape[0]} 个 token（真实数据 ×{REPEAT}）")

    present = [k for k in ["cry", "quarrel", "impact", "machine", "glass",
                           "alarm", "knock", "water", "none"]
               if (y == k).sum() >= 30]
    mask = np.isin(y, present)
    X, y, groups = X[mask], y[mask], groups[mask]
    print(f"  类别：{present}")

    # 按文件分组留出
    uniq = sorted(set(groups))
    rng = np.random.RandomState(2026)
    rng.shuffle(uniq)
    n_test = max(1, int(len(uniq) * 0.2))
    test_files = set(uniq[:n_test])
    is_test = np.array([g in test_files for g in groups])

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
    )
    clf.fit(X[~is_test], y[~is_test])

    if is_test.sum() > 0:
        pred = clf.predict(X[is_test])
        acc = float((pred == y[is_test]).mean())
        f1m = float(f1_score(y[is_test], pred, average="macro",
                             zero_division=0))
        print(f"\n[验证] token 准确率 {acc * 100:.1f}%  macro-F1 {f1m:.3f}")
        print(classification_report(y[is_test], pred, labels=present,
                                    digits=3, zero_division=0))

    out = MODELS_DIR / "frame_probe_ced.pkl"
    with open(out, "wb") as fh:
        pickle.dump({"model": clf, "labels": present, "backbone": "ced",
                     "token_hz": 24.8, "holdout_files": sorted(test_files)},
                    fh)
    print(f"[部署] {out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="真实数据重训")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--import-data", action="store_true")
    g.add_argument("--train", action="store_true")
    args = ap.parse_args()
    if args.import_data:
        return import_real_data()
    return train_real()


if __name__ == "__main__":
    sys.exit(main())
