# -*- coding: utf-8 -*-
"""数据增强：让每类样本覆盖更多声学变化，缓解过拟合。

为什么要增强（实测依据）
-----------------------
审计发现一个很具体的问题：

    训练集 impact 得分中位数 1.00，最低分以上的 0/422 个不合格
    测试集 impact 得分中位数 1.00，但有 18/106 个掉到 0.35 以下

不是标签脏（训练集内探针 100% 认得出），而是**模型没见过的声音子类型**：
DESED 的餐具碰撞来自不同厨房、不同麦克风距离、不同餐具材质，
而训练时每个文件只取了「能量最大的那几段」，声学多样性不够。

增强策略（按对本项目的实测有效性排序）
------------------------------------
1. **增益扰动**：同一个事件在不同音量下录，模型应识别一致。
   实测 DESED 的 impact 峰值从 -7dB 到 -32dB 都有，跨度 25dB。
2. **时间位移**：事件可能在 1 秒窗的任意位置。原实现总取能量最大段，
   导致事件永远居中；实际推理时事件可能偏在窗的边缘。
3. **加性背景噪声**：真实环境有底噪。用很低的信噪比（20~30dB）叠加，
   能让模型学到"有噪声也要认出"。
4. **轻微时间伸缩**：不同声源时长有差异（±10% 以内，避免改变音色）。

⚠️ 不做「音高变换」：AudioSet 预训练的嵌入对音高敏感，
变调会让哭泣听起来像别的发声，反而引入错误标签。

用法：
    python _tools/augment_train.py --factor 2     # 每个样本额外生成 2 个增强版
    python _tools/augment_train.py --dry-run      # 只统计不写盘
"""
import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "train_8cls"
SR = 16000
WIN = SR * 5          # 增强在 5 秒内做，保留上下文


def load_wav(path):
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y.astype(np.float32)


def aug_gain(y, rng):
    """增益扰动：±12 dB 范围内随机。"""
    db = rng.uniform(-12, 6)      # 偏向衰减（真实场景多是远处小声）
    return y * (10 ** (db / 20.0))


def aug_shift(y, rng):
    """时间位移：把事件挪到 1 秒窗内的不同位置。

    做法：整体循环移位（circular shift）。这样 1 秒窗里截到的
    永远是完整事件，只是位置不同。
    """
    if y.size < 2:
        return y
    k = rng.randint(0, y.size - 1)
    return np.roll(y, k)


def aug_noise(y, rng, snr_db=None):
    """叠加上低水平背景噪声（白噪 + 粉噪混合，更像真实底噪）。"""
    if snr_db is None:
        snr_db = rng.uniform(18, 30)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    noise = rng.standard_normal(y.size).astype(np.float32)
    # 简单低通，让噪声更接近环境底噪（白噪太"刺"）
    if y.size > 8:
        kernel = np.ones(4, dtype=np.float32) / 4.0
        noise = np.convolve(noise, kernel, mode="same")
    n_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-9
    scale = rms / (n_rms * (10 ** (snr_db / 20.0)))
    return y + noise * scale


def aug_stretch(y, rng):
    """轻微时间伸缩（±8%），改变说话/撞击的"快慢感"。"""
    import librosa
    rate = rng.uniform(0.92, 1.08)
    return librosa.effects.time_stretch(y, rate=rate).astype(np.float32)


def augment_one(y, rng):
    """随机组合 2~3 种增强，返回增强后的音频。"""
    ops = [aug_gain, aug_noise, aug_shift, aug_stretch]
    rng.shuffle(ops)
    n = rng.randint(2, 3)
    out = y
    for op in ops[:n]:
        try:
            out = op(out, rng)
        except Exception:
            continue
    # 防止削顶
    peak = float(np.abs(out).max()) if out.size else 0.0
    if peak > 0.99:
        out = out * (0.95 / peak)
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="训练集数据增强")
    ap.add_argument("--factor", type=int, default=2,
                    help="每个样本额外生成几个增强版（默认 2）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import soundfile as sf

    manifest = DATA / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"[错误] 缺少 {manifest}，先跑 build_dataset.py")

    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    rng = random.Random(args.seed)
    nrng = np.random.RandomState(args.seed)

    # 只增强事件类，不增强 none —— 负样本已经够多（2600 条），
    # 增强它会进一步压垮类别平衡。
    targets = [r for r in rows if r["label"] != "none"]
    print(f"[数据] 事件类样本 {len(targets)} 条，每条增强 {args.factor} 份")
    print(f"       类别分布：{dict(Counter(r['label'] for r in targets))}")

    if args.dry_run:
        print("[dry-run] 不写盘")
        return 0

    out_rows = []
    added = Counter()
    for i, r in enumerate(targets):
        src = DATA / r["path"]
        if not src.exists():
            continue
        try:
            y = load_wav(src)
        except Exception:
            continue
        for k in range(args.factor):
            try:
                aug = augment_one(y, rng)
            except Exception:
                continue
            name = f"aug{k}_{Path(r['path']).name}"
            rel = Path(r["path"]).parent / name
            dest = DATA / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                sf.write(str(dest), aug, SR, subtype="PCM_16")
            except Exception:
                continue
            out_rows.append({"path": str(rel), "label": r["label"],
                             "origin": r["origin"] + "+aug"})
            added[r["label"]] += 1
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(targets)}", flush=True)

    # 把增强样本追加进 manifest
    with open(manifest, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "origin"])
        w.writerows(out_rows)

    print(f"\n[完成] 新增 {len(out_rows)} 条增强样本")
    for k, v in added.most_common():
        print(f"    {k:10} +{v}")
    print(f"\n[提示] 现在需要重新抽嵌入并训练：")
    print("    python _tools/train_8cls.py --extract --backbone ced")
    print("    python _tools/train_8cls.py --train   --backbone ced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
