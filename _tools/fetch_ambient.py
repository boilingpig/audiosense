# -*- coding: utf-8 -*-
"""导入真实环境噪声数据集，扩充 `none`（无事件）类。

为什么这一步对"分辨杂音"最关键
------------------------------
用户反馈"根本无法分辨杂音"。实测误报率只有 5%，但**实际感受差**，
根因是**域偏移**：

    训练用的 none 类来自 DESED/ESC-50 —— 别人的厨房、别人的办公室。
    你房间的空调声、电脑风扇声、楼道声，模型从没见过。
    没见过的东西，模型只能往"最像的已知类别"上靠 —— 于是乱报。

这是环境声识别最典型的失败模式。解法不是换大模型，而是
**让 none 类覆盖足够多的真实环境噪声**。

本脚本导入两个来源：
  1. `Myrtle/CAIMAN-ASR-BackgroundNoise`（HuggingFace）
     578×2 条真实长音频，专为背景噪声场景录制
  2. 用户自己录的 `data/raw/noise_ambient_*.wav`（由 record_ambient.py 生成）

用法：
    python _tools/fetch_ambient.py            # 下载并解包
    python _tools/fetch_ambient.py --limit 100  # 只用前 100 条（快速试跑）
    python _tools/fetch_ambient.py --check    # 只看现状
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import RAW_DIR, SAMPLE_RATE  # noqa: E402

SRC_DIR = ROOT / "data" / "_ambient"
OUT_DIR = ROOT / "data" / "ambient"
TARGET_SR = SAMPLE_RATE
# 每条切成 5 秒片段（与训练时的长音频处理一致）
CLIP_SEC = 5.0


def _read(blob: bytes):
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def _to_16k(y, sr):
    if sr == TARGET_SR:
        return y.astype(np.float32)
    import librosa
    return librosa.resample(y.astype(np.float32), orig_sr=sr,
                            target_sr=TARGET_SR)


def _normalize_level(y, target_db=-35.0, max_gain=20.0):
    """把电平归一化到目标值。

    真实噪声数据集的录音设备、距离、增益各不相同，
    直接混用会让模型学到"电平"而不是"声音类型"。
    """
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-10
    db = 20 * np.log10(rms)
    gain_db = min(target_db - db, max_gain)
    y2 = y * (10 ** (gain_db / 20.0))
    peak = float(np.abs(y2).max()) if y2.size else 0.0
    if peak > 0.90:
        y2 = y2 * (0.90 / peak)
    return y2.astype(np.float32)


def unpack(limit: int = 0):
    import pyarrow.parquet as pq
    import soundfile as sf

    files = sorted(SRC_DIR.glob("*.parquet"))
    if not files:
        print(f"[错误] 找不到 {SRC_DIR}/*.parquet")
        print("先下载：见 docs/环境噪声扩充.md")
        return 1

    out_dir = OUT_DIR / "wav"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_clip = 0
    for pf in files:
        t = pq.read_table(pf, columns=["audio"])
        rows = t.to_pylist()
        print(f"[读] {pf.name}  {len(rows)} 条")
        for i, r in enumerate(rows):
            if limit and n_clip >= limit:
                break
            blob = (r.get("audio") or {}).get("bytes")
            if not blob:
                continue
            try:
                y, sr = _read(blob)
            except Exception:
                continue
            if y.size < TARGET_SR // 2:
                continue
            y = _to_16k(y, sr)
            y = _normalize_level(y)

            # 切成 5 秒片段
            n = int(CLIP_SEC * TARGET_SR)
            if y.size < n:
                y = np.pad(y, (0, n - y.size))
            for k in range(0, y.size - n + 1, n):
                seg = y[k:k + n]
                if float(np.sqrt(np.mean(seg ** 2))) < 1e-4:
                    continue        # 全静音片段丢掉
                name = f"amb_{pf.stem[-6:]}_{i:04d}_{k // n:02d}.wav"
                sf.write(str(out_dir / name), seg, TARGET_SR,
                         subtype="PCM_16")
                n_clip += 1
                n_written += 1
            if (i + 1) % 100 == 0:
                print(f"    {i + 1}/{len(rows)}  已切 {n_clip} 段", flush=True)
        if limit and n_clip >= limit:
            break

    print(f"\n[完成] 生成 {n_written} 个 5 秒噪声片段 -> {out_dir}")
    return 0


def collect_user_records():
    """把用户自己录的底噪也登记进来（它们的价值最高）。"""
    raw = sorted(RAW_DIR.glob("noise_ambient_*.wav"))
    raw = [f for f in raw if not f.name.endswith(".orig.wav")]
    if raw:
        print(f"[用户录音] 发现 {len(raw)} 个环境底噪文件（价值最高，务必保留）")
        for f in raw:
            print(f"    {f.name}")
    else:
        print("[提示] 还没有自己录的底噪。建议运行：")
        print("    python _tools\\record_ambient.py --seconds 30")
    return raw


def check():
    import soundfile as sf

    print("=== 环境噪声数据现状 ===")
    user = [f for f in RAW_DIR.glob("noise_ambient_*.wav")
            if not f.name.endswith(".orig.wav")]
    print(f"  用户自录底噪：{len(user)} 个")
    for f in user:
        info = sf.info(str(f))
        print(f"    {f.name}  {info.duration:.1f}s")

    amt = sorted((OUT_DIR / "wav").glob("*.wav")) if (OUT_DIR / "wav").exists() else []
    print(f"  公开环境噪声：{len(amt)} 个 5 秒片段")
    if amt:
        total = sum(sf.info(str(f)).duration for f in amt[:500])
        print(f"    （前 {min(len(amt), 500)} 个共 {total / 60:.1f} 分钟）")
    return 0


def main():
    ap = argparse.ArgumentParser(description="扩充环境噪声负样本")
    ap.add_argument("--limit", type=int, default=0,
                    help="最多生成多少个 5 秒片段（0=全部）")
    ap.add_argument("--check", action="store_true", help="只看现状")
    args = ap.parse_args()

    if args.check:
        return check()

    collect_user_records()
    print()
    rc = unpack(args.limit)
    print()
    check()
    print("\n下一步：把这些噪声并入训练集")
    print("  python _tools\\build_dataset.py")
    print("  python _tools\\augment_train.py --factor 3")
    print("  python _tools\\train_8cls.py --extract --backbone ced")
    print("  python _tools\\train_8cls.py --train   --backbone ced")
    return rc


if __name__ == "__main__":
    sys.exit(main())
