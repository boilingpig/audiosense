# -*- coding: utf-8 -*-
"""环境底噪的增益归一化与质量检查。

为什么需要这个
--------------
实测本机麦克风录到的环境底噪：峰值 0.018、平均 -58 dBFS。
这是"正常的低电平"——笔记本内置麦克风本来就拾音弱，加上室内安静。

但这对训练有两个问题：
  1. **电平分布与训练数据差太远**：ESC-50/DESED 的 `none` 样本
     平均电平在 -25 ~ -40 dBFS，而这里是 -58 dBFS。
     直接混入会让模型学到"特别安静的才算 none"。
  2. **信噪比不可控**：太安静等于几乎没有信息，50 个窗都长得一样。

修法：把底噪归一到目标电平（默认 -35 dBFS），
这样它代表的是"典型室内环境"而不是"这台笔记本麦克风有多弱"。

用法：
    python _tools/prep_ambient.py                       # 处理 data/raw/noise_ambient_*.wav
    python _tools/prep_ambient.py --target-db -35       # 指定目标电平
    python _tools/prep_ambient.py --check               # 只检查不处理
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import RAW_DIR, SAMPLE_RATE  # noqa: E402

# 目标平均电平：让录制的底噪落在训练数据的典型范围里
TARGET_DBFS = -35.0
# 增益上限（+24dB）。超过说明录音确实有问题，不该靠放大硬救。
MAX_GAIN_DB = 24.0
# 削顶保护：归一化后峰值不得超过此值
PEAK_LIMIT = 0.90


def analyze(y, sr):
    """返回电平统计。"""
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    peak = float(np.abs(y).max()) if y.size else 0.0
    return {
        "duration": len(y) / sr,
        "rms": rms,
        "rms_db": 20 * np.log10(rms + 1e-10),
        "peak": peak,
        "peak_db": 20 * np.log10(peak + 1e-10),
        "clipped": float(np.mean(np.abs(y) >= 0.995)) if y.size else 0.0,
    }


def process(path: Path, target_db: float, dry_run: bool):
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    st = analyze(y, sr)
    print(f"\n[{path.name}]")
    print(f"  时长 {st['duration']:.1f}s  平均 {st['rms_db']:.1f} dBFS  "
          f"峰值 {st['peak_db']:.1f} dBFS  削顶 {st['clipped'] * 100:.1f}%")

    # 质量判定
    problems = []
    if st["duration"] < 5:
        problems.append("时长过短（<5秒），样本量不足")
    if st["peak"] < 0.002:
        problems.append("几乎没有信号，检查麦克风权限/静音")
    if st["clipped"] > 0.001:
        problems.append(f"有 {st['clipped'] * 100:.1f}% 的样本削顶，建议重录")
    # 关键：底噪应该是"平稳"的，如果有明显起伏说明录到了别的声音
    frame = int(0.5 * sr)
    n = len(y) // frame
    if n >= 4:
        rms_per_frame = np.array([
            float(np.sqrt(np.mean(y[i * frame:(i + 1) * frame] ** 2)))
            for i in range(n)
        ])
        db_per_frame = 20 * np.log10(rms_per_frame + 1e-10)
        spread = float(np.percentile(db_per_frame, 95) -
                       np.percentile(db_per_frame, 5))
        print(f"  帧间电平波动 {spread:.1f} dB", end="")
        if spread > 15:
            problems.append(
                f"电平波动 {spread:.1f} dB 过大——多半录到了说话/敲击声，"
                f"建议重录纯底噪")
            print("  ← 偏大")
        else:
            print("  ← 平稳，适合当底噪")

    if problems:
        print("  [问题]")
        for p in problems:
            print(f"    - {p}")

    # 增益归一化
    gain_db = target_db - st["rms_db"]
    gain_db = min(gain_db, MAX_GAIN_DB)
    gain = 10 ** (gain_db / 20.0)
    y2 = y * gain
    peak2 = float(np.abs(y2).max()) if y2.size else 0.0
    if peak2 > PEAK_LIMIT:
        y2 = y2 * (PEAK_LIMIT / peak2)
        gain_db -= 20 * np.log10(peak2 / PEAK_LIMIT)
    st2 = analyze(y2, sr)
    print(f"  → 增益 {gain_db:+.1f} dB，归一化后平均 "
          f"{st2['rms_db']:.1f} dBFS、峰值 {st2['peak_db']:.1f} dBFS")

    if dry_run:
        print("  [dry-run] 不写盘")
        return st2

    # 备份原文件，写入归一化版本（保持同名，方便 build_dataset 直接吃）
    if not path.with_suffix(".orig.wav").exists():
        import shutil
        shutil.copy2(path, path.with_suffix(".orig.wav"))
        print(f"  [备份] 原始文件 -> {path.with_suffix('.orig.wav').name}")
    sf.write(str(path), y2, sr, subtype="PCM_16")
    print(f"  [完成] 已写回 {path.name}")
    return st2


def main():
    ap = argparse.ArgumentParser(description="环境底噪归一化")
    ap.add_argument("--target-db", type=float, default=TARGET_DBFS,
                    help="目标平均电平（dBFS）")
    ap.add_argument("--check", action="store_true", help="只检查不写盘")
    ap.add_argument("--dir", default=str(RAW_DIR), help="素材目录")
    args = ap.parse_args()

    d = Path(args.dir)
    files = sorted(d.glob("noise_ambient_*.wav"))
    # 排除我们自己生成的备份
    files = [f for f in files if not f.name.endswith(".orig.wav")]
    if not files:
        print(f"[错误] {d} 下没有 noise_ambient_*.wav")
        print("先录制：python _tools/record_ambient.py --seconds 30")
        return 1

    print(f"[处理] {len(files)} 个环境底噪文件，目标电平 {args.target_db} dBFS")
    ok = 0
    for f in files:
        try:
            process(f, args.target_db, args.check)
            ok += 1
        except Exception as exc:
            print(f"  [失败] {f.name}: {exc}")
    print(f"\n[汇总] 处理 {ok}/{len(files)} 个")
    print("\n下一步：把这些底噪并入训练集并重训")
    print("  python _tools\\build_dataset.py")
    print("  python _tools\\augment_train.py --factor 3")
    print("  python _tools\\train_8cls.py --extract --backbone ced")
    print("  python _tools\\train_8cls.py --train   --backbone ced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
