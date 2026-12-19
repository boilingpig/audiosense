"""
阶段 1 第 3 步：滑窗切片（把长录音切成模型的"口粮"）

用法：
    python src/slice_windows.py                        # 处理 data/raw 下所有文件
    python src/slice_windows.py --win 1.0 --hop 0.5    # 1秒窗、0.5秒步长（默认）
    python src/slice_windows.py --keep-silence         # 保留静音窗（默认丢弃）

输出：
    data/processed/<类别>/<原文件名>_w0001.wav
    data/processed/index.csv   ← 数据集清单，报告表格直接用这个
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (CLASSES, HOP_SEC, PROCESSED_DIR, RAW_DIR,  # noqa: E402
                    SAMPLE_RATE, SILENCE_DBFS, WIN_SEC)


def label_of(path: Path) -> str:
    """从文件名前缀判断类别：cry_01.wav -> cry"""
    key = path.stem.split("_")[0]
    return key if key in CLASSES else "unknown"


def slice_file(path: Path, win: float, hop: float, keep_silence: bool):
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    n_win = int(win * sr)
    n_hop = int(hop * sr)
    label = label_of(path)
    outdir = PROCESSED_DIR / label
    outdir.mkdir(parents=True, exist_ok=True)

    rows, kept, dropped = [], 0, 0
    idx = 0
    for start in range(0, max(0, len(y) - n_win + 1), n_hop):
        seg = y[start:start + n_win]
        rms = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
        dbfs = 20 * np.log10(rms + 1e-10)
        if dbfs < SILENCE_DBFS and not keep_silence:
            dropped += 1
            continue
        idx += 1
        out = outdir / f"{path.stem}_w{idx:04d}.wav"
        sf.write(out, seg, sr, subtype="PCM_16")
        rows.append({
            "slice": str(out.relative_to(PROCESSED_DIR.parent)),
            "label": label,
            "source": path.name,
            "start_s": round(start / sr, 3),
            "end_s": round((start + n_win) / sr, 3),
            "rms_dbfs": round(dbfs, 2),
        })
        kept += 1
    return rows, kept, dropped


def main():
    p = argparse.ArgumentParser(description="阶段1：滑窗切片")
    p.add_argument("--raw", default=str(RAW_DIR), help="原始音频目录")
    p.add_argument("--win", type=float, default=WIN_SEC, help="窗口长度(秒)")
    p.add_argument("--hop", type=float, default=HOP_SEC, help="窗口步长(秒)")
    p.add_argument("--keep-silence", action="store_true", help="保留静音窗口")
    args = p.parse_args()

    raw = Path(args.raw)
    files = sorted(raw.rglob("*.wav"))
    if not files:
        print(f"[错误] {raw} 里没有 wav 文件，先跑 src/record.py 录素材")
        return 1

    print(f"窗口 {args.win}s / 步长 {args.hop}s / 采样率 {SAMPLE_RATE}Hz")
    all_rows, total_kept, total_dropped = [], 0, 0
    per_label = {}
    for f in files:
        rows, kept, dropped = slice_file(f, args.win, args.hop, args.keep_silence)
        total_kept += kept
        total_dropped += dropped
        per_label.setdefault(rows[0]["label"] if rows else label_of(f), []).append(kept)
        print(f"  {f.name:<28} 保留 {kept:>3} 窗  丢弃静音 {dropped:>3} 窗")
        all_rows.extend(rows)

    index = PROCESSED_DIR / "index.csv"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(index, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["slice", "label", "source",
                                                "start_s", "end_s", "rms_dbfs"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n共保留 {total_kept} 个窗口，丢弃静音 {total_dropped} 个")
    print("各类别窗口数：")
    for key, cn in CLASSES.items():
        n = sum(1 for r in all_rows if r["label"] == key)
        print(f"  {key:<9}({cn}) {n:>4}")
    print(f"\n清单已写入：{index}")
    print("下一步：阶段2 用这批切片喂预训练模型。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
