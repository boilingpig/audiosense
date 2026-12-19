# -*- coding: utf-8 -*-
"""从 ESC-50（HuggingFace parquet 版）解包出本项目所需的音频与标签。

为什么用 ESC-50 补数据
----------------------
核心出发点是：DESED 只有 10 类，覆盖不到我们需要的哭泣/玻璃/敲门。
ESC-50 有 50 类、每类 40 条 5 秒音频，其中直接命中本项目的 6 类：

    我们的类       ESC-50 原始类                       可用条数
    ----------    --------------------------------    ---------
    cry           crying_baby                         40
    glass         glass_breaking                      40
    knock         door_wood_knock                     40
    alarm         siren, clock_alarm                 40 + 40
    water         pouring_water, water_drops         40 + 40
    machine       vacuum_cleaner, engine, washing_machine  40×3

再加上 DESED 已有的 impact / machine / alarm / water，
就能把探针从 3 类扩到 5 类（impact / machine / alarm / water / cry），
其中 cry 是**第一次**有真实数据。

用法：
    python _tools/fetch_esc50.py                # 解包到 data/esc50/
    python _tools/fetch_esc50.py --limit 20     # 每类只取 20 条（快速试跑）

产物：
    data/esc50/wav/<category>/<原文件名>.wav
    data/esc50/manifest.csv     # filename,category,our_class,duration
"""
import argparse
import csv
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "_esc50"
OUT_DIR = ROOT / "data" / "esc50"
TARGET_SR = 16000

# ESC-50 原始类别 -> 本项目的业务类别。
# 只做语义上成立的映射，牵强的宁可不做（脏标签比没数据更糟）。
#
# ⚠️ 关于负样本（none）的一个重要教训（v3 调参时实测发现）：
# ▸ 最初把 ESC-50 剩下 31 类全塞进 none，结果误报率高达 211 次/小时。
#   查下去发现「none」里混进了大量**和目标事件高度相似**的声音：
#       church_bells / clock_alarm  → 听起来像警报
#       clock_tick / keyboard_typing → 听起来像机器异响
#       rain / sea_waves / drinking_sipping → 听起来像水声
#   让它们当"无事件"，等于要求模型在"像警报但其实是钟声"上既要学会
#   不报、又要对真警报报——这对一个逻辑回归探针是不可能的。
#   这类样本的正确处理是**排除**，而不是标成 none：
#   它们既不是我们要报的事件，也不代表"环境里什么都没有"。
# ▸ 真正的负样本应该是「明确与四类事件无关」的：说话、动物、脚步、
#   键盘、呼吸、咳嗽等。这些留着才能有效抑制误报。
EXCLUDED = {
    # 与 alarm 混淆
    "church_bells", "clock_tick",
    # 与 machine 混淆（钟表声、键盘声在 1 秒窗里很像机械运转）
    "keyboard_typing", "mouse_click",
    # 与 water 混淆
    "rain", "sea_waves", "drinking_sipping", "toilet_flush",
    # 与 machine 混淆（引擎/锯子已经是 machine 正样本，这些是相近但未采用）
    "hand_saw",
    # 与 impact 混淆（这些本身就是撞击类，只是我们没纳入正样本）
    "can_opening", "car_horn", "fireworks",
}

ESC50_TO_EVENT = {
    "crying_baby": "cry",
    "glass_breaking": "glass",
    "door_wood_knock": "knock",
    "siren": "alarm",
    "clock_alarm": "alarm",
    "pouring_water": "water",
    "water_drops": "water",
    "vacuum_cleaner": "machine",
    "engine": "machine",
    "washing_machine": "machine",
    "chainsaw": "machine",
    "clapping": "impact",
    # ---- 以下作为 none（负样本）：明确与四类事件无关的日常声 ----
    "breathing": "none",
    "brushing_teeth": "none",
    "cat": "none",
    "chirping_birds": "none",
    "coughing": "none",
    "cow": "none",
    "crackling_fire": "none",
    "crickets": "none",
    "crow": "none",
    "dog": "none",
    "footsteps": "none",
    "frog": "none",
    "hen": "none",
    "insects": "none",
    "laughing": "none",
    "pig": "none",
    "rooster": "none",
    "sheep": "none",
    "sneezing": "none",
    "snoring": "none",
    "thunderstorm": "none",
    "wind": "none",
    "door_wood_creaks": "none",
}


def parquet_files():
    files = sorted(SRC_DIR.glob("*.parquet"))
    if not files:
        raise SystemExit(
            f"[错误] 找不到 {SRC_DIR}/*.parquet\n"
            f"  先下载：见 docs/数据扩充.md")
    return files


def unpack(limit: int = 0):
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    wav_root = OUT_DIR / "wav"
    wav_root.mkdir(parents=True, exist_ok=True)

    rows = []
    kept = Counter()
    skipped = Counter()

    for pf in parquet_files():
        t = pq.read_table(pf, columns=["filename", "category", "audio"])
        print(f"[读] {pf.name}  {t.num_rows} 行")
        for r in t.to_pylist():
            cat = r["category"]
            our = ESC50_TO_EVENT.get(cat)
            if our is None:
                skipped[cat] += 1
                continue
            if limit and kept[our] >= limit:
                continue
            blob = (r.get("audio") or {}).get("bytes")
            if not blob:
                continue
            try:
                y, sr = sf.read(io.BytesIO(blob), dtype="float32",
                                always_2d=False)
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != TARGET_SR:
                    import librosa
                    y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
            except Exception as exc:
                print(f"  [跳过] {r['filename']}: {exc}")
                continue

            out_dir = wav_root / our
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / r["filename"]
            if not out_path.exists():
                sf.write(str(out_path), y.astype(np.float32), TARGET_SR,
                         subtype="PCM_16")
            rows.append({
                "filename": r["filename"],
                "category": cat,
                "our_class": our,
                "duration": round(len(y) / TARGET_SR, 2),
            })
            kept[our] += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["filename", "category",
                                           "our_class", "duration"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n[完成] 解包 {len(rows)} 条 -> {wav_root}")
    print(f"[清单] {OUT_DIR / 'manifest.csv'}")
    print("\n按业务类别统计：")
    for k, v in kept.most_common():
        print(f"    {k:10} {v:5} 条")
    if skipped:
        print(f"\n未纳入的 ESC-50 类别（{len(skipped)} 个，共 {sum(skipped.values())} 条）："
              f"{', '.join(sorted(skipped)[:12])}…")
    return 0


def main():
    ap = argparse.ArgumentParser(description="解包 ESC-50 到项目格式")
    ap.add_argument("--limit", type=int, default=0,
                    help="每个业务类别最多取多少条（0=全部）")
    args = ap.parse_args()
    return unpack(args.limit)


if __name__ == "__main__":
    sys.exit(main())
