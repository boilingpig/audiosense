# -*- coding: utf-8 -*-
"""从 ESC-50 数据集拉取真实音频素材（经 jsDelivr 代理 GitHub，国内可达）。

用法：
    <python> _tools/fetch_esc50.py            # 拉取并写入 data/raw
    <python> _tools/fetch_esc50.py --list     # 只看 ESC-50 有哪些类别

说明：
  * ESC-50（Piczak 2015）共 50 类、每类 40 段 5 秒音频，本项目文档参考文献里已列出；
  * 许可证 CC BY-NC 3.0（非商用），课程项目可引用使用；
  * 拉下来的文件统一重采样为 16kHz 单声道，与项目其余素材一致；
  * 每拉一段都会登记到 data/raw/SOURCES.csv，报告里直接引用这张表。
"""
import argparse
import csv
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import RAW_DIR, SAMPLE_RATE  # noqa: E402

META_URL = "https://cdn.jsdelivr.net/gh/karolpiczak/ESC-50@master/meta/esc50.csv"
AUDIO_URL = "https://cdn.jsdelivr.net/gh/karolpiczak/ESC-50@master/audio/{name}"
SOURCE_CSV = RAW_DIR / "SOURCES.csv"

# (ESC-50 类别, 我们的类别, 取几段, 起始序号, 在 ESC-50 文件列表里从第几个开始)
# offset 用来避免和已下载的重复：第一批已用掉每类的前几个文件。
PLAN = [
    # 第二批：把 cry/impact/machine/noise 都补到 10 段以上
    ("crying_baby", "cry", 4, 7, 5),          # -> cry_07..10
    ("glass_breaking", "impact", 3, 7, 3),    # -> impact_07..09
    ("clapping", "impact", 2, 10, 2),         # -> impact_10..11
    ("engine", "machine", 3, 6, 3),           # -> machine_06..08
    ("vacuum_cleaner", "machine", 2, 9, 2),   # -> machine_09..10
    ("keyboard_typing", "noise", 3, 6, 3),    # -> noise_06..08
    ("rain", "noise", 2, 9, 2),               # -> noise_09..10
]


def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def load_meta():
    text = fetch(META_URL).decode("utf-8", errors="replace")
    rows = list(csv.DictReader(text.splitlines()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="列出 ESC-50 的类别")
    args = ap.parse_args()

    print("[1/3] 读取 ESC-50 元数据……")
    meta = load_meta()
    cats = {}
    for row in meta:
        cats.setdefault(row["category"], []).append(row["filename"])
    print(f"      {len(meta)} 段音频，{len(cats)} 个类别")

    if args.list:
        for c in sorted(cats):
            print(f"    {c:<24} {len(cats[c])} 段")
        return 0

    print("[2/3] 下载音频并重采样到 16kHz……")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    import librosa
    import soundfile as sf

    records = []
    for esc_cat, our_cat, count, start_idx, offset in PLAN:
        files = sorted(cats.get(esc_cat, []))
        if not files:
            print(f"    [跳过] ESC-50 里没有类别 {esc_cat}")
            continue
        picked = files[offset:offset + count]
        if len(picked) < count:
            print(f"    [注意] {esc_cat} 只取到 {len(picked)} 段（可用文件不足）")
        for k, esc_name in enumerate(picked):
            idx = start_idx + k
            out = RAW_DIR / f"{our_cat}_{idx:02d}.wav"
            if out.exists():
                print(f"    [已存在] {out.name}")
                continue
            try:
                raw = fetch(AUDIO_URL.format(name=esc_name))
            except Exception as exc:
                print(f"    [失败] {esc_name}: {exc}")
                continue
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(raw)
            y, sr = librosa.load(str(tmp), sr=SAMPLE_RATE, mono=True)
            sf.write(out, y, SAMPLE_RATE, subtype="PCM_16")
            tmp.unlink(missing_ok=True)
            rms = float(np.sqrt(np.mean(y ** 2)))
            print(f"    [OK] {out.name:<15} <- ESC-50 {esc_cat}/{esc_name}  "
                  f"{len(y)/SAMPLE_RATE:.1f}s  峰值 {np.max(np.abs(y)):.2f}  "
                  f"响度 {20*np.log10(rms+1e-10):.1f} dBFS")
            records.append({
                "file": out.name, "our_class": our_cat, "esc50_category": esc_cat,
                "esc50_file": esc_name,
                "source": "ESC-50 (Piczak 2015, CC BY-NC 3.0) via jsDelivr",
            })
            time.sleep(0.2)     # 别把镜像打太急

    if records:
        exists = SOURCE_CSV.exists()
        with open(SOURCE_CSV, "a", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "our_class", "esc50_category",
                                               "esc50_file", "source"])
            if not exists:
                w.writeheader()
            w.writerows(records)
        print(f"[3/3] 来源清单已追加到 {SOURCE_CSV}（报告里直接引用）")
    else:
        print("[3/3] 没有新文件写入")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
