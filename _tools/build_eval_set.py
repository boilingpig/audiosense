# -*- coding: utf-8 -*-
"""构建扩大的评测集：从 FSD50K 按标签批量抓取，存到 data/eval/（不进 data/raw）。

用法：
    python _tools/build_eval_set.py                # 按 QUOTAS 抓取（可重复运行，断点续传）
    python _tools/build_eval_set.py --dry-run      # 只统计候选数量，不下载
    python _tools/build_eval_set.py --limit 30     # 每类只抓 30 段（先试水）

设计说明：
  * 输出目录与项目集 data/raw 分开，便于"公开数据训练 / 自录数据测试"的划分；
  * 文件命名 <类别>_<序号>.wav，直接用 tests/evaluate.py --dir data/eval 评测；
  * 自动跳过已存在文件、跳过短于 1.2 秒的片段（不足以切一个 1 秒窗）；
  * 清单写到 data/eval/MANIFEST.csv，记录每个文件的原始出处。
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
from config import SAMPLE_RATE  # noqa: E402

BASE = "https://hf-mirror.com/datasets/Fhrozen/FSD50k/resolve/main"
META_DIR = ROOT / "data" / "_fsd"
DEV_CSV = META_DIR / "dev.csv"
OUT_DIR = ROOT / "data" / "eval"
MANIFEST = OUT_DIR / "MANIFEST.csv"
UA = {"User-Agent": "Mozilla/5.0"}
MIN_SECONDS = 1.2

# (我们的类别, [(FSD50K 标签, 段数), ...])
QUOTAS = [
    ("cry",     [("Crying_and_sobbing", 100)]),
    ("quarrel", [("Shout", 120), ("Screaming", 80)]),
    ("impact",  [("Glass", 90), ("Shatter", 60), ("Clapping", 50)]),
    ("machine", [("Engine", 150), ("Mechanical_fan", 50)]),
    ("noise",   [("Speech", 150)]),
]


def fetch(url, timeout=90, retries=3):
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            if attempt == retries:
                raise
            time.sleep(2 + attempt * 2)


def load_rows():
    if not DEV_CSV.exists():
        META_DIR.mkdir(parents=True, exist_ok=True)
        print("  下载标签表 dev.csv ……")
        DEV_CSV.write_bytes(fetch(f"{BASE}/labels/dev.csv"))
    with open(DEV_CSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def existing_files():
    return {p.name for p in OUT_DIR.glob("*.wav")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="每类最多抓多少段")
    args = ap.parse_args()

    rows = load_rows()
    print(f"[1/3] FSD50K dev 共 {len(rows)} 段")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    used_fnames = set()
    if MANIFEST.exists():
        with open(MANIFEST, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                used_fnames.add(r["fsd50k_file"])

    # ---- 先算出每类要抓哪些片段 ----
    plan = []          # (our_class, label, fname)
    for our_class, labels in QUOTAS:
        per_class = 0
        for label, count in labels:
            if args.limit:
                count = min(count, args.limit)
            cands = [r["fname"] for r in rows
                     if label in r["labels"].split(",")
                     and r["fname"] not in used_fnames]
            cands.sort()
            take = cands[:count]
            for f in take:
                plan.append((our_class, label, f))
                used_fnames.add(f)
                per_class += 1
            print(f"    {our_class:<8} <- {label:<24} 候选 {len(cands):>4}  取 {len(take):>3}")
        print(f"    {our_class:<8} 合计 {per_class} 段")

    print(f"[2/3] 计划抓取 {len(plan)} 段 -> {OUT_DIR}")
    if args.dry_run:
        return 0

    # ---- 下载（8 线程并发；只读文件头判时长，避免整段解码）----
    import soundfile as sf
    from concurrent.futures import ThreadPoolExecutor, as_completed

    records = []
    ok, skip, fail = 0, 0, 0
    t0 = time.time()
    counter = {"n": 0}

    def one(item, idx):
        our_class, label, fname = item
        out = OUT_DIR / f"{our_class}_{idx:03d}.wav"
        raw = fetch(f"{BASE}/clips/dev/{fname}.wav")
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(raw)
        try:
            info = sf.info(str(tmp))
            if info.duration < MIN_SECONDS:
                return ("short", None)
            y, _ = sf.read(str(tmp), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
        except Exception as exc:
            return ("fail", f"{fname}: {exc}")
        finally:
            tmp.unlink(missing_ok=True)
        if info.samplerate != SAMPLE_RATE:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(info.samplerate), SAMPLE_RATE)
            y = resample_poly(y, SAMPLE_RATE // g, int(info.samplerate) // g)
        y = np.asarray(y, dtype=np.float32)
        sf.write(out, y, SAMPLE_RATE, subtype="PCM_16")
        rms = float(np.sqrt(np.mean(y ** 2)))
        return ("ok", {
            "file": out.name, "our_class": our_class, "fsd50k_label": label,
            "fsd50k_file": fname, "duration": round(len(y) / SAMPLE_RATE, 2),
            "peak": round(float(np.max(np.abs(y))), 3),
            "rms_dbfs": round(20 * np.log10(rms + 1e-10), 1),
            "source": "FSD50K (Fonseca et al. 2022, CC-BY) via hf-mirror",
        })

    # 按类别分组编号，保证文件名不冲突
    grouped, seen = [], {}
    for item in plan:
        c = item[0]
        seen[c] = seen.get(c, 0) + 1
        grouped.append((item, seen[c]))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(one, item, idx): (item, idx) for item, idx in grouped}
        for fut in as_completed(futures):
            counter["n"] += 1
            try:
                status, payload = fut.result()
            except Exception as exc:
                status, payload = "fail", str(exc)
            if status == "ok":
                records.append(payload)
                ok += 1
            elif status == "short":
                skip += 1
            else:
                fail += 1
                if fail <= 3:
                    print(f"    [失败] {payload}")
            if counter["n"] % 25 == 0:
                el = time.time() - t0
                left = (len(grouped) - counter["n"]) / max(counter["n"] / el, 1e-6)
                print(f"    进度 {counter['n']}/{len(grouped)}  成功 {ok}  太短 {skip}  "
                      f"失败 {fail}  剩余约 {left / 60:.1f} 分钟", flush=True)

    # ---- 写清单 ----
    if records:
        exists = MANIFEST.exists()
        with open(MANIFEST, "a", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
            if not exists:
                w.writeheader()
            w.writerows(records)
    print(f"[3/3] 完成：新增 {ok} 段（太短跳过 {skip}），用时 {(time.time()-t0)/60:.1f} 分钟")
    print(f"      目录 {OUT_DIR}\n      清单 {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
