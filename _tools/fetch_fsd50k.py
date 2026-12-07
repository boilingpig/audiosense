# -*- coding: utf-8 -*-
"""从 FSD50K 按标签抓取真实音频（经 hf-mirror 镜像）。

用途：补充 ESC-50 里没有的类别，最典型的是"争吵"——FSD50K 有 Shout / Screaming 类。

用法：
    python _tools/fetch_fsd50k.py --labels Shout,Screaming --our-class quarrel --count 8 --start 1
    python _tools/fetch_fsd50k.py --labels Glass,Engine --our-class impact --count 4 --start 12
    python _tools/fetch_fsd50k.py --mix quarrel --count 2 --start 9    # 两段喊叫叠加，模拟抢话

说明：
  * FSD50K（Fonseca et al. 2022）来自 Freesound，共 51,197 段，许可 CC-BY；
  * 标签表 labels/dev.csv 里 labels 字段是逗号分隔的类别名；
  * 下载后统一重采样 16kHz 单声道，并登记到 data/raw/SOURCES.csv。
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

BASE = "https://hf-mirror.com/datasets/Fhrozen/FSD50k/resolve/main"
META_DIR = ROOT / "data" / "_fsd"
DEV_CSV = META_DIR / "dev.csv"
SOURCE_CSV = RAW_DIR / "SOURCES.csv"
UA = {"User-Agent": "Mozilla/5.0"}


def fetch(url, timeout=90, retries=2):
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"      [重试 {attempt + 1}] {exc}")
            time.sleep(3)


def load_meta():
    if not DEV_CSV.exists():
        META_DIR.mkdir(parents=True, exist_ok=True)
        print("      下载标签表 dev.csv（约 4MB）……")
        DEV_CSV.write_bytes(fetch(f"{BASE}/labels/dev.csv"))
    with open(DEV_CSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def pick_rows(rows, labels, with_speech=False, exclude=None):
    want = {l.strip() for l in labels.split(",") if l.strip()}
    ban = {l.strip() for l in (exclude or "").split(",") if l.strip()}
    picked = []
    for row in rows:
        tags = {t.strip() for t in row["labels"].split(",") if t.strip()}
        if not (tags & want) or (tags & ban):
            continue
        if with_speech and not (tags & {"Speech", "Male_speech_and_man_speaking",
                                        "Female_speech_and_woman_speaking"}):
            continue
        picked.append((row["fname"], tags & want))
    return picked


def save_wav(raw_bytes, out_path):
    """把下载到的字节解码、重采样到 16k、写成 PCM16。"""
    import librosa
    import soundfile as sf

    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(raw_bytes)
    try:
        y, _ = librosa.load(str(tmp), sr=SAMPLE_RATE, mono=True)
    finally:
        tmp.unlink(missing_ok=True)
    sf.write(out_path, y, SAMPLE_RATE, subtype="PCM_16")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="Shout,Screaming")
    ap.add_argument("--our-class", default="quarrel")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--with-speech", action="store_true", help="只取同时含语音标注的片段")
    ap.add_argument("--exclude", default="", help="排除含这些标签的片段，如 Music,Singing")
    ap.add_argument("--mix", metavar="CLASS", help="不下载，而是把已抓的两段叠加合成")
    args = ap.parse_args()

    import librosa
    import soundfile as sf

    if args.mix:
        # 把同类的前几段两两叠加，模拟"抢话"（需在 SOURCES.csv 里注明是合成）
        files = sorted(RAW_DIR.glob(f"{args.mix}_*.wav"))
        pairs = [(files[i], files[i + 1]) for i in range(0, min(len(files), 2 * args.count), 2)]
        made = []
        for k, (a, b) in enumerate(pairs):
            ya, _ = librosa.load(str(a), sr=SAMPLE_RATE, mono=True)
            yb, _ = librosa.load(str(b), sr=SAMPLE_RATE, mono=True)
            n = min(len(ya), len(yb))
            # 交错重叠：第二段延迟 0.4 秒进入，模拟抢话
            delay = int(0.4 * SAMPLE_RATE)
            out = np.zeros(n + delay, dtype=np.float32)
            out[:n] += ya[:n]
            out[delay:delay + n] += yb[:n]
            peak = float(np.max(np.abs(out))) + 1e-9
            out = 0.9 * out / peak
            idx = args.start + k
            dst = RAW_DIR / f"{args.mix}_{idx:02d}.wav"
            sf.write(dst, out, SAMPLE_RATE, subtype="PCM_16")
            print(f"    [合成] {dst.name}  <- {a.name} + {b.name}（重叠 0.4s）")
            made.append({"file": dst.name, "our_class": args.mix,
                         "esc50_category": "SYNTHETIC-mix",
                         "esc50_file": f"{a.name}+{b.name}",
                         "source": "两段 FSD50K 喊叫叠加合成（数据增强，非原始录音）"})
    else:
        print("[1/3] 读取 FSD50K 标签表……")
        rows = load_meta()
        cands = pick_rows(rows, args.labels, args.with_speech, args.exclude)
        print(f"      命中 {len(cands)} 段（标签含 {args.labels}）")
        if not cands:
            print("[错误] 没找到符合条件的片段")
            return 1
        # 优先选"喊叫 + 语音"的（更像人吵架），其余按文件名排序
        def score(item):
            fname, tags = item
            return (0 if tags & {"Speech", "Male_speech_and_man_speaking",
                                 "Female_speech_and_woman_speaking"} else 1, fname)
        cands.sort(key=score)
        chosen = cands[: args.count]
        print(f"[2/3] 下载 {len(chosen)} 段……")
        made = []
        for k, (fname, tags) in enumerate(chosen):
            idx = args.start + k
            out = RAW_DIR / f"{args.our_class}_{idx:02d}.wav"
            if out.exists():
                print(f"    [已存在] {out.name}")
                continue
            try:
                raw = fetch(f"{BASE}/clips/dev/{fname}.wav")
            except Exception as exc:
                print(f"    [失败] {fname}: {exc}")
                continue
            y = save_wav(raw, out)
            rms = float(np.sqrt(np.mean(y ** 2)))
            print(f"    [OK] {out.name:<15} <- FSD50K dev/{fname}.wav  "
                  f"{len(y) / SAMPLE_RATE:.1f}s  峰值 {np.max(np.abs(y)):.2f}  "
                  f"响度 {20 * np.log10(rms + 1e-10):.1f}dBFS  标签 {'/'.join(sorted(tags))}")
            made.append({"file": out.name, "our_class": args.our_class,
                         "esc50_category": "FSD50K:" + "/".join(sorted(tags)),
                         "esc50_file": f"{fname}.wav",
                         "source": "FSD50K (Fonseca et al. 2022, CC-BY) via hf-mirror"})
            time.sleep(0.4)

    if made:
        exists = SOURCE_CSV.exists()
        with open(SOURCE_CSV, "a", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "our_class", "esc50_category",
                                               "esc50_file", "source"])
            if not exists:
                w.writeheader()
            w.writerows(made)
        print(f"[3/3] 已登记 {len(made)} 条到 {SOURCE_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
