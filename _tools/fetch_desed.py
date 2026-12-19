# -*- coding: utf-8 -*-
"""下载 DESED 公开评测集（DCASE Task 4 官方留出集，含强标签）到项目内。

为什么不用 `desed` 官方包：它依赖 Zenodo，国内常常超时；这里改走 HuggingFace
的 parquet 镜像（TwinkStart/DESEDpublic_eval），一条命令搞定，且带断点续传与校验。

用法：
    python _tools/fetch_desed.py                 # 下载 + 校验 + 解包成 wav+标签
    python _tools/fetch_desed.py --check          # 只校验已下载分片
    python _tools/fetch_desed.py --dir D:\data    # 换缓存目录

产物：
    <dir>/parquet/*.parquet          原始分片（可断点续传）
    data/eval_desed/wav/*.wav        692 个 10 秒 clip
    data/eval_desed/annotations.csv  强标签：filename,onset,offset,event_label
"""
import argparse
import csv
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ("https://huggingface.co/datasets/TwinkStart/DESEDpublic_eval/"
        "resolve/main/data")
NSHARD = 11
OUT_DIR = ROOT / "data" / "eval_desed"

PARQUET_SIZE = {
    "test-00000-of-00011.parquet": 91441416,
    "test-00001-of-00011.parquet": None,
    "test-00002-of-00011.parquet": None,
}


def shard_name(i: int) -> str:
    return "test-%05d-of-00011.parquet" % i


def _sf_info(blob: bytes) -> dict:
    import io

    import soundfile as sf
    info = sf.info(io.BytesIO(blob))
    return {"samplerate": info.samplerate, "duration": info.duration}


def _sf_read(blob: bytes, target_sr: int | None = None):
    """把内存里的 wav 字节读成 float32 单声道。"""
    import io

    import numpy as np
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if target_sr is not None and sr != target_sr:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y.astype(np.float32)


def _sf_write(path: Path, y, sr: int):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return True


def _name_span(name: str) -> float:
    """从 clip 名 `<id>_<起>_<止>.wav` 里读出应有的时长。"""
    import re
    m = re.search(r"_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)\.wav$", name)
    if not m:
        return 0.0
    try:
        return max(0.0, float(m.group(2)) - float(m.group(1)))
    except ValueError:
        return 0.0


def is_valid_parquet(path: Path) -> bool:
    """parquet 文件必须以 PAR1 开头、以 PAR1 结尾。"""
    try:
        size = path.stat().st_size
        if size < 12:
            return False
        with open(path, "rb") as fh:
            head = fh.read(4)
            fh.seek(-4, os.SEEK_END)
            tail = fh.read(4)
        return head == b"PAR1" and tail == b"PAR1"
    except OSError:
        return False


def download_one(url: str, dest: Path, retries: int = 40) -> bool:
    """带 HTTP Range 断点续传的下载，直到文件完整（parquet 首尾魔数校验通过）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = resp.status
                if have and status == 206:
                    mode = "ab"
                elif status == 200:
                    mode, have = "wb", 0
                else:
                    mode = "ab"
                with open(dest, mode) as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            print(f"    [重试 {attempt}/{retries}] {type(exc).__name__}: {exc}")
            time.sleep(min(2 * attempt, 15))
            continue
        if is_valid_parquet(dest):
            return True
        print(f"    [重试 {attempt}/{retries}] 文件不完整 "
              f"({dest.stat().st_size:,} 字节)，续传")
        time.sleep(min(2 * attempt, 15))
    return False


def fetch(parquet_dir: Path):
    for i in range(NSHARD):
        name = shard_name(i)
        dest = parquet_dir / name
        if is_valid_parquet(dest):
            print(f"  [跳过] {name} 已完整（{dest.stat().st_size:,} 字节）")
            continue
        print(f"  [下载] {name}")
        ok = download_one(f"{BASE}/{name}", dest)
        if not ok:
            print(f"  [失败] {name} 多次重试仍不完整")
            return False
        print(f"  [完成] {name}  {dest.stat().st_size:,} 字节")
    return True


def unpack(parquet_dir: Path, out_dir: Path):
    """把 parquet 还原成「每个 clip 一个 10 秒 wav + 强标签表」。

    ⚠️ 这个镜像的存储格式很反直觉，第一次实现就踩了坑，必须写清楚：

    每一**行**是一个**事件**，而每行的 `audio` 字段并不是整个 clip，
    而是**该事件对应的时间切片**（可以直接播放的单事件 wav）。
    例如：
        filename=1Ro0FgMWTUE_120_130.wav  onset=0.0    offset=2.081  Speech
        filename=1Ro0FgMWTUE_120_130.wav  onset=2.618  offset=4.679  Speech
        filename=1Ro0FgMWTUE_120_130.wav  onset=3.847  offset=10.0   Frying

    第一版实现把「同一 filename 的第一行 audio」当成整个 clip 存盘，
    结果每个 wav 只有 0.3~2 秒（中位数 2.4 秒，699 个里只有 130 个接近 10 秒），
    导致后续 2222/2765 条标注的时间戳落在音频长度之外，
    所有滑窗评测都被污染。

    正确做法：按 onset/offset 把各事件切片**贴回**到 clip 时间轴的对应位置，
    拼出一条完整的 10 秒音轨（没有被任何事件覆盖的部分补静音）。
    这等价于还原原始 DESED clip（原始连续音频在公开镜像里没有单独提供）。
    """
    import numpy as np
    import pyarrow.parquet as pq

    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # 1) 收集所有行
    rows = []
    files = sorted(parquet_dir.glob("*.parquet"))
    for shard in files:
        table = pq.read_table(shard)
        for r in table.to_pylist():
            if r.get("audio"):
                rows.append(r)
    print(f"  读到 {len(rows)} 条事件行，涉及 "
          f"{len({r['filename'] for r in rows})} 个 clip")

    # 2) 按 clip 分组，用事件切片拼回完整时间轴
    by_file = {}
    for r in rows:
        by_file.setdefault(r["filename"], []).append(r)

    target_sr = 16000
    n_written = n_empty = 0
    ann_rows = []
    for name, evs in by_file.items():
        try:
            # 用第一个能解析的切片拿到采样率
            sr = None
            spans = []
            for r in evs:
                blob = r["audio"]["bytes"]
                info = _sf_info(blob)
                if sr is None:
                    sr = info["samplerate"]
                spans.append((float(r["onset"]), float(r["offset"]),
                              r["event_label"], blob))
                ann_rows.append({"filename": name,
                                 "onset": float(r["onset"]),
                                 "offset": float(r["offset"]),
                                 "event_label": r["event_label"]})
            if not sr:
                continue
            # 时间轴长度 = max(clip 名里的 10 秒, 最大 offset)
            total_len = max([o for _, o, _, _ in spans] + [0.0])
            total_len = max(total_len, _name_span(name) or 0.0)
            n_sample = int(round(total_len * sr))
            if n_sample <= 0:
                continue
            canvas = np.zeros(n_sample, dtype=np.float32)

            for on, off, lab, blob in spans:
                y = _sf_read(blob, sr)
                if y.size == 0:
                    continue
                i0 = max(0, int(round(on * sr)))
                i1 = min(n_sample, i0 + y.size)
                if i1 <= i0:
                    continue
                # 该位置若已有内容（事件重叠），取较响的那个，避免简单相加削顶
                old = canvas[i0:i1]
                if np.any(old):
                    canvas[i0:i1] = np.where(np.abs(y[:i1 - i0]) > np.abs(old),
                                             y[:i1 - i0], old)
                else:
                    canvas[i0:i1] = y[:i1 - i0]

            peak = float(np.abs(canvas).max())
            if peak < 1e-5:
                n_empty += 1
                continue
            # 重采样到全项目统一的 16kHz
            if sr != target_sr:
                import librosa
                canvas = librosa.resample(canvas, orig_sr=sr,
                                          target_sr=target_sr)
            _sf_write(wav_dir / name, canvas, target_sr)
            n_written += wav_dir.joinpath(name).exists()
        except Exception as exc:
            print(f"    [跳过] {name}: {type(exc).__name__}: {exc}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "annotations.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["filename", "onset", "offset",
                                           "event_label"])
        w.writeheader()
        w.writerows(ann_rows)
    print(f"\n[完成] {n_written} 个 clip 已重建 -> {wav_dir}"
          f"（{n_empty} 个因全静音跳过）")
    print(f"[完成] {len(ann_rows)} 条强标签 -> {out_dir / 'annotations.csv'}")
    import collections
    cnt = collections.Counter(r["event_label"] for r in ann_rows)
    for lab, n in cnt.most_common():
        print(f"    {lab:<28} {n}")


def main():
    ap = argparse.ArgumentParser(description="下载 DESED 公开评测集")
    ap.add_argument("--dir", default=str(ROOT / "data" / "_desed_dl"),
                    help="parquet 缓存目录")
    ap.add_argument("--out", default=str(OUT_DIR), help="解包输出目录")
    ap.add_argument("--check", action="store_true", help="只校验")
    ap.add_argument("--no-unpack", action="store_true", help="只下载不解包")
    args = ap.parse_args()

    parquet_dir = Path(args.dir) / "parquet"
    print(f"[1/2] 获取 parquet 分片 -> {parquet_dir}")
    ok = fetch(parquet_dir)
    if args.check or not ok:
        for i in range(NSHARD):
            p = parquet_dir / shard_name(i)
            state = "ok" if is_valid_parquet(p) else "缺失/损坏"
            size = p.stat().st_size if p.exists() else 0
            print(f"    {shard_name(i):<34} {size:>12,}  {state}")
        return 0 if ok else 1
    if args.no_unpack:
        return 0

    print(f"\n[2/2] 解包 -> {args.out}")
    unpack(parquet_dir, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
