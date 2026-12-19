# -*- coding: utf-8 -*-
"""非交互批量录制（给自动化用）。

用法：
    python _tools/record_batch.py <名称> <秒数> [--device N]
    python _tools/record_batch.py silence 15
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import SAMPLE_RATE  # noqa: E402

OUT_DIR = ROOT / "data" / "realtest"


def record(seconds, device=None, max_wait=8.0):
    import sounddevice as sd

    info = sd.query_devices(device, kind="input")
    native = int(info["default_samplerate"])
    total = int(seconds * native)
    buf = np.zeros(total, dtype=np.float32)
    pos = 0
    stall = {"since": time.time(), "last": -1}

    def cb(indata, frames, t, status):
        nonlocal pos
        n = min(frames, total - pos)
        if n > 0:
            buf[pos:pos + n] = indata[:n, 0]
            pos += n

    with sd.InputStream(samplerate=native, channels=1, dtype="float32",
                        device=device, callback=cb, blocksize=0):
        while pos < total:
            time.sleep(0.1)
            if pos == stall["last"]:
                if time.time() - stall["since"] > max_wait:
                    print(f"[失败] {max_wait:.0f}s 无数据", flush=True)
                    return None, None
            else:
                stall["last"] = pos
                stall["since"] = time.time()
            bar = "█" * int(pos / total * 34)
            print(f"\r  [{bar:<34}]", end="", flush=True)
    print()

    y = buf[:pos].copy()
    if native != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(native, SAMPLE_RATE)
        y = resample_poly(y, SAMPLE_RATE // g, native // g).astype(np.float32)
    return y, SAMPLE_RATE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("seconds", type=float)
    ap.add_argument("--device", type=int, default=2)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    print(f"[录制] {args.name}  {args.seconds:.0f}s", flush=True)
    y, sr = record(args.seconds, device=args.device)
    if y is None:
        return 1
    peak = float(np.abs(y).max())
    db = 20 * np.log10(float(np.sqrt(np.mean(y ** 2))) + 1e-10)
    out = OUT_DIR / f"{args.name}.wav"
    sf.write(str(out), y, sr, subtype="PCM_16")
    print(f"[完成] {out.name}  峰值 {peak:.3f}  电平 {db:.1f} dBFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
