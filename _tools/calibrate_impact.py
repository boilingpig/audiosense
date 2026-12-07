# -*- coding: utf-8 -*-
"""特征标定工具：把每个窗口的全部特征与四类 DSP 得分打出来，用数据定阈值/改公式。

用法：
    <python> _tools/calibrate_impact.py <音频1> <音频2> ...
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import librosa  # noqa: E402
from config import HOP_SEC, SAMPLE_RATE, WIN_SEC  # noqa: E402
from infer import EVENT_KEYS, extract_features, score_fallback  # noqa: E402

print(f"{'窗口':>6} {'瞬态比':>7} {'峰值dB':>7} {'衰减':>6} {'响帧比':>6} {'整体dB':>7} "
      f"{'低频':>5} {'人声':>5} {'谐波':>5} {'平坦':>6} | {'哭泣':>5} {'争吵':>5} {'撞击':>5} {'机器':>5}")
print("-" * 104)
for arg in sys.argv[1:]:
    path = Path(arg)
    if not path.exists():
        print(f"[跳过] {path}")
        continue
    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    n_win, n_hop = int(WIN_SEC * sr), int(HOP_SEC * sr)
    print(f"\n=== {path.name} （时长 {len(y)/sr:.1f}s）===")
    print(f"{'窗口':>6} {'瞬态比':>7} {'峰值dB':>7} {'衰减':>6} {'响帧比':>6} {'整体dB':>7} "
          f"{'低频':>5} {'人声':>5} {'谐波':>5} {'平坦':>6} | "
          + " ".join(f"{c:>5}" for c in ["哭泣", "争吵", "撞击", "机器"]))
    rows = []
    for start in range(0, max(1, len(y) - n_win + 1), n_hop):
        seg = y[start:start + n_win]
        if seg.size < n_win // 4:
            break
        f = extract_features(seg, sr)
        sc = score_fallback(f)
        rows.append((start / sr, f, sc))
        print(f"{start/sr:>6.2f} {f['transient']:>7.1f} {f['peak_db']:>7.1f} "
              f"{f['decay']:>6.3f} {f['burst_frac']:>6.2f} {f['rms_db']:>7.1f} "
              f"{f['low_ratio']:>5.2f} {f['speech_ratio']:>5.2f} {f['harmonicity']:>5.2f} "
              f"{f['flatness']:>6.4f} | " + " ".join(f"{sc[k]:>5.2f}" for k in EVENT_KEYS))
    if rows:
        trans = np.array([r[1]["transient"] for r in rows])
        dec = np.array([r[1]["decay"] for r in rows])
        print(f"  统计：瞬态比 最大 {trans.max():.0f} / 中位 {np.median(trans):.1f} | "
              f"衰减 最小 {dec.min():.3f} / 中位 {np.median(dec):.3f}")
