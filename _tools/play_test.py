# -*- coding: utf-8 -*-
"""自测：通过扬声器播放一段音频，让麦克风真的"听到"，验证实时链路。

用法： <python> _tools/play_test.py [wav路径] [遍数]
"""
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "impact_01.wav"
times = int(sys.argv[2]) if len(sys.argv) > 2 else 3

y, sr = sf.read(str(path), dtype="float32")
if y.ndim > 1:
    y = y.mean(axis=1)
peak = float(np.max(np.abs(y))) + 1e-9
y = (0.9 * y / peak).astype(np.float32)          # 放大到 0.9 峰值，确保扬声器够响

print(f"[播放] {path.name}  时长 {len(y)/sr:.2f}s  峰值已归一化到 0.90  重复 {times} 遍")
print(f"[输出设备] {sd.query_devices(kind='output')['name']}")
for i in range(times):
    print(f"  第 {i + 1} 遍播放……", flush=True)
    sd.play(y, sr)
    sd.wait()
    time.sleep(1.5)
print("[完成] 请查看网页或 /api/events 是否有事件产生")
