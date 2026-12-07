# -*- coding: utf-8 -*-
"""性能基准：单窗推理耗时（对照文档里的"<100ms"目标）。

用法： <python> _tools/bench.py
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import librosa  # noqa: E402
from infer import classify, load_tagger, resolve_map  # noqa: E402

t0 = time.time()
loaded, err = load_tagger()
load_s = time.time() - t0
if loaded is None:
    print(f"模型不可用：{err}")
    raise SystemExit(1)
tagger, labels = loaded
label_map, _ = resolve_map(labels, verbose=False)

y, sr = librosa.load(str(ROOT / "data" / "raw" / "cry_02.wav"), sr=16000, mono=True)
seg = y[:16000]

classify(seg, sr, tagger, labels, label_map)      # 预热（首次会建 Mel 滤波器等）
times = []
for _ in range(10):
    t = time.time()
    classify(seg, sr, tagger, labels, label_map)
    times.append((time.time() - t) * 1000)

import os  # noqa: E402
print(f"模型加载      : {load_s:.1f} s")
print(f"单窗推理(模型): 平均 {np.mean(times):.0f} ms | 最小 {np.min(times):.0f} ms "
      f"| 最大 {np.max(times):.0f} ms | CPU {os.cpu_count()} 核")
print(f"目标 <100ms   : {'达成' if np.mean(times) < 100 else '未达成（需降模型或改 32kHz 为更短窗）'}")
