# -*- coding: utf-8 -*-
"""对照工具：同一个文件，比较「模型四类得分」与「信号处理四类得分」，用数据定融合权重。

用法：
    <python> _tools/compare_paths.py <音频1> <音频2> ...
    <python> _tools/compare_paths.py --windows data/raw/impact_02.wav   # 逐窗对比
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import librosa  # noqa: E402
from config import HOP_SEC, SAMPLE_RATE, WIN_SEC  # noqa: E402
from infer import (EVENT_KEYS, extract_features, load_tagger, resolve_map,  # noqa: E402
                   score_fallback, score_model)

CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击", "machine": "机器"}


def row(tag, scores, top1=None):
    cells = "  ".join(f"{CN[k]}={scores[k]:.3f}" for k in EVENT_KEYS)
    extra = f"   [模型Top1: {top1}]" if top1 else ""
    return f"    {tag:<10} {cells}{extra}"


def main():
    per_window = "--windows" in sys.argv
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    print("[加载模型]……")
    loaded, err = load_tagger()
    if loaded is None:
        print(f"[错误] {err}")
        return 1
    tagger, labels = loaded
    label_map, _ = resolve_map(labels, verbose=False)

    for arg in files:
        path = Path(arg)
        if not path.exists():
            print(f"[跳过] {path}")
            continue
        y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        print(f"\n=== {path.name} ===")
        if per_window:
            n_win, n_hop = int(WIN_SEC * sr), int(HOP_SEC * sr)
            for start in range(0, max(1, len(y) - n_win + 1), n_hop):
                seg = y[start:start + n_win]
                if seg.size < n_win // 4:
                    break
                f = extract_features(seg, sr)
                dsp = score_fallback(f)
                m, top5, _ = score_model(seg, sr, tagger, labels, label_map)
                print(f"  窗口 {start/sr:>5.2f}s")
                print(row("信号处理", dsp))
                print(row("模型", m, top5[0][0]))
                print(f"    峰后衰减 {f['decay']:.3f}  包络起伏 {f['env_cv']:.2f}  "
                      f"平坦度 {f['flatness']:.4f}  低频 {f['low_ratio']:.2f}  "
                      f"人声 {f['speech_ratio']:.2f}")
        else:
            f = extract_features(y, sr)
            dsp = score_fallback(f)
            m, top5, _ = score_model(y, sr, tagger, labels, label_map)
            print(row("信号处理", dsp))
            print(row("模型", m, top5[0][0]))
            print("    模型Top5: " + "、".join(f"{n}({s:.2f})" for n, s in top5))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
