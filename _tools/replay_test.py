# -*- coding: utf-8 -*-
"""真实场景复现：用录制的宿舍音频，逐窗打印模型输出。

为什么要这个工具
----------------
用户反馈四个现象：
    1. 舍友假哭识别不出来
    2. 什么都不说也会乱跳
    3. 正常说话被识别成争吵
    4. 拍桌子时争吵和哭泣也跳

这些都必须用**真实录音**复现，不能靠公开数据集推测。
本工具把每段音频的逐窗得分完整打印出来，能一眼看出：
    * 是模型真给了高分（误报），还是后处理把低分放大成了事件
    * 哪些窗在跳

用法：
    python _tools/replay_test.py                    # 测 data/realtest 下所有 wav
    python _tools/replay_test.py <某个wav>
    python _tools/replay_test.py --frames           # 详细到每一窗
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

KEYS = ["cry", "quarrel", "impact", "machine",
        "glass", "alarm", "knock", "water"]
CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击", "machine": "机器",
      "glass": "玻璃", "alarm": "警报", "knock": "敲门", "water": "水声",
      "none": "无事件"}


def run_one(path, bb, lm, show_frames=False):
    import librosa

    from pipeline import RULES, decide, sliding_inference

    y, sr = librosa.load(str(path), sr=16000, mono=True)
    print(f"\n{'=' * 78}")
    print(f"{path.name}   时长 {len(y) / sr:.2f}s")
    print("=" * 78)

    frames = sliding_inference(y, 16000, bb, lm, backbone_kind="ced")
    if not frames:
        print("  （没有可用窗口）")
        return

    # 逐窗得分
    if show_frames:
        print(f"\n{'窗口':>7}" + "".join(f"{CN[k]:>7}" for k in KEYS) + "   状态")
        for f in frames:
            row = f"  {f['start']:5.1f}s"
            hot = []
            for k in KEYS:
                v = f["scores"].get(k, 0.0)
                thr = RULES[k]["threshold"]
                mark = "*" if v >= thr else " "
                row += f"{v:6.2f}{mark}"
                if v >= thr:
                    hot.append(k)
            rms = f["features"]["rms_db"]
            row += f"  {rms:5.0f}dB"
            if hot:
                row += "  ← " + ",".join(CN[h] for h in hot)
            print(row)

    # 每类的最高分（关键诊断）
    print("\n各类最高分 vs 阈值：")
    peaks = {}
    for k in KEYS:
        vals = [f["scores"].get(k, 0.0) for f in frames]
        mx = max(vals) if vals else 0.0
        peaks[k] = mx
    for k in sorted(KEYS, key=lambda x: -peaks[x]):
        thr = RULES[k]["threshold"]
        over = peaks[k] >= thr
        bar = "#" * int(peaks[k] * 30)
        print(f"  {CN[k]:5} {peaks[k]:5.2f} / 阈值{thr:4.2f} |{bar:<30}|"
              f"{'  *** 超阈值' if over else ''}")

    # 最终事件
    events = decide(frames, y=y, sr=16000)
    print(f"\n最终报出 {len(events)} 个事件：")
    if not events:
        print("  （无）")
    for e in events:
        print(f"  [{e['level']:8}] {e['start']:5.2f}s ~ {e['end']:5.2f}s  "
              f"{e['label']}  得分 {e['score']}")


def main():
    ap = argparse.ArgumentParser(description="真实场景复现")
    ap.add_argument("target", nargs="?", help="wav 文件或目录")
    ap.add_argument("--frames", action="store_true", help="打印每一窗")
    args = ap.parse_args()

    from backbones import load_backbone
    from infer import resolve_map

    bb, err = load_backbone("ced")
    if bb is None:
        print(f"[错误] {err}")
        return 1
    lm, _ = resolve_map(bb.labels(), verbose=False)

    target = Path(args.target) if args.target else ROOT / "data" / "realtest"
    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = sorted(target.glob("*.wav"))
    else:
        print(f"[错误] 找不到 {target}")
        return 1

    if not files:
        print(f"[错误] {target} 下没有 wav")
        return 1

    print(f"[测试] {len(files)} 个文件")
    for f in files:
        run_one(f, bb, lm, args.frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
