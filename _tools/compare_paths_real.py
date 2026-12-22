# -*- coding: utf-8 -*-
"""两套检测方案的客观对比：1 秒窗 vs 25Hz 帧级。

用户反馈的问题必须用真实录音验证，不能靠公开数据集推测。
本工具在你录的真实音频上并排跑两套方案，给出直接对比。

用法：
    python _tools/compare_paths_real.py            # 对比 data/realtest 全部
    python _tools/compare_paths_real.py <wav>
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_tools"))

KEYS = ["cry", "quarrel", "impact", "machine",
        "glass", "alarm", "knock", "water"]
CN = {"cry": "哭泣", "quarrel": "争吵", "impact": "撞击", "machine": "机器",
      "glass": "玻璃", "alarm": "警报", "knock": "敲门", "water": "水声"}


def run_window(bb, lm, y):
    """1 秒窗 + 均值池化（v1~v6 的方案）。"""
    from pipeline import decide, sliding_inference

    frames = sliding_inference(y, 16000, bb, lm, backbone_kind="ced")
    return decide(frames, y=y, sr=16000), frames


def run_frame(y):
    """25Hz token 级（v7 的方案）。"""
    from frame_detect import detect

    ev, info = detect(y)
    return ev, info


def summarize(events):
    if not events:
        return "无"
    return "、".join(f"{CN.get(e['type'], e['type'])}@{e['start']:.1f}s"
                    for e in events[:4])


def main():
    ap = argparse.ArgumentParser(description="两套方案对比")
    ap.add_argument("target", nargs="?", default=str(ROOT / "data" / "realtest"))
    args = ap.parse_args()

    from backbones import get_backbone, load_backbone
    from infer import resolve_map

    bb, err = load_backbone("ced")
    if bb is None:
        print(f"[错误] {err}")
        return 1
    lm, _ = resolve_map(bb.labels(), verbose=False)

    target = Path(args.target)
    files = [target] if target.is_file() else sorted(target.glob("*.wav"))
    # 额外加上宿舍静音
    extra = ROOT / "data" / "raw" / "noise_ambient_03.wav"
    if extra.exists() and extra not in files:
        files.append(extra)

    if not files:
        print(f"[错误] {target} 下没有 wav")
        return 1

    import librosa

    print("=" * 88)
    print(f"{'文件':26}{'时长':>6}   1秒窗（旧）                    帧级25Hz（新）")
    print("=" * 88)

    for f in files:
        try:
            y, _ = librosa.load(str(f), sr=16000, mono=True)
        except Exception:
            continue
        ev_win, _ = run_window(bb, lm, y)
        ev_frm, _ = run_frame(y)
        name = f.stem[:24]
        print(f"{name:26}{len(y) / 16000:5.1f}s   {summarize(ev_win):30} "
              f"{summarize(ev_frm)}")

    print("\n" + "=" * 88)
    print("说明：")
    print("  1 秒窗  = v1~v6 方案（滑窗 1s/0.5s + 均值池化嵌入 + 探针）")
    print("  帧级25Hz = v7 方案（CED 原生 token 序列 + 帧级探针）")
    print()
    print("帧级优势：时间分辨率 40ms（旧方案 500ms）；")
    print("         能定位事件起止；不会把 0.3 秒的撞击稀释到 1 秒窗里。")
    print("帧级劣势：训练样本按 token 切，短事件的正样本比例低；")
    print("         对训练集没见过的音色（如低频拍桌）泛化差。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
