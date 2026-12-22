# -*- coding: utf-8 -*-
"""采集带标签的测试/反馈样本（方案 0：先采数据，再谈调参）。

为什么单独一个工具：
    现有的 upload 只保存到 data/uploads，没有按类别归档；自己模仿的声音
    很少触发时也没有留下音频，导致无法复盘。本工具把每段录音按标签存到
    data/feedback/<标签>/，供 _tools/diagnose_samples.py 做漏报/误判归因。

用法：
    python _tools\collect_samples.py --list
    python _tools\collect_samples.py --label 哭泣 --seconds 3 --count 5
    python _tools\collect_samples.py --label 安静 --seconds 8 --count 3 --device 2
    python _tools\collect_samples.py --label 交谈 --seconds 4 --count 5 --device 2

标签可以是中文（哭泣/交谈/撞击/机器/玻璃/警报/敲门/水声/安静/说话/背景…）
或内置 key（cry/quarrel/impact/machine/glass/alarm/knock/water/none）。
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_tools"))

from config import SAMPLE_RATE  # noqa: E402
from record import record, resample_to_16k  # noqa: E402

FEEDBACK_DIR = ROOT / "data" / "feedback"


def _safe(name: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", (name or "sample").strip())[:40] or "sample"


def list_devices():
    import sounddevice as sd
    import stream
    cands = stream._input_candidates()
    print("可用的非摄像头输入设备（自动选择时会跳过摄像头/虚拟/混音设备）：")
    for i in cands:
        d = sd.query_devices(i)
        print(f"  [{i:>2}] {d['name']}  (输入通道 {d['max_input_channels']}, "
              f"默认采样率 {int(d['default_samplerate'])} Hz)")
    if not cands:
        print("  （没有找到可用输入设备）")
    print("\n建议用 --device <编号> 明确指定，避免默认设备是摄像头麦克风。")


def main():
    ap = argparse.ArgumentParser(description="采集带标签的测试/反馈样本")
    ap.add_argument("--list", action="store_true", help="列出可选输入设备")
    ap.add_argument("--label", help="样本标签，如：哭泣 / 交谈 / 撞击 / 安静")
    ap.add_argument("--seconds", type=float, default=3.0, help="每段录音秒数")
    ap.add_argument("--count", type=int, default=5, help="录几段")
    ap.add_argument("--device", type=int, default=None, help="输入设备编号")
    ap.add_argument("--outdir", default=str(FEEDBACK_DIR), help="输出根目录")
    ap.add_argument("--no-prompt", action="store_true",
                    help="不等回车，倒计时 1 秒后自动开始（方便批量）")
    args = ap.parse_args()

    if args.list:
        list_devices()
        return 0
    if not args.label:
        print("[错误] 需要 --label，例如：--label 哭泣 --seconds 3 --count 5")
        return 1

    import soundfile as sf

    device = args.device
    if device is None:
        import sounddevice as sd
        import stream
        cands = stream._input_candidates()
        if not cands:
            print("[错误] 没有可用输入设备，先跑 --list 检查")
            return 1
        device = cands[0]
        print(f"[设备] 未指定 --device，自动使用 [{device}] "
              f"{sd.query_devices(device)['name']}")

    label_dir = Path(args.outdir) / _safe(args.label)
    label_dir.mkdir(parents=True, exist_ok=True)
    print(f"[输出] {label_dir}")
    print(f"[计划] 录 {args.count} 段，每段 {args.seconds:.1f} 秒，标签「{args.label}」")

    saved = 0
    for i in range(1, args.count + 1):
        if not args.no_prompt:
            try:
                ans = input(f"\n第 {i}/{args.count} 段：准备好后按回车开始（输入 q 退出）：")
            except EOFError:
                ans = ""
            if ans.strip().lower() == "q":
                break
        else:
            time.sleep(1.0)
        try:
            raw, native = record(args.seconds, device=device)
        except Exception as exc:
            print(f"[录音失败] {exc}")
            return 1
        y = resample_to_16k(raw, native).astype(np.float32)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out = label_dir / f"{_safe(args.label)}_{stamp}.wav"
        n = 1
        while out.exists():
            out = out.with_name(out.stem + f"_{n}" + out.suffix)
            n += 1
        sf.write(out, y, SAMPLE_RATE, subtype="PCM_16")
        saved += 1
        warn = ""
        if peak < 0.05:
            warn = "  [警告] 声音太小，建议靠近麦克风重录"
        elif peak > 0.99:
            warn = "  [警告] 可能爆音，建议离远一点"
        print(f"  [完成] {out.name}  峰值 {peak:.3f}  响度 {rms:.4f}{warn}")

    print(f"\n[汇总] 共保存 {saved} 段到 {label_dir}")
    print("下一步：python _tools\\diagnose_samples.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
