# -*- coding: utf-8 -*-
"""录制真实场景测试音频（针对用户反馈的四个问题）。

用户反馈（宿舍实测）：
    1. 舍友假哭识别不出
    2. 什么都不说也乱跳
    3. 正常说话被识别成争吵
    4. 拍桌子时争吵和哭泣也跳

本工具按场景逐段录，录完自动用 replay_test.py 一起分析。

用法：
    python _tools/record_scenarios.py --list        # 看有哪些场景
    python _tools/record_scenarios.py 3 5           # 录场景 3 和 5
    python _tools/record_scenarios.py all           # 全部录一遍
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

# (编号, 文件名, 秒数, 说明, 操作指引)
SCENARIOS = [
    (1, "01_silence", 15, "宿舍静音（不说话不动）",
     "保持安静，让宿舍背景噪声自然存在"),
    (2, "02_talk", 15, "正常说话",
     "用平常聊天的音量正常说几句话（可以是念课文）"),
    (3, "03_cry_fake", 12, "假哭（模仿哭泣）",
     "模仿哭泣声『呜呜呜』，尽量像一点"),
    (4, "04_cry_real", 12, "真实哭泣（如有婴儿音频则播）",
     "如果身边没有真实哭声，用手机播一段婴儿哭声对着麦克风"),
    (5, "05_knock_table", 12, "拍桌子/敲桌子",
     "用手拍桌面或敲桌子 5~8 下，间隔 0.5 秒左右"),
    (6, "06_keyboard", 12, "键盘打字",
     "正常敲键盘"),
    (7, "07_laugh", 12, "大笑/说话夹杂笑",
     "笑几声，或边说边笑"),
]


def record(seconds, device=None, max_wait=8.0):
    import soundfile as sf

    try:
        import sounddevice as sd
    except ImportError:
        print("[错误] 未安装 sounddevice")
        return None, None

    info = sd.query_devices(device, kind="input")
    native = int(info["default_samplerate"])
    total = int(seconds * native)
    buf = np.zeros(total, dtype=np.float32)
    pos = 0
    stall = {"since": time.time(), "last": -1}

    def cb(indata, frames, t, status):
        nonlocal pos
        if status:
            pass
        n = min(frames, total - pos)
        if n > 0:
            buf[pos:pos + n] = indata[:n, 0]
            pos += n

    with sd.InputStream(samplerate=native, channels=1, dtype="float32",
                        device=device, callback=cb, blocksize=0):
        t0 = time.time()
        while pos < total:
            time.sleep(0.1)
            if pos == stall["last"]:
                if time.time() - stall["since"] > max_wait:
                    print(f"\n  [失败] {max_wait:.0f}s 无音频数据")
                    return None, None
            else:
                stall["last"] = pos
                stall["since"] = time.time()
            left = max(0.0, seconds - (time.time() - t0))
            bar = "█" * int(pos / total * 38)
            tail = buf[max(0, pos - native // 5):pos]
            lvl = float(np.sqrt(np.mean(tail ** 2))) if tail.size else 0.0
            db = 20 * np.log10(lvl + 1e-10)
            print(f"\r  [{bar:<38}] {left:3.0f}s {db:6.1f}dB", end="", flush=True)
    print()

    y = buf[:pos].copy()
    if native != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(native, SAMPLE_RATE)
        y = resample_poly(y, SAMPLE_RATE // g, native // g).astype(np.float32)
    return y, SAMPLE_RATE


def main():
    ap = argparse.ArgumentParser(description="录制真实场景测试音频")
    ap.add_argument("scenarios", nargs="?", default="", help="场景编号，如 3 5 或 all")
    ap.add_argument("--list", action="store_true", help="列出场景")
    ap.add_argument("--device", type=int, default=2, help="输入设备编号")
    args = ap.parse_args()

    if args.list:
        print("可录制的场景：\n")
        for num, name, sec, desc, how in SCENARIOS:
            print(f"  {num}. {desc:<28} {sec:2.0f}s   [{name}.wav]")
            print(f"     → {how}")
        return 0

    if not args.scenarios:
        print("请指定场景编号（如 3 5）或 all。用 --list 查看。")
        return 1

    if args.scenarios.strip().lower() == "all":
        want = [s[0] for s in SCENARIOS]
    else:
        want = [int(x) for x in args.scenarios.replace(",", " ").split()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    for num, name, sec, desc, how in SCENARIOS:
        if num not in want:
            continue
        print(f"\n{'=' * 60}")
        print(f"场景 {num}：{desc}")
        print(f"操作：{how}")
        print(f"时长：{sec} 秒")
        print("=" * 60)
        input("按回车开始录制（Ctrl+C 跳过）…… ")
        y, sr = record(sec, device=args.device)
        if y is None:
            print("  跳过")
            continue
        peak = float(np.abs(y).max())
        rms = float(np.sqrt(np.mean(y ** 2)))
        db = 20 * np.log10(rms + 1e-10)
        out = OUT_DIR / f"{name}.wav"
        sf.write(str(out), y, sr, subtype="PCM_16")
        print(f"  [完成] {out.name}  峰值 {peak:.3f}  电平 {db:.1f} dBFS")
        if peak < 0.002:
            print("  [警告] 几乎没录到声音，检查麦克风")

    print(f"\n[全部完成] 文件在 {OUT_DIR}")
    print("下一步分析：")
    print(f"  python _tools\\replay_test.py {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
