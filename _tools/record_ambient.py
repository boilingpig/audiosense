# -*- coding: utf-8 -*-
"""录制真实环境底噪，用来让模型认识"你这间屋子"。

为什么必须做这件事
------------------
用户反馈"根本无法分辨杂音"，实测误报率 5%——数字看着不高，但**实际感受很差**。
根本原因是：

    训练用的 `none` 类来自 DESED/ESC-50 的公开录音（别人的厨房、别人的办公室），
    与你房间的底噪分布在能量、频谱、混响上都不同。
    模型没见过你的环境，就会把你习以为常的空调声、键盘声当成事件。

这是所有"环境声识别"项目都会遇到的**域偏移（domain shift）**问题。
最有效的解法不是换更大的模型，而是**在目标环境录一段纯粹的底噪**加进负样本。

用法：
    # 录制（按提示操作，30 秒即可）
    python _tools/record_ambient.py --seconds 30

    # 列出设备
    python _tools/record_ambient.py --list

录制要求（很重要，直接决定效果）：
    1. 保持你日常的真实环境状态：空调开着就开着，风扇开着就开着
    2. 不要说话、不要敲键盘、不要走动
    3. 时长 30~60 秒足够（会产生几十个 1 秒窗样本）
    4. 建议录 2~3 段：白天一段、安静时一段（如果有明显的不同状态）

产物：
    data/raw/noise_ambient_01.wav  （16kHz 单声道）
    → 之后跑 build_dataset.py 会自动纳入 none 类
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import RAW_DIR, SAMPLE_RATE  # noqa: E402


def list_devices():
    try:
        import sounddevice as sd
    except ImportError:
        print("[错误] 未安装 sounddevice")
        return 1
    print("可用的输入设备：\n")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            marker = ""
            try:
                if i == sd.default.device[0]:
                    marker = "  ← 默认"
            except Exception:
                pass
            print(f"  [{i:2}] {dev['name']}")
            print(f"       {dev['max_input_channels']} 声道  "
                  f"{int(dev['default_samplerate'])} Hz{marker}")
    return 0


def record(seconds: float, device=None, index: int = 1, max_wait: float = 8.0):
    import soundfile as sf

    try:
        import sounddevice as sd
    except ImportError:
        print("[错误] 未安装 sounddevice")
        return 1

    info = sd.query_devices(device, kind="input")
    native = int(info["default_samplerate"])
    total = int(seconds * native)
    buf = np.zeros(total, dtype=np.float32)
    pos = 0
    stall = {"since": time.time(), "last": -1}

    def callback(indata, frames, time_info, status):
        nonlocal pos
        if status:
            print(f"\n[设备警告] {status}", file=sys.stderr)
        n = min(frames, total - pos)
        if n > 0:
            buf[pos:pos + n] = indata[:n, 0]
            pos += n

    print(f"设备：{info['name']}（{native} Hz）")
    print(f"开始录 {seconds:.0f} 秒环境音……")
    print()
    print("  ⚠️ 现在请保持安静，不要说话、不要敲键盘")
    print("     空调/风扇保持日常状态就好（那正是我们要学的噪声）")
    print()

    with sd.InputStream(samplerate=native, channels=1, dtype="float32",
                        device=device, callback=callback, blocksize=0):
        t0 = time.time()
        while pos < total:
            time.sleep(0.1)
            if pos == stall["last"]:
                if time.time() - stall["since"] > max_wait:
                    print(f"\n[失败] 连续 {max_wait:.0f} 秒收不到音频数据")
                    print("  排查：")
                    print("    1) Windows 设置 → 隐私和安全性 → 麦克风 → "
                          "允许桌面应用访问")
                    print("    2) 关掉占用麦克风的其他程序（会议/录音软件）")
                    print("    3) 换设备：python _tools/record_ambient.py --list")
                    return 1
            else:
                stall["last"] = pos
                stall["since"] = time.time()
            left = max(0.0, seconds - (time.time() - t0))
            done = pos / total
            bar = "█" * int(done * 40)
            # 显示实时电平，让人知道确实在录
            tail = buf[max(0, pos - native // 5):pos]
            lvl = float(np.sqrt(np.mean(tail ** 2))) if tail.size else 0.0
            db = 20 * np.log10(lvl + 1e-10)
            print(f"\r  [{bar:<40}] {left:4.0f}s  电平 {db:6.1f} dBFS",
                  end="", flush=True)
    print()

    if pos == 0:
        print("[失败] 没有录到任何音频")
        return 1

    y = buf[:pos].copy()
    # 重采样到 16kHz
    if native != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(native, SAMPLE_RATE)
        y = resample_poly(y, SAMPLE_RATE // g, native // g).astype(np.float32)

    peak = float(np.abs(y).max()) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    db = 20 * np.log10(rms + 1e-10)

    # 自检：太安静或太响都不合适
    warn = []
    if peak < 0.005:
        warn.append("音量过小（可能是麦克风被静音或权限未开）")
    if peak > 0.98:
        warn.append("可能爆音，建议离麦克风远一点")
    if db < -70:
        warn.append("整体几乎无声，这段录音没有训练价值")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"noise_ambient_{index:02d}.wav"
    if out.exists():
        backup = out.with_suffix(".bak.wav")
        out.rename(backup)
        print(f"  [备份] 旧的同名文件已改名为 {backup.name}")
    sf.write(str(out), y, SAMPLE_RATE, subtype="PCM_16")

    print(f"\n[完成] {out}")
    print(f"       时长 {len(y) / SAMPLE_RATE:.1f}s  "
          f"峰值 {peak:.3f}  平均电平 {db:.1f} dBFS")
    print(f"       约可切出 {max(1, int(len(y) / SAMPLE_RATE * 2))} 个 1 秒窗样本")
    for w in warn:
        print(f"  [警告] {w}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="录制真实环境底噪")
    ap.add_argument("--list", action="store_true", help="列出输入设备")
    ap.add_argument("--seconds", type=float, default=30, help="录制秒数")
    ap.add_argument("--device", type=int, default=None, help="设备编号")
    ap.add_argument("--index", type=int, default=1, help="第几段（文件名序号）")
    args = ap.parse_args()

    if args.list:
        return list_devices()
    return record(args.seconds, args.device, args.index)


if __name__ == "__main__":
    sys.exit(main())
