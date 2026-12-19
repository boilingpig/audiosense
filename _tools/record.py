"""
阶段 0：录音工具（把麦克风里的声音变成 data/raw/*.wav）

用法：
    python src/record.py list                      # 看有哪些输入设备
    python src/record.py run cry 1 5               # 录第1段"哭泣"，5秒
    python src/record.py run noise 3 10 --device 1 # 指定设备号录10秒

命名规则：<类别>_<序号>.wav，类别用 config.CLASSES 里的 key。
录完会自动转成 16kHz 单声道 PCM16，后续所有脚本都吃这个格式。
"""
import argparse
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CLASSES, RAW_DIR, SAMPLE_RATE  # noqa: E402


def cmd_list():
    """列出所有音频设备，找到你的麦克风编号。"""
    import sounddevice as sd

    print(sd.query_devices())
    print("\n默认输入设备：", sd.query_devices(kind="input")["name"])
    print("提示：如果默认设备不对，把左边的编号填给 --device")


def record(duration: float, device=None, max_wait: float = 5.0):
    """录 duration 秒，返回 (float32 单声道波形, 原始采样率)。

    max_wait：连续多少秒收不到任何音频数据就判定设备异常并报错，
    避免在设备被占用/权限被拒时无限等待（这是真机上很容易踩的坑）。
    """
    import sounddevice as sd

    info = sd.query_devices(device, kind="input")
    native = int(info["default_samplerate"])
    total = int(duration * native)
    buf = np.zeros(total, dtype=np.float32)
    pos = 0
    stall = {"since": time.time(), "last": 0}

    def callback(indata, frames, time_info, status):
        nonlocal pos
        if status:
            print(f"\n[设备警告] {status}", file=sys.stderr)
        n = min(frames, total - pos)
        if n > 0:
            buf[pos:pos + n] = indata[:n, 0]   # indata 形状 (帧数, 声道数)，buf 是 1 维
            pos += n

    print(f"使用设备：{info['name']}（原始采样率 {native} Hz）", flush=True)
    print(f"开始录音 {duration:.1f} 秒，请对着麦克风制造声音……", flush=True)
    with sd.InputStream(samplerate=native, channels=1, dtype="float32",
                        device=device, callback=callback, blocksize=0):
        t0 = time.time()
        while pos < total:
            time.sleep(0.08)
            if pos == stall["last"]:
                if time.time() - stall["since"] > max_wait:
                    raise RuntimeError(
                        f"连续 {max_wait:.0f} 秒没有收到任何音频数据。\n"
                        "     常见原因：麦克风被其他程序独占、Windows 麦克风权限未开启、"
                        "或在受限沙箱里运行（请在自己的终端里执行这条命令）。")
            else:
                stall["last"] = pos
                stall["since"] = time.time()
            tail = buf[max(0, pos - native // 10):pos]
            level = float(np.sqrt(np.mean(tail ** 2))) if tail.size else 0.0
            bar = "#" * int(min(level * 25, 40))
            left = max(0.0, duration - (time.time() - t0))
            print(f"\r剩余 {left:4.1f}s 电平 |{bar:<40}|", end="", flush=True)
    print()
    return buf[:pos].copy(), native


def resample_to_16k(x: np.ndarray, native: int) -> np.ndarray:
    """把任意采样率转成 16kHz。用 resample_poly 比直接抽点干净得多。"""
    if native == SAMPLE_RATE:
        return x
    from scipy.signal import resample_poly

    g = gcd(int(native), SAMPLE_RATE)
    return resample_poly(x, SAMPLE_RATE // g, int(native) // g).astype(np.float32)


def cmd_run(label: str, index: int, duration: float, device=None, force=False,
            max_wait: float = 5.0):
    import soundfile as sf

    if label not in CLASSES:
        print(f"[错误] 类别 '{label}' 不在 config.CLASSES 里：{list(CLASSES)}")
        return 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{label}_{index:02d}.wav"
    if out.exists() and not force:
        print(f"[跳过] {out.name} 已存在。想覆盖请加 --force")
        return 1

    try:
        raw, native = record(duration, device=device, max_wait=max_wait)
    except Exception as exc:  # 麦克风/驱动问题在这里被兜住
        print(f"\n[录音失败] {exc}")
        print("排查：1) python src/record.py list 看设备号  2) 加 --device N 指定麦克风"
              "  3) 检查 Windows 设置→隐私→麦克风 是否允许桌面应用访问"
              "  4) 关掉正在占用麦克风的其他程序（会议软件/录音软件）")
        return 1

    y = resample_to_16k(raw, native)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    if peak < 0.05:
        print("[警告] 声音太小了（峰值 < 0.05），建议重录：麦克风离近点或调大系统音量")
    if peak > 0.99:
        print("[警告] 可能爆音了（削顶），建议重录：离麦克风远一点")

    sf.write(out, y, SAMPLE_RATE, subtype="PCM_16")
    print(f"[完成] 已保存 {out}  时长 {len(y) / SAMPLE_RATE:.2f}s  "
          f"峰值 {peak:.3f}  响度 {rms:.4f}")
    return 0


def main():
    p = argparse.ArgumentParser(description="阶段0：录音工具")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="列出音频设备")

    r = sub.add_parser("run", help="录制一段素材")
    r.add_argument("label", help=f"类别，可选：{list(CLASSES)}")
    r.add_argument("index", type=int, help="第几段，如 1 -> cry_01.wav")
    r.add_argument("duration", type=float, help="录制秒数，建议 5~15")
    r.add_argument("--device", type=int, default=None, help="设备编号（见 list）")
    r.add_argument("--force", action="store_true", help="覆盖同名文件")
    r.add_argument("--max-wait", type=float, default=5.0,
                   help="连续多少秒收不到音频就报错退出（默认 5 秒）")

    args = p.parse_args()
    if args.cmd == "list":
        cmd_list()
        return 0
    return cmd_run(args.label, args.index, args.duration,
                   device=args.device, force=args.force, max_wait=args.max_wait)


if __name__ == "__main__":
    raise SystemExit(main())
