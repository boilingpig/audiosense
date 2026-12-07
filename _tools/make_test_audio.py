# -*- coding: utf-8 -*-
"""生成合成自测音频（不依赖真实录音），用于验证阶段0/1 代码是否能跑通。

会在 data/_selftest/ 下生成 5 个 wav，模拟五类声音的声学特征：
    cry       —— 带颤音的谐波音（人声基频 + 泛音 + 频率抖动）
    quarrel   —— 两段交替的高音量带噪人声（模拟抢话）
    impact    —— 静音中的瞬态尖峰（宽带冲击 + 快速衰减）
    machine   —— 稳定周期性的机器嗡鸣（基频 + 谐波 + 幅度调制）
    noise     —— 低响度宽带噪声（负样本）

用法：
    <python> _tools/make_test_audio.py
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import SAMPLE_RATE  # noqa: E402

OUT = ROOT / "data" / "_selftest"
rng = np.random.default_rng(20260101)


def env_tone(freq, dur, sr=SAMPLE_RATE, vibrato=6.0, depth=0.06, amp=0.5):
    """带颤音的谐波音：基频 + 2/3 次泛音。"""
    t = np.arange(int(dur * sr)) / sr
    f = freq * (1 + depth * np.sin(2 * np.pi * vibrato * t))
    phase = 2 * np.pi * np.cumsum(f) / sr
    y = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
    return amp * y / np.max(np.abs(y))


def add_noise(y, level=0.01):
    return y + level * rng.standard_normal(len(y))


def make_cry(dur=3.0):
    """哭声：两段 1.2 秒的呜咽，中间换气停顿。"""
    y = np.zeros(int(dur * SAMPLE_RATE), dtype=np.float32)
    for start in (0.1, 1.6):
        seg = env_tone(420, 1.1, vibrato=5.5, depth=0.08, amp=0.45)
        i = int(start * SAMPLE_RATE)
        y[i:i + len(seg)] += seg
    return add_noise(y, 0.008)


def make_quarrel(dur=3.0):
    """争吵：两个"人"交替说话、音量逐步升高、互相重叠。"""
    y = np.zeros(int(dur * SAMPLE_RATE), dtype=np.float32)
    plan = [(0.0, 0.6, 180, 0.35), (0.5, 0.7, 240, 0.5),
            (1.1, 0.6, 160, 0.55), (1.5, 0.8, 260, 0.75),
            (2.0, 0.9, 200, 0.9)]
    for start, length, freq, amp in plan:
        seg = env_tone(freq, length, vibrato=3.0, depth=0.03, amp=amp)
        seg = add_noise(seg, 0.05)          # 人声的宽带成分
        i = int(start * SAMPLE_RATE)
        y[i:i + len(seg)] += seg
    return add_noise(y, 0.02)


def make_impact(dur=3.0):
    """撞击/掉落：静音背景上的三次瞬态（指数衰减的宽带冲击）。"""
    y = np.zeros(int(dur * SAMPLE_RATE), dtype=np.float32)
    for start, amp in ((0.4, 0.9), (1.5, 0.6), (2.4, 0.75)):
        i = int(start * SAMPLE_RATE)
        n = int(0.25 * SAMPLE_RATE)
        tail = np.exp(-np.arange(n) / (0.02 * SAMPLE_RATE))
        burst = tail * rng.standard_normal(n)
        burst = amp * burst / (np.max(np.abs(burst)) + 1e-9)
        y[i:i + n] += burst
    return add_noise(y, 0.002)


def make_machine(dur=3.0):
    """机器异响：稳定基频 + 谐波 + 轻微幅度调制，模拟风扇/电机嗡鸣。"""
    t = np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE
    y = (np.sin(2 * np.pi * 120 * t) + 0.6 * np.sin(2 * np.pi * 240 * t)
         + 0.3 * np.sin(2 * np.pi * 360 * t))
    y *= 1 + 0.15 * np.sin(2 * np.pi * 7 * t)
    return add_noise(0.3 * y / np.max(np.abs(y)), 0.01)


def make_noise(dur=3.0):
    """负样本：低响度宽带噪声（空调/底噪）。"""
    return 0.03 * rng.standard_normal(int(dur * SAMPLE_RATE))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    makers = {"cry": make_cry, "quarrel": make_quarrel, "impact": make_impact,
              "machine": make_machine, "noise": make_noise}
    for name, fn in makers.items():
        y = np.asarray(fn(), dtype=np.float32)
        y = np.clip(y, -1.0, 1.0)
        path = OUT / f"{name}_99.wav"
        sf.write(path, y, SAMPLE_RATE, subtype="PCM_16")
        rms = float(np.sqrt(np.mean(y ** 2)))
        print(f"[生成] {path.name:<14} 时长 {len(y) / SAMPLE_RATE:.2f}s  "
              f"峰值 {np.max(np.abs(y)):.3f}  响度 {20 * np.log10(rms + 1e-10):.1f} dBFS")
    print(f"\n共生成 {len(makers)} 个自测文件 -> {OUT}")
    print("注意：这是合成数据，只用于验证代码链路，不要混进 data/raw 当训练素材。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
