"""
阶段 1：音频特征分析与出图（报告素材都从这里来）

用法：
    python src/features.py data/raw/cry_01.wav                  # 单文件：波形 + 梅尔谱
    python src/features.py data/raw/impact_*.wav                # 多个文件各出一张
    python src/features.py --grid impact data/raw/impact_*.wav  # 对比图（多文件一张大图）

输出：reports/figs/*.png
同时会在终端打印每个文件的"特征指纹"：时长、响度、谱质心、过零率、瞬态次数。
验收标准：能一眼看出哭声（连续谐波）、争吵（人声密集）、掉落（尖峰+快速衰减）、
          机器异响（稳定周期性）在梅尔谱上的差别。
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不弹窗，直接存图片
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (FEATURE_HOP, FIGS_DIR, FMAX, FMIN, N_FFT, N_MELS,  # noqa: E402
                    SAMPLE_RATE)

# 让图里的中文能正常显示（Windows 自带微软雅黑）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_audio(path: Path):
    import librosa

    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return y, sr


def specshow(S_db, sr, ax):
    """画梅尔谱。librosa 0.10 前后对 fmin/fmax 参数支持不一致，这里自动降级。"""
    import librosa.display

    try:
        return librosa.display.specshow(S_db, sr=sr, hop_length=FEATURE_HOP,
                                        x_axis="time", y_axis="mel",
                                        fmin=FMIN, fmax=FMAX, ax=ax, cmap="magma")
    except TypeError:
        return librosa.display.specshow(S_db, sr=sr, hop_length=FEATURE_HOP,
                                        x_axis="time", y_axis="mel",
                                        ax=ax, cmap="magma")


def analyze(y, sr):
    """算一组统计量：这些数字写进报告，比"效果不错"有说服力得多。"""
    import librosa

    if y.size == 0:
        return {}
    rms = float(np.sqrt(np.mean(y ** 2)))
    dbfs = 20 * np.log10(rms + 1e-10)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    zcr = librosa.feature.zero_crossing_rate(y).mean()
    # 瞬态（撞击/掉落）检测：帧能量超过整体中位数 3 倍、是局部极大值，
    # 且绝对响度高于 -45dBFS（否则安静房间里的呼吸声、鼠标声也会被算成瞬态）
    frame = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=FEATURE_HOP)[0]
    med = float(np.median(frame)) + 1e-10
    peaks = []
    for i in range(1, len(frame) - 1):
        level_db = 20 * np.log10(float(frame[i]) + 1e-10)
        if (frame[i] > 3 * med and level_db > -45.0
                and frame[i] >= frame[i - 1] and frame[i] > frame[i + 1]):
            peaks.append(i * FEATURE_HOP / sr)
    # 相邻峰太近的合并成一个
    merged = []
    for t in peaks:
        if not merged or t - merged[-1] > 0.3:
            merged.append(t)
    return {
        "时长(s)": len(y) / sr,
        "响度(dBFS)": dbfs,
        "峰值": float(np.max(np.abs(y))),
        "谱质心(Hz)": float(cent),
        "过零率": float(zcr),
        "瞬态次数": len(merged),
        "瞬态时刻(s)": [round(t, 2) for t in merged[:10]],
    }


def plot_one(path: Path, y, sr, outdir: Path):
    import librosa
    import librosa.display

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                       hop_length=FEATURE_HOP, n_mels=N_MELS,
                                       fmin=FMIN, fmax=FMAX)
    S_db = librosa.power_to_db(S, ref=np.max)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    t = np.arange(len(y)) / sr
    axes[0].plot(t, y, linewidth=0.6, color="#2b6cb0")
    axes[0].set_ylabel("振幅")
    axes[0].set_title(f"{path.name} — 波形（看音量起伏：掉落是尖峰+快速衰减）")
    axes[0].grid(alpha=0.25)

    img = specshow(S_db, sr, axes[1])
    axes[1].set_title("log-Mel 频谱图（模型的食物）")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{path.stem}_features.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out, S_db


def plot_grid(label: str, items, outdir: Path):
    """多文件对比图：左边波形、右边梅尔谱，一列一个文件。报告里放这张最直观。"""
    import librosa
    import librosa.display

    n = len(items)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.6 * n), squeeze=False)
    for row, (path, y, sr) in enumerate(items):
        axes[row][0].plot(np.arange(len(y)) / sr, y, linewidth=0.6, color="#2b6cb0")
        axes[row][0].set_ylabel(path.stem, fontsize=9)
        if row == 0:
            axes[row][0].set_title("波形")
        axes[row][0].grid(alpha=0.25)
        S_db = librosa.power_to_db(
            librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                           hop_length=FEATURE_HOP, n_mels=N_MELS,
                                           fmin=FMIN, fmax=FMAX), ref=np.max)
        specshow(S_db, sr, axes[row][1])
        if row == 0:
            axes[row][1].set_title("log-Mel 频谱图")
    fig.suptitle(f"类别对比：{label}", fontsize=13)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"grid_{label}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description="阶段1：音频特征分析与出图")
    p.add_argument("files", nargs="+", help="wav 文件路径，支持通配符")
    p.add_argument("--grid", metavar="LABEL",
                   help="多文件合并成一张对比图，LABEL 是图标题（如 cry/impact）")
    p.add_argument("--outdir", default=str(FIGS_DIR), help="图片输出目录")
    args = p.parse_args()

    outdir = Path(args.outdir)
    files = [Path(f) for f in args.files]
    missing = [f for f in files if not f.exists()]
    if missing:
        for f in missing:
            print(f"[错误] 找不到文件：{f}")
        return 1

    loaded = []
    for f in files:
        y, sr = load_audio(f)
        loaded.append((f, y, sr))
        stats = analyze(y, sr)
        print(f"\n=== {f.name} ===")
        for k, v in stats.items():
            print(f"  {k}: {v}")

    if args.grid:
        out = plot_grid(args.grid, loaded, outdir)
        print(f"\n[完成] 对比图 -> {out}")
    else:
        for f, y, sr in loaded:
            out, _ = plot_one(f, y, sr, outdir)
            print(f"[完成] {out}")

    print("\n下一步：把这几个数字和图片记进报告，然后跑 src/slice_windows.py 做切片。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
