# -*- coding: utf-8 -*-
"""把真实场景录音并入训练集（领域自适应）。

为什么必须这样做
----------------
实测你的宿舍录音跑了完整流程后，发现一个硬事实：

    训练数据里全是"别人的厨房、别人的办公室"
    你房间的拍桌子（低频闷响）、你的说话、你的空调声，模型没见过。

在公开数据集上帧级方案比 1 秒窗强 1.7~15 倍，
但在**你的真实录音**上两套方案都检不出拍桌子——因为音色分布不同。

这是**领域自适应（domain adaptation）**问题，标准的解法就是：
**把目标领域的少量标注数据加入训练**。不需要很多，
每个场景 10~30 秒就能显著改善。

本脚本读取 `data/realtest/` 下按约定命名的录音，切段并入训练集：

    <序号>_<类别>.wav
    例如：05_knock_table.wav  -> 按类映射表决定标签

用法：
    python _tools/add_real_data.py              # 查看会怎么处理
    python _tools/add_real_data.py --apply      # 实际写入训练集
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import SAMPLE_RATE  # noqa: E402

REAL_DIR = ROOT / "data" / "realtest"
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "train_8cls"

# 文件名关键词 -> 业务类别
# 这里的映射是"人判断"的结果，必须准确——错标比不标更糟。
NAME_TO_LABEL = {
    "silence": "none",
    "talk": "none",          # 正常说话 = 无事件（不该报警）
    "laugh": "none",
    "keyboard": "none",
    "cry_fake": "cry",       # 成人假哭 → 哭泣（这是本期要解决的重点）
    "cry_real": "cry",
    "knock_table": "impact",  # 拍桌子 → 撞击
    "knock": "knock",
    "quarrel": "quarrel",
    "glass": "glass",
    "alarm": "alarm",
    "water": "water",
}

# 每段切成多长的子片段（秒）。用 2 秒而非 5 秒：
# 真实场景录音里事件只占一部分，切短一点能让"事件段"和"静音段"分离更干净。
CLIP_SEC = 2.0
# 每类最多从真实录音里取多少个片段（避免真实数据压过公开数据集）
MAX_PER_CLASS = 12


def guess_label(name: str) -> str | None:
    """从文件名猜标签。先精确匹配，再按包含关系。"""
    stem = Path(name).stem.lower()
    # 去掉开头的序号，如 05_knock_table -> knock_table
    parts = stem.split("_", 1)
    key = parts[1] if len(parts) > 1 and parts[0].isdigit() else stem
    if key in NAME_TO_LABEL:
        return NAME_TO_LABEL[key]
    for k, v in NAME_TO_LABEL.items():
        if k in key:
            return v
    return None


def collect():
    """收集所有真实录音及其标签。"""
    items = []
    for d in (REAL_DIR, RAW_DIR):
        if not d.exists():
            continue
        for f in sorted(d.glob("*.wav")):
            if f.name.endswith(".orig.wav") or f.name.endswith(".bak.wav"):
                continue
            lab = guess_label(f.name)
            if lab is None:
                continue
            items.append((f, lab))
    return items


def main():
    ap = argparse.ArgumentParser(description="真实录音并入训练集")
    ap.add_argument("--apply", action="store_true", help="实际写入")
    ap.add_argument("--clip", type=float, default=CLIP_SEC)
    ap.add_argument("--max", type=int, default=MAX_PER_CLASS)
    args = ap.parse_args()

    import soundfile as sf

    items = collect()
    if not items:
        print(f"[错误] {REAL_DIR} / {RAW_DIR} 下没有可用的真实录音")
        print("先录制：python _tools/record_scenarios.py 3 5")
        return 1

    print(f"[收集] {len(items)} 段真实录音")
    by_label = {}
    for f, lab in items:
        by_label.setdefault(lab, []).append(f)
    for lab, fs in by_label.items():
        print(f"    {lab:10} {len(fs)} 段：{[x.name for x in fs]}")

    # 切段
    plan = []
    n_clip = args.clip
    for lab, files in by_label.items():
        want = args.max
        got = 0
        for f in files:
            try:
                y, sr = sf.read(str(f), dtype="float32", always_2d=False)
            except Exception:
                continue
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SAMPLE_RATE:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
                sr = SAMPLE_RATE
            # 电平归一化：真实录音电平偏低（-50dBFS），
            # 与训练数据（-35dBFS）差太多，直接混入会让模型学"电平"而非"音色"
            rms = float(np.sqrt(np.mean(y ** 2))) + 1e-10
            db = 20 * np.log10(rms)
            gain_db = min(-35.0 - db, 24.0)
            y = y * (10 ** (gain_db / 20.0))
            pk = float(np.abs(y).max())
            if pk > 0.9:
                y = y * (0.9 / pk)

            n = int(n_clip * SAMPLE_RATE)
            hop = int(n / 2)
            for k in range(0, max(1, y.size - n + 1), hop):
                if got >= want:
                    break
                seg = y[k:k + n]
                if seg.size < n:
                    seg = np.pad(seg, (0, n - seg.size))

                seg_db = 20 * np.log10(float(np.sqrt(np.mean(seg ** 2))) + 1e-10)

                # ---- 标注策略（这里踩过坑，必须小心）----
                #
                # 第一版把"静音录音"整段都标成 none，结果重训后
                # 静音录音的 15 秒处被误判成「撞击」——因为那段其实有真实声音
                # （实测 -52dBFS，比周围高 9dB，大概是椅子或鼠标声），
                # 却被打上了"无事件"标签，等于教模型"这种声音不是事件"，
                # 但它的音色又很像撞击，于是标注自相矛盾。
                #
                # 现在的策略：
                #   * 标签是 none 的录音 → 只取**真正安静**的片段（< -55dBFS）
                #     那些有杂音起伏的片段直接**丢弃**，不强行标 none
                #   * 标签是事件的录音 → 只取**能量足够**的片段（> -55dBFS）
                #     安静的片段也丢弃（那里面可能没有目标事件）
                if lab == "none":
                    if seg_db > -55.0:
                        continue          # 有杂音起伏的段不标 none
                else:
                    if seg_db < -55.0:
                        continue          # 太安静的段可能不含目标事件

                # 事件类再加一条：片段内要有明显的能量起伏（真的发生了事情），
                # 否则一段平稳的声音不该标成"撞击"
                if lab != "none":
                    fr = int(0.1 * SAMPLE_RATE)
                    m = seg.size // fr
                    if m >= 4:
                        e = np.array([np.sqrt(np.mean(seg[i * fr:(i + 1) * fr] ** 2))
                                      for i in range(m)])
                        crest = float(e.max() / (np.median(e) + 1e-9))
                        if crest < 2.0:
                            continue      # 平稳段不是瞬态事件
                name = f"real_{Path(f).stem}_{k // hop:02d}.wav"
                plan.append((seg, lab, name))
                got += 1
            if got >= want:
                break

    print(f"\n[计划] 生成 {len(plan)} 个片段（每段 {n_clip:.1f}s）")
    cnt = {}
    for seg, lab, name in plan:
        cnt[lab] = cnt.get(lab, 0) + 1
    for lab, c in sorted(cnt.items()):
        print(f"    {lab:10} {c} 段")

    if not args.apply:
        print("\n[dry-run] 加 --apply 实际写入")
        return 0

    # 写入训练集
    out_wav = OUT_DIR / "wav"
    out_wav.mkdir(parents=True, exist_ok=True)
    manifest = OUT_DIR / "manifest.csv"
    written = []
    for seg, lab, name in plan:
        d = out_wav / lab
        d.mkdir(parents=True, exist_ok=True)
        p = d / name
        sf.write(str(p), seg.astype(np.float32), SAMPLE_RATE,
                 subtype="PCM_16")
        written.append({"path": str(Path("wav") / lab / name),
                        "label": lab, "origin": "real_dorm"})

    # 追加进 manifest
    with open(manifest, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "origin"])
        w.writerows(written)

    print(f"\n[完成] 写入 {len(written)} 个片段到 {out_wav}")
    print("下一步重训（帧级 + 1 秒窗都要重训）：")
    print("  python _tools\\train_8cls.py --extract --backbone ced")
    print("  python _tools\\train_8cls.py --train   --backbone ced")
    print("  python _tools\\train_frame_probe.py --extract --backbone ced")
    print("  python _tools\\train_frame_probe.py --train   --backbone ced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
