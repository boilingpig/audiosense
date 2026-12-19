# -*- coding: utf-8 -*-
"""把多个公开数据集合并成 8 类事件训练集。

为什么需要这个脚本
------------------
单靠 DESED 只能覆盖 4 类（impact/machine/alarm/water），
哭泣（cry）和争吵（quarrel）在 DCASE 官方数据里根本不存在。
这个脚本把四个来源合成一张统一的清单：

    DESED      -> impact, machine, alarm, water, none   （强标签，已有）
    ESC-50     -> cry, glass, knock, alarm, water, machine, impact, none
    RAVDESS    -> quarrel（用 angry 语音作为代理正样本）
    ScreamDB   -> quarrel（尖叫片段，补充高唤醒人声）

⚠️ 关于 quarrel 的诚实说明（写进报告）
    RAVDESS 的 `angry` 是**演员按剧本表演的愤怒情绪**，不是真实的两人争吵。
    用它训练出来的"争吵"分类器，学到的其实是"高唤醒的负向人声"。
    这是 proxy label，效度有限。报告里必须写明，不能用"识别争吵"来夸大。

用法：
    python _tools/build_dataset.py                # 构建到 data/train_8cls/
    python _tools/build_dataset.py --limit 300    # 每类上限
"""
import argparse
import csv
import io
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import CLASSES, RAW_DIR, SAMPLE_RATE  # noqa: E402

OUT_DIR = ROOT / "data" / "train_8cls"
EVENT_KEYS = ["cry", "quarrel", "impact", "machine",
              "glass", "alarm", "knock", "water"]


def _write_wav(dest: Path, y, sr: int) -> bool:
    """统一写成 16kHz 单声道 PCM16。

    v4 新增**削顶修复**（实测挖出的重要问题）：
    统计各业务类别的峰值，发现大量样本 peak = 1.000（满幅削顶）：

        玻璃破碎  55% 的样本削顶
        敲门      48%
        撞击      10%
        机器异响  10%

    原因是原始数据在混音/转码时饱和失真。削顶会**破坏频谱结构**
    （产生大量高次谐波、原始包络被压平），模型自然认不出来——
    这正是玻璃/敲门 F1 只有 0.74~0.75 的主要原因。

    修法：检测到削顶就整体降增益，把峰值压到 0.85。
    这不能恢复已丢失的波形信息，但能让频谱特征回到模型见过的分布。
    """
    import numpy as np
    import soundfile as sf

    if y is None or len(y) == 0:
        return False
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        y = librosa.resample(y.astype(np.float32), orig_sr=sr,
                             target_sr=SAMPLE_RATE)

    y = np.asarray(y, dtype=np.float32)
    peak = float(np.abs(y).max()) if y.size else 0.0
    if peak >= 0.995:
        # 削顶样本：降增益到 0.85，给 PCM16 转换留余量
        y = y * (0.85 / peak)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), y, SAMPLE_RATE, subtype="PCM_16")
    return True


def _read_wav_bytes(blob: bytes):
    import numpy as np
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
    return np.asarray(y, dtype=np.float32), sr


# ---------------------------------------------------------------- ESC-50
def from_esc50(manifest: Path, limit: int):
    """ESC-50 已经解包好了（fetch_esc50.py），这里只登记。"""
    wav_root = ROOT / "data" / "esc50" / "wav"
    if not manifest.exists():
        print("  [跳过] ESC-50：找不到 manifest，先跑 fetch_esc50.py")
        return []
    rows = []
    with open(manifest, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            src = wav_root / r["our_class"] / r["filename"]
            if src.exists():
                rows.append({"src": src, "label": r["our_class"],
                             "origin": "esc50", "name": r["filename"]})
    # 负样本（none）太多会压垮训练，下采样到和正样本同量级
    pos = [r for r in rows if r["label"] != "none"]
    neg = [r for r in rows if r["label"] == "none"]
    if limit and len(neg) > limit * 3:
        random.Random(0).shuffle(neg)
        neg = neg[: limit * 3]
    print(f"  ESC-50: {len(pos)} 正样本 + {len(neg)} 负样本")
    return pos + neg


# ---------------------------------------------------------------- RAVDESS
def from_ravdess(limit: int):
    """RAVDESS 的 angry / fearful / disgust -> quarrel（代理）。

    只取 vocal_channel == speech，避免把唱歌（song）混进来。
    """
    import pyarrow.parquet as pq

    src_dir = ROOT / "data" / "_ravdess"
    files = sorted(src_dir.glob("*.parquet"))
    if not files:
        print("  [跳过] RAVDESS：未下载")
        return []
    # 用哪些情绪当"争吵"正样本？
    #   angry   —— 核心，高唤醒负向
    #   fearful/disgust —— 也算高唤醒负向，但语义更远，只少量取
    # 保守起见只用 angry，避免把语义搅乱。
    want = {"angry"}
    rows = []
    for pf in files:
        t = pq.read_table(pf, columns=["emotion", "vocal_channel", "audio",
                                       "actor", "gender"])
        for i, r in enumerate(t.to_pylist()):
            if r.get("emotion") not in want:
                continue
            if r.get("vocal_channel") != "speech":
                continue
            blob = (r.get("audio") or {}).get("bytes")
            if not blob:
                continue
            name = f"ravdess_a{r.get('actor')}_{r.get('emotion')}_{i:04d}.wav"
            rows.append({"blob": blob, "label": "quarrel",
                         "origin": "ravdess", "name": name})
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break
    print(f"  RAVDESS: {len(rows)} 条 angry 语音 -> quarrel（代理标签）")
    return rows


# ---------------------------------------------------------------- 尖叫
def from_scream(limit: int):
    """HumanScreamingDetection 的 Yes 段 -> quarrel（补充）。

    只有 20 条，量很小，主要作用是补充"尖叫"这种音色。
    """
    import pyarrow.parquet as pq

    p = ROOT / "data" / "_scream" / "scream.parquet"
    if not p.exists():
        print("  [跳过] Scream：未下载")
        return []
    t = pq.read_table(p, columns=["label", "file", "audio"])
    rows = []
    for i, r in enumerate(t.to_pylist()):
        if r.get("label") != "Yes":
            continue
        blob = (r.get("audio") or {}).get("bytes")
        if not blob:
            continue
        rows.append({"blob": blob, "label": "quarrel", "origin": "scream",
                     "name": f"scream_{i:04d}.wav"})
        if limit and len(rows) >= limit:
            break
    print(f"  Scream: {len(rows)} 条尖叫 -> quarrel")
    return rows


# ---------------------------------------------------------------- DESED
def from_desed(limit: int):
    """DESED 强标签：按事件切片导出（每个事件一条独立 wav）。

    和 `_tools/fetch_desed.py` 拼回整段的做法不同：
    训练分类器时我们要的是"一个片段 = 一个标签"，
    所以这里直接用 parquet 里的事件切片，比从拼接音频里再切更干净。
    """
    import pyarrow.parquet as pq

    src = ROOT / "data" / "_desed_dl" / "parquet"
    files = sorted(src.glob("*.parquet"))
    if not files:
        print("  [跳过] DESED：未下载")
        return []

    # DESED 原生类 -> 本项目类
    mapping = {
        "Dishes": "impact",
        "Vacuum_cleaner": "machine",
        "Blender": "machine",
        "Electric_shaver_toothbrush": "machine",
        "Alarm_bell_ringing": "alarm",
        "Running_water": "water",
    }
    # 这些当负样本
    neg_labels = {"Speech", "Dog", "Cat", "Frying"}

    per_class = Counter()
    rows = []
    for pf in files:
        t = pq.read_table(pf, columns=["event_label", "filename", "onset",
                                       "audio"])
        for r in t.to_pylist():
            raw = r.get("event_label")
            if raw in mapping:
                lab = mapping[raw]
            elif raw in neg_labels:
                lab = "none"
            else:
                continue
            if limit and per_class[lab] >= limit:
                continue
            blob = (r.get("audio") or {}).get("bytes")
            if not blob:
                continue
            name = (f"desed_{raw}_{r['filename'].replace('.wav','')}"
                    f"_{r['onset']:.2f}.wav")
            rows.append({"blob": blob, "label": lab, "origin": "desed",
                         "name": name})
            per_class[lab] += 1
    print(f"  DESED: {len(rows)} 条事件切片 -> {dict(per_class)}")
    return rows


def from_ambient():
    """纳入真实环境噪声（公开噪声库 + 用户自录底噪）作为 none 类。

    为什么这一步对"分辨杂音"最关键（实测依据）
    ------------------------------------------
    用本机麦克风录了 45 秒真实房间底噪，喂给当前模型：

        water   = 1.000   ← 完全误判
        machine = 0.996
        knock   = 0.991

    仅仅因为"模型没见过这个房间的底噪"。这类**域偏移**是环境声识别
    最典型的失败模式，表现为"灵敏度太高、满屏乱报"。

    解法不是调阈值（那会连带压掉真事件），而是让 none 类覆盖
    足够多的真实环境噪声。
    """
    rows = []
    # 1) 公开噪声数据集（已由 fetch_ambient.py 切成 5 秒片段）
    amb_dir = ROOT / "data" / "ambient" / "wav"
    if amb_dir.exists():
        for f in sorted(amb_dir.glob("*.wav")):
            rows.append({"src": f, "label": "none",
                         "origin": "ambient", "name": f.name})
        print(f"  公开环境噪声: {len(rows)} 条")
    else:
        print("  [跳过] 公开噪声：未生成，先跑 fetch_ambient.py")

    # 2) 用户自录底噪（价值最高：就是目标环境）
    user_n = 0
    if RAW_DIR.exists():
        for f in sorted(RAW_DIR.glob("noise_ambient_*.wav")):
            if f.name.endswith(".orig.wav") or f.name.endswith(".bak.wav"):
                continue
            rows.append({"src": f, "label": "none",
                         "origin": "user_ambient", "name": f.name})
            user_n += 1
    if user_n:
        print(f"  用户自录底噪: {user_n} 条（目标环境，价值最高）")
    else:
        print("  [提示] 没有用户自录底噪，建议跑 record_ambient.py")
    return rows


def main():
    ap = argparse.ArgumentParser(description="构建 8 类训练集")
    ap.add_argument("--limit", type=int, default=0,
                    help="每个类别的上限（0=全部）")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    random.seed(2026)
    out = Path(args.out)

    print("[1/3] 收集各数据源……")
    all_rows = []
    all_rows += from_desed(args.limit)
    all_rows += from_esc50(ROOT / "data" / "esc50" / "manifest.csv",
                           args.limit)
    all_rows += from_ravdess(args.limit)
    all_rows += from_scream(args.limit)
    all_rows += from_ambient()

    if not all_rows:
        print("[错误] 没有收集到任何数据")
        return 1

    print(f"\n[2/3] 写出 {len(all_rows)} 条音频……")
    out_wav = out / "wav"
    manifest_rows = []
    for i, r in enumerate(all_rows):
        dest = out_wav / r["label"] / r["name"]
        if not dest.exists():
            try:
                if "blob" in r:
                    y, sr = _read_wav_bytes(r["blob"])
                else:
                    import soundfile as sf
                    y, sr = sf.read(str(r["src"]), dtype="float32")
                if not _write_wav(dest, y, sr):
                    continue
            except Exception as exc:
                print(f"    [跳过] {r['name']}: {exc}")
                continue
        manifest_rows.append({
            "path": str(dest.relative_to(out)),
            "label": r["label"],
            "origin": r["origin"],
        })
        if (i + 1) % 200 == 0:
            print(f"    已写 {i + 1}/{len(all_rows)}", flush=True)

    print(f"\n[3/3] 写清单……")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "origin"])
        w.writeheader()
        w.writerows(manifest_rows)

    cnt = Counter(r["label"] for r in manifest_rows)
    src = Counter(r["origin"] for r in manifest_rows)
    print(f"[完成] {len(manifest_rows)} 条 -> {out}")
    print("\n按业务类别：")
    for k in EVENT_KEYS + ["none"]:
        if cnt.get(k):
            print(f"    {CLASSES.get(k, k):10} {cnt[k]:5} 条")
    print("\n按数据来源：")
    for k, v in src.most_common():
        print(f"    {k:10} {v:5} 条")

    missing = [k for k in EVENT_KEYS if not cnt.get(k)]
    if missing:
        print(f"\n[注意] 这些类别仍然没有数据：{missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
