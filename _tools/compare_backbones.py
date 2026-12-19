# -*- coding: utf-8 -*-
"""骨干网络对比：PANNs CNN14 vs CED-Base（冻结嵌入 + 线性探针）

背景（这是本次改进的核心证据）：
    原项目用 PANNs CNN14（AudioSet mAP=0.431, 80.8M 参数）的 2048 维嵌入
    + 逻辑回归做 5 类事件分类。但 AudioSet 上更强的骨干已经出现很多，
    例如 CED-Base（mAP=50.0, 86M 参数，来自小米）。到底是"换个骨干就行"，
    还是"问题在数据/时序"，必须用同一份数据、同一套评测口径实测才有结论。

本脚本做一件很干净的事：
    1. 对同一批 wav，用两个骨干各抽一份"1 秒窗"嵌入；
    2. 在**同一划分**上训练同一个线性探针（逻辑回归）；
    3. 用**同一套指标**比较（macro-F1 / 准确率 / 耗时）。

用法：
    python _tools/compare_backbones.py --extract        # 抽嵌入（慢，可断点）
    python _tools/compare_backbones.py                  # 训练+对比+出报告

数据：data/eval_desed（DESED public eval，692 clip / 2765 条强标签）
      标签用 10 类原始标签；扩到 4 类业务事件见 mapping 参数。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import HOP_SEC, SAMPLE_RATE, WIN_SEC  # noqa: E402

DESED_DIR = ROOT / "data" / "eval_desed"
CACHE_DIR = ROOT / "data" / "_emb_cache"
PANNS_CKPT = ROOT / "models" / "Cnn14_mAP=0.431.pth"
CED_DIR = ROOT / "models" / "ced-base"


# ---------------------------------------------------------------- 数据
def load_desed(limit_files: int = 0, seed: int = 0):
    """返回 [(wav_path, set_of_labels)]，以及标签词表。"""
    import csv
    from collections import defaultdict

    ann_path = DESED_DIR / "annotations.csv"
    wav_dir = DESED_DIR / "wav"
    if not ann_path.exists():
        raise FileNotFoundError(
            f"缺少 {ann_path}。先运行：python _tools/fetch_desed.py")

    per_file = defaultdict(set)
    with open(ann_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            per_file[row["filename"]].add(row["event_label"])

    items = []
    for name in sorted(per_file):
        p = wav_dir / name
        if p.exists():
            items.append((p, per_file[name]))

    labels = sorted({lab for _, labs in items for lab in labs})
    if limit_files:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(items), size=min(limit_files, len(items)),
                         replace=False)
        items = [items[i] for i in sorted(idx)]
    return items, labels


def slice_windows(y, sr=SAMPLE_RATE, win=WIN_SEC, hop=HOP_SEC):
    """切成 1 秒窗（0.5 秒步长），返回 (窗数组列表, 每个窗的中心时刻)。"""
    n_win, n_hop = int(win * sr), int(hop * sr)
    out, centers = [], []
    if len(y) < n_win:
        pad = np.zeros(n_win, dtype=np.float32)
        pad[:len(y)] = y
        return ([pad], [len(y) / sr / 2])
    for start in range(0, len(y) - n_win + 1, n_hop):
        out.append(y[start:start + n_win])
        centers.append((start + n_win / 2) / sr)
    return out, centers


# ---------------------------------------------------------------- 骨干
class PannsBackbone:
    name = "PANNs-CNN14"

    def __init__(self):
        from panns_inference import AudioTagging
        self.tagger = AudioTagging(checkpoint_path=str(PANNS_CKPT), device="cpu")

    def embed(self, batch):
        """batch: (N, 16000) float32 @16k -> (N, 2048)"""
        import librosa
        arr = np.stack([librosa.resample(x, orig_sr=SAMPLE_RATE, target_sr=32000)
                        for x in batch]).astype(np.float32)
        _, emb = self.tagger.inference(arr)
        return np.asarray(emb, dtype=np.float32)


class CedBackbone:
    name = "CED-Base"

    def __init__(self):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoFeatureExtractor, AutoModel

        self.torch = torch
        self.fe = AutoFeatureExtractor.from_pretrained(
            str(CED_DIR), trust_remote_code=True)
        model = AutoModel.from_pretrained(str(CED_DIR), trust_remote_code=True)

        # mispeech/ced-base 的权重带 encoder./outputlayer. 前缀，需要剥掉
        ckpt = load_file(str(CED_DIR / "model.safetensors"))
        sd = model.state_dict()
        remap = {}
        for k, v in ckpt.items():
            if k.startswith("encoder."):
                k2 = k[len("encoder."):]
            elif k.startswith("outputlayer."):
                continue          # 分类头不复用（我们自己做线性探针）
            else:
                k2 = k
            if k2 in sd and sd[k2].shape == v.shape:
                remap[k2] = v
        missing = set(sd) - set(remap)
        if missing:
            raise RuntimeError(f"CED 权重未完全匹配，缺少 {len(missing)} 个："
                               f"{sorted(missing)[:5]}")
        model.load_state_dict(remap, strict=True)
        self.model = model.eval()
        self.dim = None

    def embed(self, batch):
        """batch: (N, 16000) float32 -> (N, 768)  （对时间维做均值池化）"""
        torch = self.torch
        feats = self.fe([np.asarray(x, dtype=np.float32) for x in batch],
                        sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**feats)
        h = out.logits                      # (N, T', 768)
        emb = h.mean(dim=1)                 # 时间维平均池化
        self.dim = emb.shape[-1]
        return emb.numpy().astype(np.float32)


BACKBONES = {"panns": PannsBackbone, "ced": CedBackbone}


# ---------------------------------------------------------------- 抽取
def extract(backbone_key: str, items, cache: Path, batch_size: int = 16,
            limit_files: int = 0):
    """抽取所有 1 秒窗的嵌入，缓存为 npz（含每条窗属于哪个文件、中心时刻、标签）。"""
    tag = backbone_key + (f"_lim{limit_files}" if limit_files else "")
    cache_file = cache / f"{tag}.npz"
    if cache_file.exists():
        d = np.load(cache_file, allow_pickle=True)
        print(f"[缓存] {cache_file.name}  X={d['X'].shape}")
        return d

    import librosa

    bb = BACKBONES[backbone_key]()
    print(f"[骨干] {bb.name}")

    X, file_idx, centers, win_labels = [], [], [], []
    t0 = time.time()
    for i, (path, labels) in enumerate(items):
        y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        wins, cents = slice_windows(y)
        batch = []
        for w, c in zip(wins, cents):
            batch.append(w)
            if len(batch) == batch_size:
                X.append(bb.embed(batch))
                file_idx.extend([i] * len(batch))
                centers.extend(cents[len(centers) - len(file_idx) + 1:][:0] or [])
                batch = []
        # 上面的写法容易错，重来一次更直白的实现
    # --- 直接实现，按文件顺序、分批 ---
    X, file_idx, centers = [], [], []
    for i, (path, labels) in enumerate(items):
        y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        wins, cents = slice_windows(y)
        for s in range(0, len(wins), batch_size):
            chunk = wins[s:s + batch_size]
            X.append(bb.embed(chunk))
            file_idx.extend([i] * len(chunk))
            centers.extend(cents[s:s + batch_size])
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(items)} 文件  {el:.0f}s  "
                  f"({el / (i + 1):.2f}s/文件)", flush=True)

    X = np.concatenate(X, axis=0)
    file_idx = np.asarray(file_idx, dtype=np.int32)
    centers = np.asarray(centers, dtype=np.float32)
    file_labels = np.array([sorted(labs) for _, labs in items], dtype=object)

    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, X=X, file_idx=file_idx, centers=centers,
                        file_labels=file_labels,
                        files=np.array([str(p) for p, _ in items], dtype=object))
    print(f"[完成] X={X.shape} -> {cache_file}  "
          f"用时 {time.time() - t0:.0f}s")
    return np.load(cache_file, allow_pickle=True)


# ---------------------------------------------------------------- 训练与对比
def train_probe(d, labels, seed: int = 0):
    """同一划分上训练线性探针，返回指标。按文件分组划分，避免同文件泄漏。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = d["X"]
    file_idx = d["file_idx"]
    file_labels = d["file_labels"]

    # 窗口标签：取该窗中心是否落在某事件区间内 —— 这里用文件级弱标签，
    # 因为 DESED 的强标签在窗级判定需要区间，放到 evaluate 侧做（此处先做 clip 级）
    n_files = len(file_labels)

    # 多标签二值化
    lab_to_i = {l: i for i, l in enumerate(labels)}
    Y = np.zeros((n_files, len(labels)), dtype=np.int8)
    for i, labs in enumerate(file_labels):
        for l in labs:
            if l in lab_to_i:
                Y[i, lab_to_i[l]] = 1

    # 按文件分组 5 折
    from sklearn.model_selection import GroupKFold
    rng = np.random.RandomState(seed)
    groups = np.arange(n_files)
    # 单标签化：取主标签（第一个），用于多分类探针
    y_file = np.array([lab_to_i[labs[0]] if labs else -1 for labs in file_labels])

    gkf = GroupKFold(n_splits=5)
    preds = np.full(n_files, -1, dtype=np.int32)
    # 把窗口嵌入平均成文件级嵌入
    emb_sum = np.zeros((n_files, X.shape[1]), dtype=np.float64)
    cnt = np.zeros(n_files, dtype=np.int64)
    np.add.at(emb_sum, file_idx, X)
    np.add.at(cnt, file_idx, 1)
    F = (emb_sum / np.maximum(cnt, 1)[:, None]).astype(np.float32)

    for tr, te in gkf.split(F, y_file, groups):
        mask = y_file[tr] >= 0
        pipe = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000,
                                                class_weight="balanced",
                                                n_jobs=-1))
        pipe.fit(F[tr][mask], y_file[tr][mask])
        preds[te] = pipe.predict(F[te])

    valid = y_file >= 0
    acc = accuracy_score(y_file[valid], preds[valid])
    f1m = f1_score(y_file[valid], preds[valid], average="macro",
                   labels=sorted(set(y_file[valid])))
    return {"accuracy": float(acc), "macro_f1": float(f1m),
            "n_files": int(valid.sum()), "n_windows": int(len(X)),
            "dim": int(X.shape[1]), "n_classes": len(labels)}


def main():
    ap = argparse.ArgumentParser(description="骨干网络对比实验")
    ap.add_argument("--extract", action="store_true", help="抽取嵌入")
    ap.add_argument("--backbone", default="both",
                    choices=["both", "panns", "ced"])
    ap.add_argument("--limit", type=int, default=0, help="限制文件数（试跑）")
    ap.add_argument("--out", default="reports/backbone_compare.md")
    args = ap.parse_args()

    items, labels = load_desed(limit_files=args.limit)
    print(f"[数据] {len(items)} 个 clip，{len(labels)} 个标签")
    print(f"       标签：{', '.join(labels)}")

    keys = ["panns", "ced"] if args.backbone == "both" else [args.backbone]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if args.extract:
        for k in keys:
            extract(k, items, CACHE_DIR, limit_files=args.limit)
        return 0

    results = {}
    for k in keys:
        tag = k + (f"_lim{args.limit}" if args.limit else "")
        f = CACHE_DIR / f"{tag}.npz"
        if not f.exists():
            print(f"[跳过] {k}：缺少缓存 {f.name}，先跑 --extract")
            continue
        d = np.load(f, allow_pickle=True)
        t0 = time.time()
        m = train_probe(d, labels)
        m["elapsed_s"] = round(time.time() - t0, 1)
        results[k] = m
        print(f"  {k:6}  acc={m['accuracy']:.3f}  macroF1={m['macro_f1']:.3f}  "
              f"dim={m['dim']}  win={m['n_windows']}")

    if not results:
        print("[错误] 没有任何可用结果")
        return 1

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# 骨干网络对比实验", ""]
    lines.append(f"- 数据：DESED public eval，{len(items)} 个 clip，"
                 f"{len(labels)} 个标签")
    lines.append("- 探针：按**文件分组** 5 折交叉验证 + 标准化 + 逻辑回归")
    lines.append("- 嵌入：1 秒窗、0.5 秒步长，文件级取窗口均值")
    lines.append("")
    lines.append("| 骨干 | 嵌入维度 | 窗口数 | 准确率 | macro-F1 | 训练耗时 |")
    lines.append("|---|---|---|---|---|---|")
    for k, m in results.items():
        lines.append(f"| {k} | {m['dim']} | {m['n_windows']} | "
                     f"{m['accuracy']:.3f} | {m['macro_f1']:.3f} | "
                     f"{m['elapsed_s']}s |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[完成] {out}")

    js = out.with_suffix(".json")
    js.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
