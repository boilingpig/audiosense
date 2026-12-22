# -*- coding: utf-8 -*-
"""少样本新类注册（方案 A：嵌入质心 + 余弦相似度）

原理：
    用户上传一段干净录音 → 切成 1 秒窗 → 提当前骨干嵌入（CED 768 维 / PANNs 2048 维）
    → 每窗 L2 归一化后取平均，再归一化，得到这个新类的"质心"
    → 以后的声音与质心的余弦相似度最高且超过阈值，就判为该新类

这是少样本学习里的原型法（Prototype / Nearest-Class-Mean），不需要重训模型。

存储（都在 models/ 下）：
    custom_classes.json  元数据：名字、阈值、样本数、创建时间、颜色
    custom_centroids.npy 质心矩阵 (N, D)，float32，已 L2 归一化（D 随骨干而定）

用法（一般由 server.py 调用）：
    python src/custom_classes.py list
    python src/custom_classes.py add 敲锣 data/raw/xxx.wav --threshold 0.7
    python src/custom_classes.py remove 敲锣
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MODELS_DIR, ROOT, SAMPLE_RATE  # noqa: E402

META_PATH = MODELS_DIR / "custom_classes.json"
CENT_PATH = MODELS_DIR / "custom_centroids.npy"
DEFAULT_THRESHOLD = 0.70
MIN_THRESHOLD = 0.30
MAX_CLASSES = 30

# 与基础类别区分的 key 前缀
PREFIX = "custom:"


def _key(name: str) -> str:
    return PREFIX + name.strip()


def _display(key: str) -> str:
    return key[len(PREFIX):] if key.startswith(PREFIX) else key


def _norm(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (n + 1e-9)


def _load():
    if not META_PATH.exists() or not CENT_PATH.exists():
        return [], np.zeros((0, 0), dtype=np.float32)
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        cents = np.load(CENT_PATH).astype(np.float32)
        if cents.ndim == 1:
            cents = cents.reshape(1, -1)
        if len(meta) != len(cents):
            n = min(len(meta), len(cents))
            meta, cents = meta[:n], cents[:n]
        return meta, cents
    except Exception as exc:
        print(f"[警告] 读取自定义类别失败：{exc}")
        return [], np.zeros((0, 0), dtype=np.float32)


def _save(meta, cents):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # 注意：np.save 给路径字符串会自动补 .npy，所以这里用文件句柄写，
    # 否则临时文件名会变成 xxx.tmp.npy 导致 rename 找不到源文件。
    tmp_c = CENT_PATH.with_name("custom_centroids.tmp.npy")
    with open(tmp_c, "wb") as fh:
        np.save(fh, np.asarray(cents, dtype=np.float32))
    tmp_c.replace(CENT_PATH)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                         encoding="utf-8")


def list_classes():
    """返回自定义类别列表（不含向量，供接口/界面用）。"""
    meta, _ = _load()
    out = []
    for m in meta:
        out.append({"key": m["key"], "name": m["name"], "label": m.get("label", m["name"]),
                    "threshold": m.get("threshold", DEFAULT_THRESHOLD),
                    "samples": m.get("samples", 0),
                    "created_at": m.get("created_at", ""),
                    "color": m.get("color", "#64748b")})
    return out


def has_classes() -> bool:
    meta, cents = _load()
    return len(meta) > 0 and len(cents) == len(meta)


def label_of(key: str):
    for m in list_classes():
        if m["key"] == key:
            return m.get("label", m["name"])
    return None


def rules():
    """给 pipeline 用的判定规则：自定义类默认阈值、持续 1.0s、冷却 10s、提示级。"""
    out = {}
    for m in list_classes():
        out[m["key"]] = {
            "threshold": float(m.get("threshold", DEFAULT_THRESHOLD)),
            "min_duration": 0.5,
            "cooldown": 10.0,
            "level": "info",
            "label": m.get("label", m["name"]),
            "color": m.get("color", "#64748b"),
        }
    return out


def embed_windows(y, sr, backbone, batch=8):
    """把一段音频切成 1 秒窗（步长 0.5 秒），返回每窗的骨干嵌入。

    统一在 16kHz 下切窗，再交给骨干（CED 原生 16k / PANNs 内部重采样）。跳过静音窗。
    """
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    n_win, n_hop = int(SAMPLE_RATE * 1.0), int(SAMPLE_RATE * 0.5)
    segs, energies = [], []
    for start in range(0, len(y) - n_win + 1, n_hop):
        seg = y[start:start + n_win]
        e = float(np.sqrt(np.mean(seg ** 2)))
        segs.append(seg.astype(np.float32))
        energies.append(e)
    if not segs:
        raise ValueError("音频太短：至少需要 1 秒")
    energies = np.array(energies)
    keep = energies > max(energies.max() * 0.10, 1e-4)
    if keep.sum() == 0:
        keep = np.ones(len(segs), dtype=bool)
    segs = [s for s, k in zip(segs, keep) if k]

    embs = []
    for i in range(0, len(segs), batch):
        b = np.stack(segs[i:i + batch])
        embs.append(np.asarray(backbone.embed(b), dtype=np.float32))
    return np.concatenate(embs, axis=0)


def add_class(name, embeddings, threshold=None, samples=1):
    """用一组嵌入注册/更新一个新类，返回其元数据。"""
    name = name.strip()
    if not name:
        raise ValueError("类别名不能为空")
    E = _norm(np.asarray(embeddings, dtype=np.float32))
    if E.ndim == 1:
        E = E.reshape(1, -1)
    meta, cents = _load()
    if len(cents) and cents.shape[1] != E.shape[1]:
        raise ValueError(
            f"已有自定义类别的嵌入维度为 {cents.shape[1]}，当前为 {E.shape[1]}；"
            "切换骨干后请先删除旧的自定义类别")
    cent = _norm(E.mean(axis=0))
    key = _key(name)
    # 从本样本自算一个建议阈值：同类窗与质心的相似度偏低的那一端
    sims = E @ cent
    auto_thr = float(np.percentile(sims, 15) - 0.05)
    # 实测：未见过的同类样本与质心相似度多在 0.6~0.9，
    # 不同类也能到 0.55~0.73，所以范围压在 0.50~0.68，并且靠"相对判断"兜底。
    auto_thr = max(0.50, min(0.68, auto_thr))
    thr = float(threshold) if threshold and threshold > 0 else auto_thr
    thr = max(MIN_THRESHOLD, min(0.99, thr))

    idx = next((i for i, m in enumerate(meta) if m["key"] == key), None)
    if idx is None:
        if len(meta) >= MAX_CLASSES:
            raise ValueError(f"自定义类别已达上限 {MAX_CLASSES}，请先删除一个")
        meta.append({"key": key, "name": name, "label": name,
                     "threshold": round(thr, 3), "samples": int(samples),
                     "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "color": _color(len(meta))})
        cents = np.vstack([cents, cent[None, :]]) if len(cents) else cent[None, :]
    else:
        # 合并：按样本数加权平均后归一化
        old_n = max(1, int(meta[idx].get("samples", 1)))
        cent = _norm((cents[idx] * old_n + cent * samples) / (old_n + samples))
        cents[idx] = cent
        meta[idx]["samples"] = old_n + int(samples)
        meta[idx]["threshold"] = round(thr, 3)
        meta[idx]["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save(meta, cents)
    for c in list_classes():
        if c["key"] == key:
            return c
    return list_classes()[-1]


def remove_class(name):
    key = _key(name)
    meta, cents = _load()
    idx = next((i for i, m in enumerate(meta) if m["key"] == key), None)
    if idx is None:
        return False
    meta.pop(idx)
    cents = np.delete(cents, idx, axis=0) if len(cents) else cents
    _save(meta, cents)
    return True


def score(emb):
    """一个窗口嵌入与各自定义类的余弦相似度：{key: 相似度}。"""
    meta, cents = _load()
    if not meta or len(cents) == 0:
        return {}
    e = _norm(np.asarray(emb, dtype=np.float32).reshape(1, -1))[0]
    sims = cents @ e
    return {m["key"]: float(s) for m, s in zip(meta, sims)}


# ---- 基础类质心（用于相对判断）：按嵌入维度选择对应文件 ----
# CED 768 维：9 类（8 事件 + none）；PANNs 2048 维：5 类（旧对照）
BASE_CENT_FILES = {
    768: MODELS_DIR / "base_centroids_ced.npy",
    2048: MODELS_DIR / "base_centroids.npy",
}
BASE_CENT_PATH = BASE_CENT_FILES[2048]     # 兼容旧引用
_BASE_CACHE = {}


def _base_centroids(dim: int):
    if dim in _BASE_CACHE:
        return _BASE_CACHE[dim]
    arr = None
    path = BASE_CENT_FILES.get(int(dim))
    if path is not None and path.exists():
        try:
            a = np.load(path).astype(np.float32)
            if a.ndim == 2 and a.shape[1] == int(dim):
                arr = a
        except Exception:
            arr = None
    _BASE_CACHE[int(dim)] = arr
    return arr


def relative_margin() -> float:
    """自定义类必须比最像的基础类还像多少（余弦相似度余量），见 rules.json。"""
    try:
        import policy
        cfg, _ = policy.load_config()
        return float((cfg.get("custom") or {}).get("relative_margin", 0.003))
    except Exception:
        return 0.003


def score_relative(emb):
    """返回 (自定义类相似度 {key: sim}, 基础类最大相似度 float)。

    CED 嵌入有明显各向异性：任意两段音频余弦相似度都在 0.95~0.98，
    绝对阈值区分不开，必须相对判断——新类必须比"最像的基础类"还像，才算命中。
    基础类质心按嵌入维度加载（CED 768 / PANNs 2048），维度不匹配时 base_max=0。
    """
    meta, cents = _load()
    e = _norm(np.asarray(emb, dtype=np.float32).reshape(1, -1))[0]
    base = _base_centroids(int(e.shape[0]))
    base_max = float(np.max(base @ e)) if base is not None else 0.0
    sims = {}
    if meta and len(cents) and cents.shape[1] == e.shape[0]:
        sims = {m["key"]: float(s) for m, s in zip(meta, cents @ e)}
    return sims, base_max


def _color(i):
    palette = ["#14b8a6", "#f97316", "#a3e635", "#e879f9", "#38bdf8",
               "#facc15", "#fb7185", "#4ade80"]
    return palette[i % len(palette)]


# ---------------------------------------------------------------- 命令行
def main():
    ap = argparse.ArgumentParser(description="自定义类别管理")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="列出所有自定义类别")
    a = sub.add_parser("add", help="用一段 wav 注册新类")
    a.add_argument("name")
    a.add_argument("wav")
    a.add_argument("--threshold", type=float, default=None)
    r = sub.add_parser("remove", help="删除一个自定义类")
    r.add_argument("name")
    args = ap.parse_args()

    if args.cmd == "list":
        for c in list_classes():
            print(f"  {c['name']:<12} 阈值 {c['threshold']}  样本 {c['samples']}  "
                  f"创建 {c['created_at']}")
        if not list_classes():
            print("  （还没有自定义类别）")
        return 0
    if args.cmd == "remove":
        ok = remove_class(args.name)
        print("已删除" if ok else "没有这个类别")
        return 0

    import librosa

    from backbones import load_backbone

    backbone, err = load_backbone()
    if backbone is None:
        print(f"模型不可用：{err}")
        return 1
    y, sr = librosa.load(args.wav, sr=SAMPLE_RATE, mono=True)
    embs = embed_windows(y, sr, backbone)
    meta = add_class(args.name, embs, threshold=args.threshold,
                     samples=1)
    print(f"已注册 [{meta['name']}]：{len(embs)} 个窗口，阈值 {meta['threshold']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
