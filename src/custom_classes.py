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
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MODELS_DIR, ROOT, SAMPLE_RATE  # noqa: E402

META_PATH = MODELS_DIR / "custom_classes.json"
CENT_PATH = MODELS_DIR / "custom_centroids.npy"
PROTO_PATH = MODELS_DIR / "custom_prototypes.npz"
MIN_REGISTER_SAMPLES = 3      # 新类至少需要的段数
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


# ---- 每段录音各自的原型（提高多样本时的准确度）----
def _proto_key(key):
    return "p_" + hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


def _load_protos():
    if not PROTO_PATH.exists():
        return {}
    try:
        d = np.load(PROTO_PATH, allow_pickle=False)
        return {k: d[k].astype(np.float32) for k in d.files}
    except Exception:
        return {}


def _save_protos(protos):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROTO_PATH.with_name("custom_prototypes.tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez(fh, **{k: np.asarray(v, dtype=np.float32) for k, v in protos.items()})
    tmp.replace(PROTO_PATH)


def list_classes():
    """返回自定义类别列表（不含向量，供接口/界面用）。"""
    meta, _ = _load()
    out = []
    for m in meta:
        out.append({"key": m["key"], "name": m["name"], "label": m.get("label", m["name"]),
                    "threshold": m.get("threshold", DEFAULT_THRESHOLD),
                    "samples": m.get("samples", 0),
                    "windows": m.get("windows", 0),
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


def add_samples(name, embeddings_list, threshold=None):
    """用多段录音的嵌入注册/追加一个新类。

    embeddings_list: 每段录音的窗口嵌入 (n_windows, D)，列表长度 = 段数。
    新类别至少需要 MIN_REGISTER_SAMPLES 段；已有类别可以继续追加。
    类质心 = 所有样本所有窗口的均值（按窗口数加权）；另外为每段录音保存一个
    样本原型，打分时取"类质心 + 各样本原型"中的最大相似度，样本越多覆盖越全面。
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("类别名不能为空")
    E_list = []
    for e in embeddings_list or []:
        a = _norm(np.asarray(e, dtype=np.float32))
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if a.size:
            E_list.append(a)
    if not E_list:
        raise ValueError("没有可用的嵌入")
    dim = E_list[0].shape[1]
    E_list = [a for a in E_list if a.shape[1] == dim]
    E_all = np.concatenate(E_list, axis=0)
    n_new = len(E_list)
    w_new = int(len(E_all))

    meta, cents = _load()
    if len(cents) and cents.shape[1] != dim:
        raise ValueError(
            f"已有自定义类别的嵌入维度为 {cents.shape[1]}，当前为 {dim}；"
            "切换骨干后请先删除旧的自定义类别")

    key = _key(name)
    protos = _load_protos()
    pk = _proto_key(key)
    idx = next((i for i, m in enumerate(meta) if m["key"] == key), None)
    if idx is None and n_new < MIN_REGISTER_SAMPLES:
        raise ValueError(
            f"新类别至少需要 {MIN_REGISTER_SAMPLES} 段录音（当前 {n_new} 段）")
    if idx is None and len(meta) >= MAX_CLASSES:
        raise ValueError(f"自定义类别已达上限 {MAX_CLASSES}，请先删除一个")

    cent = _norm(E_all.mean(axis=0))
    # 每段录音一个样本原型（段内窗口平均），用于提高多样本时的召回
    new_protos = np.stack([_norm(e.mean(axis=0)) for e in E_list])

    # 自动阈值：从本批样本的窗口与质心相似度分布的低端来定
    sims = E_all @ cent
    auto_thr = float(np.percentile(sims, 15) - 0.05)
    auto_thr = max(0.50, min(0.68, auto_thr))
    user_thr = float(threshold) if threshold and float(threshold) > 0 else None

    if idx is None:
        thr = max(MIN_THRESHOLD, min(0.99, user_thr or auto_thr))
        meta.append({"key": key, "name": name, "label": name,
                     "threshold": round(thr, 3), "samples": n_new,
                     "windows": w_new,
                     "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "color": _color(len(meta))})
        cents = np.vstack([cents, cent[None, :]]) if len(cents) else cent[None, :]
        old_p = protos.get(pk)
        protos[pk] = new_protos if old_p is None or not len(old_p) \
            else np.vstack([old_p, new_protos])
    else:
        old_n = max(1, int(meta[idx].get("samples", 1)))
        old_w = max(1, int(meta[idx].get("windows", old_n)))
        # 合并类质心：按窗口数加权
        cent = _norm((cents[idx] * old_w + cent * w_new) / (old_w + w_new))
        cents[idx] = cent
        meta[idx]["samples"] = old_n + n_new
        meta[idx]["windows"] = old_w + w_new
        if user_thr is not None:
            meta[idx]["threshold"] = round(max(MIN_THRESHOLD, min(0.99, user_thr)), 3)
        meta[idx]["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        old_p = protos.get(pk)
        protos[pk] = new_protos if old_p is None or not len(old_p) \
            else np.vstack([old_p, new_protos])

    _save(meta, cents)
    _save_protos(protos)
    for c in list_classes():
        if c["key"] == key:
            return c
    return list_classes()[-1]


def add_class(name, embeddings, threshold=None, samples=1):
    """兼容旧接口：用一段录音的嵌入注册/追加（samples 参数已不使用）。"""
    return add_samples(name, [embeddings], threshold=threshold)


def remove_class(name):
    key = _key(name)
    meta, cents = _load()
    idx = next((i for i, m in enumerate(meta) if m["key"] == key), None)
    if idx is None:
        return False
    meta.pop(idx)
    cents = np.delete(cents, idx, axis=0) if len(cents) else cents
    _save(meta, cents)
    protos = _load_protos()
    if protos.pop(_proto_key(key), None) is not None:
        _save_protos(protos)
    return True


def _class_sims(e, meta, cents, protos):
    """每个自定义类与窗口嵌入的相似度：取类质心与各样本原型中的最大值。"""
    out = {}
    cent_sims = cents @ e
    for m, s in zip(meta, cent_sims):
        best = float(s)
        p = protos.get(_proto_key(m["key"]))
        if p is not None and len(p) and p.shape[1] == e.shape[0]:
            best = max(best, float(np.max(p @ e)))
        out[m["key"]] = best
    return out


def score(emb):
    """一个窗口嵌入与各自定义类的余弦相似度：{key: 相似度}。"""
    meta, cents = _load()
    if not meta or len(cents) == 0:
        return {}
    e = _norm(np.asarray(emb, dtype=np.float32).reshape(1, -1))[0]
    return _class_sims(e, meta, cents, _load_protos())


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
    自定义类相似度取"类质心 + 各样本原型"的最大值，样本越多覆盖越全面。
    """
    meta, cents = _load()
    e = _norm(np.asarray(emb, dtype=np.float32).reshape(1, -1))[0]
    base = _base_centroids(int(e.shape[0]))
    base_max = float(np.max(base @ e)) if base is not None else 0.0
    sims = {}
    if meta and len(cents) and cents.shape[1] == e.shape[0]:
        sims = _class_sims(e, meta, cents, _load_protos())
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
    a = sub.add_parser("add", help="用多段 wav 注册新类（新类至少 3 段）")
    a.add_argument("name")
    a.add_argument("wav", nargs="+")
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
    emb_list = []
    for path in args.wav:
        y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        emb_list.append(embed_windows(y, sr, backbone))
    try:
        meta = add_samples(args.name, emb_list, threshold=args.threshold)
    except ValueError as exc:
        print(f"注册失败：{exc}")
        return 1
    print(f"已注册/追加 [{meta['name']}]：{meta['samples']} 段录音，"
          f"{sum(len(e) for e in emb_list)} 个窗口，阈值 {meta['threshold']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())