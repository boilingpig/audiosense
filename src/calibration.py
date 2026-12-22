# -*- coding: utf-8 -*-
"""宿舍/房间环境自校准：学习当前底噪画像，用于自适应阈值与底噪相似度抑制。

为什么需要：
    宿舍里风扇/空调/电脑底噪会被模型零星判成"机器异响 / 水声"（实测底噪里
    单窗得分能冲到 0.99，但中位数只有 0.02）。让用户点一下「学习当前环境」，
    录 8 秒安静底噪，系统记住这间屋子的"底噪指纹"：

      1. 底噪电平（中位数/p90）→ 抬高各类的 min_rms_db 自适应门限
      2. 16 个对数频带的能量分布 → 实时窗与底噪做余弦相似度，
         足够像且电平接近底噪时，压制 machine/water 等持续类得分

存储：
    data/profiles/<name>.json   环境画像
    data/profiles/active.json   当前启用的画像
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT, SAMPLE_RATE  # noqa: E402

PROFILES_DIR = ROOT / "data" / "profiles"
ACTIVE_PATH = PROFILES_DIR / "active.json"

_CACHE = {"key": None, "profile": None}


def _safe_name(name: str) -> str:
    name = (name or "dorm").strip()
    name = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", name)
    return name[:40] or "dorm"


def _cfg():
    try:
        import policy
        cfg, _ = policy.load_config()
        return cfg.get("calibration") or {}
    except Exception:
        return {}


def compute_profile(y, sr: int = SAMPLE_RATE, name: str = "dorm",
                    source: str = "mic") -> dict:
    """从一段音频计算环境底噪画像（1 秒窗 / 0.5 秒步长，取中位数聚合）。"""
    import librosa

    from infer import extract_features

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
    n_win, n_hop = int(SAMPLE_RATE * 1.0), int(SAMPLE_RATE * 0.5)
    if len(y) < n_win:
        raise ValueError(f"环境录音太短（{len(y) / SAMPLE_RATE:.1f}s），至少需要 1 秒")
    feats = []
    for start in range(0, len(y) - n_win + 1, n_hop):
        seg = y[start:start + n_win]
        if float(np.sqrt(np.mean(seg ** 2))) < 1e-6:
            continue
        feats.append(extract_features(seg, SAMPLE_RATE))
    if not feats:
        raise ValueError("环境录音几乎全是静音，无法学习底噪")

    def med(key):
        return float(np.median([f[key] for f in feats]))

    rms = np.array([f["rms_db"] for f in feats], dtype=float)
    band = np.mean([f.get("band_profile", []) for f in feats], axis=0) \
        if feats[0].get("band_profile") else np.zeros(16)
    band = np.asarray(band, dtype=float)
    band = band / (band.sum() + 1e-9)
    keys = ("transient", "peak_db", "flatness", "harmonicity", "low_ratio",
            "speech_ratio", "high_ratio", "flux", "env_cv", "centroid",
            "zcr", "decay")
    profile = {
        "version": 1,
        "name": name,
        "source": source,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": round(len(y) / SAMPLE_RATE, 2),
        "windows": len(feats),
        "rms_db_median": round(float(np.median(rms)), 2),
        "rms_db_p90": round(float(np.percentile(rms, 90)), 2),
        "features": {k: round(med(k), 4) for k in keys},
        "band_profile": [round(float(v), 5) for v in band],
    }
    return profile


def save_profile(profile: dict) -> Path:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    path = PROFILES_DIR / f"{_safe_name(profile['name'])}.json"
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def compute_and_save(y, sr: int, name: str, source: str = "mic") -> dict:
    prof = compute_profile(y, sr, name=name, source=source)
    save_profile(prof)
    return prof


def list_profiles() -> list[dict]:
    if not PROFILES_DIR.exists():
        return []
    out = []
    for p in sorted(PROFILES_DIR.glob("*.json")):
        if p.name == ACTIVE_PATH.name:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({
                "name": d.get("name", p.stem),
                "created_at": d.get("created_at", ""),
                "duration": d.get("duration", 0),
                "windows": d.get("windows", 0),
                "rms_db_median": d.get("rms_db_median", 0),
                "rms_db_p90": d.get("rms_db_p90", 0),
                "source": d.get("source", ""),
            })
        except Exception:
            continue
    return out


def get_profile(name: str):
    path = PROFILES_DIR / f"{_safe_name(name)}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_profile(name: str) -> bool:
    path = PROFILES_DIR / f"{_safe_name(name)}.json"
    if not path.exists():
        return False
    try:
        path.unlink()
    except OSError:
        return False
    active = get_active_name()
    if active and _safe_name(active) == path.stem:
        set_active(None)
    return True


def set_active(name):
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    if name:
        if get_profile(name) is None:
            raise FileNotFoundError(f"找不到环境画像：{name}")
        data = {"name": name, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    else:
        data = {"name": None, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    ACTIVE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    _CACHE["key"] = None
    _CACHE["profile"] = None
    return data


def get_active_name():
    if not ACTIVE_PATH.exists():
        return None
    try:
        return json.loads(ACTIVE_PATH.read_text(encoding="utf-8")).get("name")
    except Exception:
        return None


def get_active_profile():
    """返回当前启用的环境画像（带 mtime 缓存，改 active.json 后自动刷新）。"""
    if not ACTIVE_PATH.exists():
        return None
    try:
        st_a = ACTIVE_PATH.stat()
        name = get_active_name()
        if not name:
            return None
        path = PROFILES_DIR / f"{_safe_name(name)}.json"
        if not path.exists():
            return None
        st_p = path.stat()
        key = (name, st_a.st_mtime_ns, st_p.st_mtime_ns)
        if _CACHE["key"] == key:
            return _CACHE["profile"]
        prof = json.loads(path.read_text(encoding="utf-8"))
        _CACHE["key"], _CACHE["profile"] = key, prof
        return prof
    except Exception:
        return None


def active_summary():
    prof = get_active_profile()
    if not prof:
        return None
    return {
        "name": prof.get("name"),
        "created_at": prof.get("created_at", ""),
        "duration": prof.get("duration", 0),
        "rms_db_median": prof.get("rms_db_median", 0),
        "rms_db_p90": prof.get("rms_db_p90", 0),
        "source": prof.get("source", ""),
    }


def _cosine(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def apply_to_frame(frame: dict, profile: dict | None):
    """按环境画像调整一帧得分，返回 (新 frame, ambient_like)。

    - 计算当前窗 16 频带分布与底噪画像的余弦相似度
    - 相似度 >= 阈值 且 电平接近底噪（<= p90 + margin）→ 判为"像底噪"
    - 像底噪时把 suppress_classes 的得分乘以 suppress_factor
    """
    if not profile:
        return frame, False
    feat = frame.get("features") or {}
    band = feat.get("band_profile")
    base = profile.get("band_profile")
    if not band or not base:
        return frame, False
    cfg = _cfg()
    sim_thr = float(cfg.get("similarity_threshold", 0.97))
    level_margin = float(cfg.get("level_margin_db", 4.0))
    factor = float(cfg.get("suppress_factor", 0.15))
    suppress = cfg.get("suppress_classes") or ["machine", "water"]
    sim = _cosine(band, base)
    rms = float(feat.get("rms_db", -120.0))
    p90 = float(profile.get("rms_db_p90", -60.0))
    ambient_like = bool(sim >= sim_thr and rms <= p90 + level_margin)
    new_scores = dict(frame.get("scores") or {})
    if ambient_like:
        for k in suppress:
            if k in new_scores:
                new_scores[k] = float(new_scores[k]) * factor
    out = dict(frame)
    out["scores"] = new_scores
    out["ambient_like"] = ambient_like
    out["ambient_similarity"] = round(sim, 4)
    return out, ambient_like


def record_mic(seconds: float = 8.0, device=None):
    """从麦克风录一段环境底噪（复用 stream.mic_blocks 的设备探测/重采样）。"""
    from stream import mic_blocks

    need = int(float(seconds) * SAMPLE_RATE)
    chunks = []
    total = 0
    gen = mic_blocks(device=device)
    try:
        for blk in gen:
            b = np.asarray(blk, dtype=np.float32).reshape(-1)
            if b.size == 0:
                continue
            chunks.append(b)
            total += b.size
            if total >= need:
                break
    finally:
        try:
            gen.close()
        except Exception:
            pass
    if not chunks:
        raise RuntimeError("没有录到音频（麦克风不可用）")
    return np.concatenate(chunks)[-need:].astype(np.float32)
