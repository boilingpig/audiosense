# -*- coding: utf-8 -*-
"""事件归档与统计：把"实时监测"变成"可回看的历史"。

为什么需要这个
--------------
v1/v2 的事件只活在内存里（`StreamingDetector.events` 是个 list），
服务一重启就全没了。这对演示和答辩都不利：
  * 没法回答"过去一小时/一天发生了什么"
  * 没法做"事件密度热力图"这类统计展示
  * 关掉页面再打开，历史就断了

本模块把事件落盘成 JSONL（每行一个事件），并提供：
  * `append(evt)`            —— 追加一条
  * `load(limit)`            —— 读最近 N 条
  * `stats(hours)`           —— 统计：总数、按类、按小时分布、按级别
  * `timeline_buckets()`     —— 分钟级时间桶，前端画热力图用

JSONL 而不是 SQLite：单机课程项目，追加写、读全量就够，
且文件可直接用文本编辑器打开给人看（比 .db 更适合答辩展示）。
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "events_archive.jsonl"

_LOCK = threading.Lock()
MAX_BYTES = 8 * 1024 * 1024      # 超过 8MB 就滚动，避免无限增长

# 解析结果缓存：文件没变就不重复读 + 重复 json.loads。
# 归档长到几 MB 时每次 /api/stats 都全量重读会到秒级，缓存后是毫秒级。
_CACHE = {"key": None, "rows": None}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def append(evt: dict) -> None:
    """追加一条事件到归档（线程安全）。

    给事件补两个字段：
      * `wall_time` —— 真实时间戳（evt["start"] 是流内相对秒数，跨会话无法比较）
      * `session`   —— 服务启动时间，用来区分不同演示场次
    """
    rec = dict(evt)
    rec.setdefault("wall_time", _now_iso())
    try:
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            _rotate_if_needed()
            with open(ARCHIVE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _CACHE["key"] = None        # 文件变了，作废缓存
    except Exception:
        # 归档失败绝不能影响主流程
        pass


def _rotate_if_needed() -> None:
    try:
        if ARCHIVE.exists() and ARCHIVE.stat().st_size > MAX_BYTES:
            bak = ARCHIVE.with_suffix(".1.jsonl")
            if bak.exists():
                bak.unlink()
            ARCHIVE.rename(bak)
    except Exception:
        pass


def load(limit: int = 500) -> list[dict]:
    """读最近 limit 条（新的在后）。"""
    if not ARCHIVE.exists():
        return []
    try:
        st = ARCHIVE.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return []
    with _LOCK:
        if _CACHE["key"] == key and _CACHE["rows"] is not None:
            return _CACHE["rows"][-limit:]
    out = []
    try:
        with _LOCK:
            with open(ARCHIVE, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except Exception:
        return []
    with _LOCK:
        _CACHE["key"] = key
        _CACHE["rows"] = out
    return out[-limit:]


def stats(hours: int = 24) -> dict:
    """统计最近 N 小时的事件分布。"""
    from config import CLASSES

    rows = load(limit=20000)
    cutoff = datetime.now() - timedelta(hours=hours)

    recent = []
    for r in rows:
        wt = r.get("wall_time")
        if not wt:
            continue
        try:
            if datetime.fromisoformat(wt) >= cutoff:
                recent.append(r)
        except ValueError:
            continue

    by_type = Counter(r.get("type") for r in recent)
    by_level = Counter(r.get("level") for r in recent)

    # 按小时聚合（0~23 点），用于画"一天中哪个时段最吵"
    by_hour = [0] * 24
    for r in recent:
        try:
            by_hour[datetime.fromisoformat(r["wall_time"]).hour] += 1
        except (KeyError, ValueError):
            pass

    # 按类型 × 级别交叉，前端可以画堆叠条
    cross = defaultdict(Counter)
    for r in recent:
        cross[r.get("type", "?")][r.get("level", "info")] += 1

    by_type_out = {k: by_type.get(k, 0) for k in CLASSES if k != "noise"}
    for k, v in by_type.items():          # 自定义新类
        if k and k not in CLASSES:
            by_type_out[k] = v
    return {
        "hours": hours,
        "total": len(recent),
        "by_type": by_type_out,
        "by_level": dict(by_level),
        "by_hour": by_hour,
        "cross": {k: dict(v) for k, v in cross.items()},
        "archive_size": ARCHIVE.stat().st_size if ARCHIVE.exists() else 0,
    }


def timeline(minutes: int = 60, buckets: int = 30) -> dict:
    """返回最近 N 分钟的分钟级事件计数，供前端画热力条。"""
    rows = load(limit=20000)
    if not rows:
        return {"buckets": buckets, "span_minutes": minutes, "series": {}}

    now = datetime.now()
    span = timedelta(minutes=minutes)
    width = span / buckets

    from config import CLASSES
    series = {k: [0] * buckets for k in CLASSES if k != "noise"}
    for r in rows:                        # 自定义新类也纳入时间线
        k = r.get("type")
        if k and k not in series and k != "noise":
            series[k] = [0] * buckets

    for r in rows:
        wt = r.get("wall_time")
        if not wt:
            continue
        try:
            t = datetime.fromisoformat(wt)
        except ValueError:
            continue
        if t < now - span:
            continue
        idx = int((t - (now - span)) / width)
        idx = max(0, min(buckets - 1, idx))
        k = r.get("type")
        if k in series:
            series[k][idx] += 1

    return {"buckets": buckets, "span_minutes": minutes,
            "series": series,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def clear() -> int:
    """清空归档，返回删除的条数。"""
    n = len(load(limit=100000))
    try:
        with _LOCK:
            if ARCHIVE.exists():
                ARCHIVE.unlink()
            _CACHE["key"] = None
    except Exception:
        pass
    return n
