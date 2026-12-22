# -*- coding: utf-8 -*-
"""SQLite 事件库：事件明细 + 告警聚合（incident）+ 查询/分页/导出 + 统计。

设计：
    sessions  一次检测会话（mic / replay / upload）
    events    每条事件明细（类型、等级、得分、起止、证据 JSON、会话、时间戳）
    incidents 告警聚合：同一类型、同一会话、间隔 <= INCIDENT_GAP_SEC 的事件合并为一次
              （记录次数、总时长、峰值得分、起止时间），用于"告警风暴"折叠与历史回看

全部 SQL 参数化；写操作用模块级 RLock 串行化，WAL 模式提升并发读体验。
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASSES, ROOT  # noqa: E402

DB_PATH = ROOT / "data" / "audiosense.db"
INCIDENT_GAP_SEC = 30.0          # 同类事件间隔 <= 30s 视为同一次告警

_LOCK = threading.RLock()
_INITED = {"path": None, "migrated": False}

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT,
    file TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER,
    type TEXT NOT NULL,
    label TEXT,
    level TEXT,
    score REAL,
    start REAL,
    end REAL,
    duration REAL,
    wall_time TEXT NOT NULL,
    peak_time REAL,
    evidence TEXT,
    color TEXT,
    source TEXT,
    file TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_wall ON events(wall_time);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(type);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER,
    type TEXT NOT NULL,
    label TEXT,
    level TEXT,
    start_wall TEXT NOT NULL,
    end_wall TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    total_duration REAL DEFAULT 0,
    peak_score REAL DEFAULT 0,
    created_at TEXT,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_incidents_start ON incidents(start_wall);
CREATE INDEX IF NOT EXISTS idx_incidents_type ON incidents(type);
"""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db(force: bool = False):
    path = str(DB_PATH)
    if not force and _INITED["path"] == path:
        return
    with _LOCK:
        conn = _connect()
        try:
            conn.executescript(SCHEMA)
            conn.commit()
        finally:
            conn.close()
        _INITED["path"] = path


@contextmanager
def _db():
    init_db()
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------- 会话
def create_session(kind: str, file: str | None = None) -> int:
    with _LOCK, _db() as conn:
        cur = conn.execute(
            "INSERT INTO sessions(kind, file, started_at) VALUES (?,?,?)",
            (kind, file, _now_iso()))
        return int(cur.lastrowid)


def close_session(session_id: int | None):
    if not session_id:
        return
    with _LOCK, _db() as conn:
        conn.execute("UPDATE sessions SET ended_at=? WHERE id=?",
                     (_now_iso(), int(session_id)))


# ---------------------------------------------------------------- 写入 + 聚合
def _parse_wall(wall: str) -> datetime:
    try:
        return datetime.fromisoformat(wall)
    except Exception:
        return datetime.now()


def _row_to_event(row) -> dict:
    d = dict(row)
    ev = d.pop("evidence", None)
    if isinstance(ev, str):
        try:
            d["evidence"] = json.loads(ev)
        except Exception:
            d["evidence"] = {}
    else:
        d["evidence"] = ev or {}
    return d


def append_event(rec: dict, session_id: int | None = None) -> int:
    """写入一条事件并更新对应告警聚合，返回事件 id。"""
    wall = rec.get("wall_time") or _now_iso()
    sid = session_id if session_id is not None else rec.get("session_id")
    ev_type = rec.get("type") or "unknown"
    label = rec.get("label") or CLASSES.get(ev_type, ev_type)
    level = rec.get("level") or "info"
    score = float(rec.get("score") or 0.0)
    start = float(rec.get("start") or 0.0)
    end = float(rec.get("end") or start)
    duration = float(rec.get("duration") or max(0.0, end - start))
    evidence = rec.get("evidence") or {}
    if not isinstance(evidence, str):
        evidence = json.dumps(evidence, ensure_ascii=False)
    with _LOCK, _db() as conn:
        cur = conn.execute(
            "INSERT INTO events(session_id,type,label,level,score,start,end,"
            "duration,wall_time,peak_time,evidence,color,source,file) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, ev_type, label, level, score, start, end, duration, wall,
             rec.get("peak_time"), evidence, rec.get("color"),
             rec.get("source"), rec.get("file")))
        eid = int(cur.lastrowid)

        # ---- 告警聚合：同类型、同会话、与上一条间隔 <= gap 则合并 ----
        q = ("SELECT id, end_wall, count, total_duration, peak_score "
             "FROM incidents WHERE type=? ")
        params = [ev_type]
        if sid is not None:
            q += "AND session_id=? "
            params.append(sid)
        q += "ORDER BY id DESC LIMIT 1"
        last = conn.execute(q, params).fetchone()
        now = _now_iso()
        if last is not None:
            gap = (_parse_wall(wall) - _parse_wall(last["end_wall"])).total_seconds()
        else:
            gap = 1e9
        if last is not None and -5.0 <= gap <= INCIDENT_GAP_SEC:
            new_end = max(last["end_wall"], wall)
            conn.execute(
                "UPDATE incidents SET end_wall=?, count=count+1, "
                "total_duration=total_duration+?, peak_score=MAX(peak_score,?), "
                "level=?, label=?, updated_at=? WHERE id=?",
                (new_end, duration, score, level, label, now, last["id"]))
        else:
            conn.execute(
                "INSERT INTO incidents(session_id,type,label,level,start_wall,"
                "end_wall,count,total_duration,peak_score,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (sid, ev_type, label, level, wall, wall, 1, duration, score,
                 now, now))
        return eid


def migrate_legacy_if_needed():
    """首次使用 SQLite 且库为空时，把旧 data/events_archive.jsonl 导入。"""
    if _INITED.get("migrated"):
        return
    _INITED["migrated"] = True
    legacy = ROOT / "data" / "events_archive.jsonl"
    if not legacy.exists():
        return
    with _db() as conn:
        n = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    if n:
        return
    count = 0
    try:
        for line in legacy.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict) or not rec.get("type"):
                continue
            try:
                append_event(rec)
                count += 1
            except Exception:
                continue
    except Exception:
        return
    if count:
        print(f"[存储] 已从旧 JSONL 迁移 {count} 条事件到 SQLite")


# ---------------------------------------------------------------- 查询 / 导出
def _where(type=None, level=None, since=None, until=None):
    clauses, params = [], []
    if type:
        clauses.append("type=?")
        params.append(type)
    if level:
        clauses.append("level=?")
        params.append(level)
    if since:
        clauses.append("wall_time>=?")
        params.append(since)
    if until:
        clauses.append("wall_time<=?")
        params.append(until)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def query_events(type=None, level=None, since=None, until=None,
                 page: int = 1, page_size: int = 50, order: str = "desc") -> dict:
    page = max(1, int(page or 1))
    page_size = max(1, min(int(page_size or 50), 500))
    order_sql = "ASC" if str(order).lower() == "asc" else "DESC"
    where, params = _where(type, level, since, until)
    with _db() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM events{where}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM events{where} ORDER BY wall_time {order_sql}, id {order_sql} "
            "LIMIT ? OFFSET ?",
            params + [page_size, (page - 1) * page_size]).fetchall()
    pages = max(1, (total + page_size - 1) // page_size)
    return {"total": int(total), "page": page, "page_size": page_size,
            "pages": pages, "items": [_row_to_event(r) for r in rows]}


def load_events(limit: int = 500) -> list[dict]:
    limit = max(1, min(int(limit or 500), 100000))
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_row_to_event(r) for r in reversed(rows)]


def query_incidents(limit: int = 50, type=None, since=None) -> list[dict]:
    limit = max(1, min(int(limit or 50), 500))
    clauses, params = [], []
    if type:
        clauses.append("type=?")
        params.append(type)
    if since:
        clauses.append("end_wall>=?")
        params.append(since)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with _db() as conn:
        rows = conn.execute(
            f"SELECT * FROM incidents{where} ORDER BY end_wall DESC, id DESC LIMIT ?",
            params + [limit]).fetchall()
    return [dict(r) for r in rows]


def export_events_csv(type=None, level=None, since=None, until=None) -> str:
    where, params = _where(type, level, since, until)
    with _db() as conn:
        rows = conn.execute(
            f"SELECT * FROM events{where} ORDER BY wall_time ASC, id ASC",
            params).fetchall()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "wall_time", "session_id", "type", "label", "level",
                "score", "start", "end", "duration", "source", "file", "evidence"])
    for r in rows:
        w.writerow([r["id"], r["wall_time"], r["session_id"], r["type"],
                    r["label"], r["level"], r["score"], r["start"], r["end"],
                    r["duration"], r["source"], r["file"], r["evidence"]])
    return "\ufeff" + buf.getvalue()      # BOM 方便 Excel 打开中文


# ---------------------------------------------------------------- 统计
def stats(hours: int = 24) -> dict:
    cutoff = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
    with _db() as conn:
        rows = conn.execute(
            "SELECT type, level, wall_time FROM events WHERE wall_time>=?",
            (cutoff,)).fetchall()
        inc_count = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE end_wall>=?", (cutoff,)).fetchone()[0]
    by_type, by_level = {}, {}
    by_hour = [0] * 24
    cross = {}
    for r in rows:
        t = r["type"] or "unknown"
        lv = r["level"] or "info"
        by_type[t] = by_type.get(t, 0) + 1
        by_level[lv] = by_level.get(lv, 0) + 1
        cross.setdefault(t, {})
        cross[t][lv] = cross[t].get(lv, 0) + 1
        try:
            by_hour[datetime.fromisoformat(r["wall_time"]).hour] += 1
        except Exception:
            pass
    out_types = {k: by_type.get(k, 0) for k in CLASSES if k != "noise"}
    for k, v in by_type.items():
        if k not in CLASSES:
            out_types[k] = v
    try:
        size = DB_PATH.stat().st_size if DB_PATH.exists() else 0
    except OSError:
        size = 0
    return {
        "hours": hours,
        "total": len(rows),
        "incidents": int(inc_count),
        "by_type": out_types,
        "by_level": by_level,
        "by_hour": by_hour,
        "cross": cross,
        "archive_size": size,
    }


def timeline(minutes: int = 60, buckets: int = 30) -> dict:
    now = datetime.now()
    start = now - timedelta(minutes=minutes)
    width = (now - start) / max(1, buckets)
    with _db() as conn:
        rows = conn.execute(
            "SELECT type, wall_time FROM events WHERE wall_time>=?",
            (start.isoformat(timespec="seconds"),)).fetchall()
    series = {k: [0] * buckets for k in CLASSES if k != "noise"}
    for r in rows:
        k = r["type"]
        if k and k != "noise" and k not in series:
            series[k] = [0] * buckets
    for r in rows:
        try:
            t = datetime.fromisoformat(r["wall_time"])
        except Exception:
            continue
        idx = int((t - start) / width)
        idx = max(0, min(buckets - 1, idx))
        if r["type"] in series:
            series[r["type"]][idx] += 1
    return {"buckets": buckets, "span_minutes": minutes, "series": series,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def clear() -> int:
    with _LOCK, _db() as conn:
        n = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        conn.execute("DELETE FROM events")
        conn.execute("DELETE FROM incidents")
    return int(n)
