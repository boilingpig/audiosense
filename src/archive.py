# -*- coding: utf-8 -*-
"""事件归档兼容层：历史版本把事件写成 JSONL，现已统一到 SQLite（storage.py）。

保留原有函数签名，供 server.py 等旧调用方无缝使用：
    append(evt) / load(limit) / stats(hours) / timeline(minutes, buckets) / clear()
首次使用时会把旧的 data/events_archive.jsonl 自动迁移进 SQLite。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import storage  # noqa: E402

ARCHIVE = storage.DB_PATH
_MIGRATED = {"done": False}


def _ensure():
    if not _MIGRATED["done"]:
        _MIGRATED["done"] = True
        storage.migrate_legacy_if_needed()


def append(evt: dict):
    _ensure()
    return storage.append_event(evt)


def load(limit: int = 500):
    _ensure()
    return storage.load_events(limit=limit)


def stats(hours: int = 24):
    _ensure()
    return storage.stats(hours=hours)


def timeline(minutes: int = 60, buckets: int = 30):
    _ensure()
    return storage.timeline(minutes=minutes, buckets=buckets)


def clear() -> int:
    _ensure()
    return storage.clear()
