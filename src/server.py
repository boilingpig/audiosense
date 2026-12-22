# -*- coding: utf-8 -*-
"""阶段 4：FastAPI + WebSocket 服务（网页可实时切换麦克风/回放）

用法：
    python src/server.py                                # 默认麦克风，网页里可随时切换
    python src/server.py --replay data/raw/cry_02.wav   # 启动即回放
    python src/server.py --port 8010 --fallback-only    # 换端口 / 不用模型

然后浏览器打开 http://127.0.0.1:8000 ，页面顶部可切换「麦克风 / 回放」。
"""
import argparse
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backbones import load_backbone
from config import (BACKBONE, DESED_EVAL_DIR, ESC50_DIR, RAW_DIR, REPORTS_DIR,
                    STATIC_DIR)
from infer import resolve_map
from pipeline import RULES
from stream import StreamingDetector, file_blocks, mic_blocks

import archive


class Hub:
    """WebSocket 连接池：检测线程（同步）→ 事件循环（异步）广播。"""

    def __init__(self):
        self.clients = set()
        self.loop = None

    def bind(self):
        self.loop = asyncio.get_running_loop()

    def publish(self, msg):
        if self.loop is None or not self.clients:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(msg), self.loop)

    async def _broadcast(self, msg):
        text = json.dumps(msg, ensure_ascii=False)
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


HUB = Hub()
MODEL = {"backbone": None, "label_map": None, "backbone_kind": BACKBONE,
         "cn": "未初始化", "force_fallback": False}
_SOURCES_CACHE = {"key": None, "val": None}


class Session:
    """当前正在运行的检测会话。切换模式时整体重建（换音源 + 重置判定状态）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.detector = None
        self.thread = None
        self.stop_event = None
        self.kind = "idle"          # mic / replay / idle
        self.file = None

    # ---------------- 生命周期 ----------------
    def start(self, kind, path=None, loop=False, speed=1.0):
        with self._lock:
            self._stop_locked()
            det = StreamingDetector(MODEL["backbone"], MODEL["label_map"],
                                    force_fallback=MODEL["force_fallback"],
                                    backbone_kind=MODEL["backbone_kind"])
            stop = threading.Event()
            if kind == "replay":
                if not path or not Path(path).exists():
                    raise FileNotFoundError(f"找不到音频文件：{path}")
                src = file_blocks(path, speed, loop=loop)
            else:
                src = mic_blocks(device=MODEL.get("device"))
            th = threading.Thread(target=self._worker, args=(src, stop, det),
                                  daemon=True)
            self.detector, self.stop_event, self.thread = det, stop, th
            self.kind = kind
            self.file = Path(path).name if path else None
            th.start()
            HUB.publish({"type": "mode", "kind": self.kind, "file": self.file,
                         "mode": MODEL["cn"], "events": []})
            return self.snapshot()

    def _stop_locked(self):
        if self.stop_event is not None:
            self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        self.detector, self.thread, self.stop_event = None, None, None
        self.kind, self.file = "idle", None

    def stop(self):
        with self._lock:
            self._stop_locked()
            HUB.publish({"type": "mode", "kind": "idle", "file": None,
                         "mode": MODEL["cn"], "events": []})

    # ---------------- 检测线程 ----------------
    def _worker(self, src, stop, det):
        try:
            for block in src:
                if stop.is_set():
                    break
                events, state = det.feed(block)
                if state:
                    HUB.publish({"type": "frame", **state})
                for evt in events:
                    HUB.publish({"type": "event", "event": evt})
                    # 落盘归档：服务重启后历史还在，且能出统计
                    archive.append({**evt, "source": self.kind,
                                    "file": self.file})
                    print(f"[事件] {evt['start']:.2f}s  {evt['label']}  "
                          f"得分 {evt['score']}  等级 {evt['level']}")
        except Exception as exc:
            print(f"[检测线程异常] {exc}")
            HUB.publish({"type": "error", "message": str(exc)})
        finally:
            try:
                src.close()
            except Exception:
                pass

    def snapshot(self):
        det = self.detector
        return {
            "kind": self.kind,
            "file": self.file,
            "mode": MODEL["cn"],
            "events": det.events if det else [],
        }


SESSION = Session()


@asynccontextmanager
async def lifespan(_app):
    HUB.bind()
    print("[服务] WebSocket 广播已就绪")
    yield


app = FastAPI(title="环境音频智能情绪识别系统", lifespan=lifespan)


# ---------------------------------------------------------------- 路由
@app.get("/")
async def index():
    """返回单页界面。

    ⚠️ 必须显式禁缓存：`FileResponse` 默认会带 ETag/Last-Modified，
    浏览器会拿磁盘缓存里的旧页面（实测踩到——改了 index.html 加 8 类事件，
    用户刷新后还是旧的四类界面，看起来像"没改"）。
    这个页面只有 34KB、加载极快，禁缓存零成本，能避免一整类"改了没生效"的困惑。
    """
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return JSONResponse({"error": "static/index.html 不存在"}, status_code=500)
    return FileResponse(
        page, media_type="text/html; charset=utf-8",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/status")
async def status():
    snap = SESSION.snapshot()
    # VAD 是否可用 —— 让用户能在界面上看到"语音过滤"有没有生效
    try:
        import vad
        vad_on = vad.available()
    except Exception:
        vad_on = False
    # 麦克风设备信息 —— 用户能自查"是不是选错了设备"
    try:
        from stream import _DEVICE_INFO
        dev = dict(_DEVICE_INFO)
    except Exception:
        dev = {}
    return {
        "mode": snap["mode"],
        "kind": snap["kind"],
        "file": snap["file"],
        "events": len(snap["events"]),
        "vad": vad_on,
        "mic": dev,
        "rules": {k: {"threshold": v["threshold"],
                      "min_duration": v.get("min_duration", 0),
                      "cooldown": v.get("cooldown", 0),
                      "level": v["level"]}
                  for k, v in RULES.items()},
    }


@app.get("/api/sources")
async def sources():
    """可回放的素材列表（下拉框的数据源）。

    扫三个目录，各有用途：
      1. `data/raw/`              —— 用户自录素材
      2. `data/eval_desed/wav/`   —— DESED 公开评测集（10 类家庭场景）
      3. `data/esc50/wav/<类别>/` —— ESC-50 各业务类别的音频

    为什么必须有第 3 个：DESED 里**没有**哭泣、玻璃破碎、敲门，
    只靠它演示时这四类永远看不到效果，用户会以为功能没做。
    ESC-50 提供了这些类别的样本，把两类数据合起来才能覆盖全部 8 类。
    """
    import soundfile as sf

    # (目录, 分组标签, 是否按子目录分组)
    dirs = [
        (RAW_DIR, "自录素材", False),
        (DESED_EVAL_DIR, "公开评测集 DESED", False),
        (ESC50_DIR, "ESC-50（含哭泣/玻璃/敲门）", True),
    ]
    # 2099 个 wav 逐个 sf.info 约 1s；目录没变就直接用上次结果（前端每次刷新都会调）
    try:
        key = tuple((str(d), d.stat().st_mtime_ns if d.exists() else 0)
                    for d, _, _ in dirs)
    except OSError:
        key = None
    if key is not None and _SOURCES_CACHE["key"] == key:
        return _SOURCES_CACHE["val"]

    items = []
    for d, tag, by_subdir in dirs:
        if not d.exists():
            continue
        if by_subdir:
            # ESC-50 是 wav/<业务类别>/<文件>.wav 的两级结构
            files = sorted(d.rglob("*.wav"))
        else:
            files = sorted(d.glob("*.wav"))
        for f in files:
            try:
                dur = round(sf.info(str(f)).duration, 2)
            except Exception:
                dur = None
            # 类别优先取父目录名（ESC-50），否则取文件名前缀（自录/DESED）
            cls = f.parent.name if by_subdir else f.stem.split("_")[0]
            items.append({
                "name": f.name,
                "path": str(f),
                "duration": dur,
                "class": cls,
                "set": tag,
            })
    val = {"sources": items,
           "dirs": [str(d) for d, _, _ in dirs if d.exists()]}
    _SOURCES_CACHE["key"], _SOURCES_CACHE["val"] = key, val
    return val


@app.get("/api/stats")
async def stats(hours: int = 24):
    """历史事件统计：按类、按小时、按级别。

    数据来自落盘归档（data/events_archive.jsonl），所以**服务重启后历史仍在**。
    """
    return archive.stats(hours=max(1, min(hours, 24 * 30)))


@app.get("/api/timeline")
async def timeline(minutes: int = 60, buckets: int = 30):
    """最近 N 分钟的分钟级事件分布，前端画热力条用。"""
    return archive.timeline(minutes=max(5, min(minutes, 24 * 60)),
                            buckets=max(5, min(buckets, 120)))


@app.get("/api/history")
async def history_archive(limit: int = 200):
    """归档里的历史事件（跨会话）。"""
    rows = archive.load(limit=max(1, min(limit, 5000)))
    return {"events": rows, "count": len(rows)}


@app.post("/api/history/clear")
async def history_clear():
    n = archive.clear()
    return {"ok": True, "deleted": n}


@app.get("/api/events")
async def history():
    return {"events": SESSION.snapshot()["events"]}


@app.get("/audio/{eid}")
async def audio(eid: int):
    det = SESSION.detector
    if not det or eid < 1 or eid > len(det.events):
        return JSONResponse({"error": "没有这个事件"}, status_code=404)
    for f in (REPORTS_DIR / "clips").glob(f"evt_{eid:04d}_*.wav"):
        return FileResponse(f, media_type="audio/wav")
    return JSONResponse({"error": "音频片段已不存在"}, status_code=404)


class SwitchReq(BaseModel):
    mode: str                 # "mic" | "replay" | "stop"
    file: str | None = None
    loop: bool = True
    speed: float = 1.0


@app.post("/api/switch")
async def switch(req: SwitchReq):
    try:
        if req.mode == "stop":
            SESSION.stop()
            return {"ok": True, "kind": "idle"}
        if req.mode == "replay":
            name = req.file or ""
            # 依次尝试：data/raw、data/eval_desed/wav、原样当作路径
            candidates = [RAW_DIR / name, DESED_EVAL_DIR / name, Path(name)]
            path = next((p for p in candidates if p.exists()), candidates[0])
            snap = SESSION.start("replay", path, loop=req.loop, speed=req.speed)
        else:
            snap = SESSION.start("mic")
        return {"ok": True, "kind": snap["kind"], "file": snap["file"]}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    HUB.clients.add(ws)
    try:
        snap = SESSION.snapshot()
        await ws.send_text(json.dumps({
            "type": "hello", "mode": snap["mode"], "kind": snap["kind"],
            "file": snap["file"], "events": snap["events"],
            "rules": {k: v["level"] for k, v in RULES.items()},
        }, ensure_ascii=False))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        HUB.clients.discard(ws)


# ---------------------------------------------------------------- 启动
def main():
    ap = argparse.ArgumentParser(description="阶段4：网页实时展示")
    ap.add_argument("--replay", help="启动时回放指定 wav（默认用麦克风）")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true", default=False,
                    help="回放循环")
    ap.add_argument("--device", type=int, default=None,
                    help="麦克风设备号（见 python src/record.py list）")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fallback-only", action="store_true")
    ap.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"],
                    help=f"骨干网络（默认 {BACKBONE}）")
    args = ap.parse_args()

    MODEL["backbone_kind"] = args.backbone
    MODEL["device"] = args.device          # v1 解析了 --device 却从未使用（死参数）
    if not args.fallback_only:
        print("[启动] 加载预训练模型……")
        loaded, err = load_backbone(args.backbone)
        if loaded is None:
            print(f"[警告] 模型不可用（{err}），改用信号处理降级路径")
            MODEL["force_fallback"] = True
        else:
            MODEL["backbone"] = loaded
            MODEL["label_map"], _ = resolve_map(loaded.labels(), verbose=False)
    MODEL["cn"] = (f"{MODEL['backbone'].name} + 信号处理融合"
                   if MODEL["backbone"] else "信号处理降级")

    try:
        if args.replay:
            SESSION.start("replay", RAW_DIR / args.replay if not Path(args.replay).is_absolute()
                          else Path(args.replay), loop=args.loop, speed=args.speed)
        else:
            SESSION.start("mic")
    except Exception as exc:
        print(f"[启动音源失败] {exc}")

    print(f"[模式] {MODEL['cn']}")
    print(f"[打开] http://127.0.0.1:{args.port}   （Ctrl+C 退出）\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
