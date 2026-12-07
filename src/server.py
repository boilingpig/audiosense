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

from config import RAW_DIR, REPORTS_DIR, STATIC_DIR
from infer import load_tagger, resolve_map
from pipeline import RULES
from stream import StreamingDetector, file_blocks, mic_blocks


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
MODEL = {"tagger": None, "labels": None, "label_map": None,
         "cn": "未初始化", "force_fallback": False}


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
            det = StreamingDetector(MODEL["tagger"], MODEL["labels"],
                                    MODEL["label_map"],
                                    force_fallback=MODEL["force_fallback"])
            stop = threading.Event()
            if kind == "replay":
                if not path or not Path(path).exists():
                    raise FileNotFoundError(f"找不到音频文件：{path}")
                src = file_blocks(path, speed, loop=loop)
            else:
                src = mic_blocks()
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
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return JSONResponse({"error": "static/index.html 不存在"}, status_code=500)
    return FileResponse(page, media_type="text/html")


@app.get("/api/status")
async def status():
    snap = SESSION.snapshot()
    return {
        "mode": snap["mode"],
        "kind": snap["kind"],
        "file": snap["file"],
        "events": len(snap["events"]),
        "rules": {k: {"threshold": v["threshold"],
                      "min_duration": v["min_duration"],
                      "cooldown": v["cooldown"], "level": v["level"]}
                  for k, v in RULES.items()},
    }


@app.get("/api/sources")
async def sources():
    """可回放的素材列表（data/raw 下的 wav）。"""
    items = []
    for f in sorted(RAW_DIR.glob("*.wav")):
        try:
            import soundfile as sf
            dur = round(sf.info(str(f)).duration, 2)
        except Exception:
            dur = None
        items.append({"name": f.name, "duration": dur,
                      "class": f.stem.split("_")[0]})
    return {"sources": items, "dir": str(RAW_DIR)}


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
            path = RAW_DIR / name
            if not path.exists():                     # 也允许传绝对路径
                path = Path(name)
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
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fallback-only", action="store_true")
    args = ap.parse_args()

    if not args.fallback_only:
        print("[启动] 加载预训练模型……")
        loaded, err = load_tagger()
        if loaded is None:
            print(f"[警告] 模型不可用（{err}），改用信号处理降级路径")
            MODEL["force_fallback"] = True
        else:
            MODEL["tagger"], MODEL["labels"] = loaded
            MODEL["label_map"], _ = resolve_map(loaded[1], verbose=False)
    MODEL["cn"] = ("PANNs CNN14 + 信号处理融合" if MODEL["tagger"]
                   else "信号处理降级")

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
