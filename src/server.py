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
import csv
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from config import RAW_DIR, REPORTS_DIR, SAMPLE_RATE, STATIC_DIR, UPLOAD_DIR
from infer import load_tagger, resolve_map
from pipeline import RULES
from stream import StreamingDetector, file_blocks, mic_blocks

MAX_UPLOAD_MB = 30          # 上传大小上限
MAX_UPLOAD_SEC = 60.0       # 上传音频时长上限（再长就是批量分析，不该走这个接口）
MIN_UPLOAD_SEC = 1.0
UPLOAD_INDEX = UPLOAD_DIR / "index.csv"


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
    """可回放的素材列表：data/raw 下的素材 + 用户上传的录音。"""
    items = []
    for f in sorted(RAW_DIR.glob("*.wav")):
        try:
            import soundfile as sf
            dur = round(sf.info(str(f)).duration, 2)
        except Exception:
            dur = None
        items.append({"name": f.name, "duration": dur,
                      "class": f.stem.split("_")[0], "group": "raw"})
    for f in sorted(UPLOAD_DIR.glob("*.wav")):
        try:
            import soundfile as sf
            dur = round(sf.info(str(f)).duration, 2)
        except Exception:
            dur = None
        items.append({"name": f"uploads/{f.name}", "duration": dur,
                      "class": "upload", "group": "upload"})
    return {"sources": items, "dir": str(RAW_DIR)}


# ---------------------------------------------------------------- 上传并识别
def _analyze_upload(raw: bytes, filename: str, label: str) -> dict:
    """用户上传的录音：保存 -> 离线识别 -> 返回事件（同步函数，在线程池里跑）。"""
    import librosa
    import numpy as np
    import soundfile as sf
    from pipeline import decide, sliding_inference

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "clip.wav").suffix.lower() or ".wav"
    if suffix not in (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma"):
        suffix = ".wav"
    tmp = UPLOAD_DIR / f".upload_tmp{suffix}"
    tmp.write_bytes(raw)
    try:
        y, _ = librosa.load(str(tmp), sr=SAMPLE_RATE, mono=True)
    finally:
        tmp.unlink(missing_ok=True)
    dur = len(y) / SAMPLE_RATE
    if dur < MIN_UPLOAD_SEC:
        raise ValueError(f"音频太短（{dur:.1f}s），至少需要 {MIN_UPLOAD_SEC:.0f} 秒")
    if dur > MAX_UPLOAD_SEC:
        raise ValueError(f"音频太长（{dur:.1f}s），请裁剪到 {MAX_UPLOAD_SEC:.0f} 秒以内")

    safe = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", Path(filename).stem)[:40] or "clip"
    out = UPLOAD_DIR / f"up_{time.strftime('%Y%m%d_%H%M%S')}_{safe}.wav"
    n = 1
    while out.exists():
        out = out.with_name(out.stem + f"_{n}" + out.suffix)
        n += 1
    sf.write(out, y, SAMPLE_RATE, subtype="PCM_16")

    frames = sliding_inference(y, SAMPLE_RATE, MODEL["tagger"], MODEL["labels"],
                               MODEL["label_map"],
                               force_fallback=MODEL["force_fallback"])
    events = decide(frames, sensitivity=1.0, y=y, sr=SAMPLE_RATE)
    if frames:
        mean_scores = {k: round(float(np.mean([f["scores"][k] for f in frames])), 3)
                       for k in ("cry", "quarrel", "impact", "machine")}
        mode = frames[0]["mode"]
    else:
        mean_scores, mode = {}, "n/a"
    top = max(mean_scores, key=mean_scores.get) if mean_scores else "none"

    # 登记到上传清单
    UPLOAD_INDEX.parent.mkdir(parents=True, exist_ok=True)
    newly = not UPLOAD_INDEX.exists()
    with open(UPLOAD_INDEX, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if newly:
            w.writerow(["time", "file", "original", "label", "duration",
                        "top_type", "top_score", "n_events", "event_types"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), out.name, filename,
                    label or "", round(dur, 2), top,
                    mean_scores.get(top, 0) if mean_scores else 0, len(events),
                    ",".join(e["type"] for e in events)])

    return {
        "file": out.name, "duration": round(dur, 2), "label": label or "",
        "mode": mode, "mean_scores": mean_scores, "events": events,
        "audio_url": f"/api/upload_audio/{out.name}",
    }


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...), label: str = Form("")):
    """上传一段录音 -> 保存到 data/uploads -> 识别并返回事件。"""
    raw = await file.read()
    if not raw:
        return JSONResponse({"ok": False, "error": "文件为空"}, status_code=400)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse({"ok": False,
                             "error": f"文件超过 {MAX_UPLOAD_MB}MB 上限"},
                            status_code=400)
    try:
        result = await run_in_threadpool(_analyze_upload, raw,
                                         file.filename or "clip.wav", label)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    print(f"[上传] {file.filename} -> {result['file']}  事件 {len(result['events'])} 个")
    return {"ok": True, **result}


@app.get("/api/uploads")
async def uploads_list():
    """最近上传记录（读 data/uploads/index.csv）。"""
    rows = []
    if UPLOAD_INDEX.exists():
        with open(UPLOAD_INDEX, encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    return {"uploads": rows[-50:][::-1]}


@app.get("/api/upload_audio/{name}")
async def upload_audio_file(name: str):
    """回放上传的原始录音（只允许 uploads 目录内的 wav）。"""
    p = (UPLOAD_DIR / Path(name).name)
    if not p.exists() or p.suffix.lower() != ".wav":
        return JSONResponse({"error": "没有这个文件"}, status_code=404)
    return FileResponse(p, media_type="audio/wav")


# ---------------------------------------------------------------- 自定义新类（少样本注册）
def _register_custom(raw: bytes, filename: str, name: str, threshold: float):
    """上传一段录音 → 提取嵌入 → 注册为新类别（同步函数，跑在线程池）。"""
    import librosa
    import soundfile as sf
    import custom_classes as cc

    from pipeline import sliding_inference  # noqa: F401  (确保模块可用)

    if MODEL["tagger"] is None:
        raise ValueError("模型未加载，无法注册新类别")
    name = (name or "").strip()
    if not name:
        raise ValueError("类别名不能为空")
    if len(name) > 24:
        raise ValueError("类别名太长（最多 24 个字符）")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "clip.wav").suffix.lower() or ".wav"
    tmp = UPLOAD_DIR / f".custom_tmp{suffix}"
    tmp.write_bytes(raw)
    try:
        y, _ = librosa.load(str(tmp), sr=SAMPLE_RATE, mono=True)
    finally:
        tmp.unlink(missing_ok=True)
    dur = len(y) / SAMPLE_RATE
    if dur < 2.0:
        raise ValueError(f"录音太短（{dur:.1f}s），注册新类至少需要 2 秒干净录音")
    if dur > MAX_UPLOAD_SEC:
        raise ValueError(f"录音太长（{dur:.1f}s），请裁剪到 {MAX_UPLOAD_SEC:.0f} 秒以内")

    safe = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", Path(filename).stem)[:40] or "sample"
    out = UPLOAD_DIR / f"cls_{safe}_{time.strftime('%H%M%S')}.wav"
    sf.write(out, y, SAMPLE_RATE, subtype="PCM_16")

    embs = cc.embed_windows(y, SAMPLE_RATE, MODEL["tagger"])
    meta = cc.add_class(name, embs, threshold=(threshold if threshold > 0 else None),
                        samples=1)
    return {"ok": True, "class": meta, "windows": int(len(embs)),
            "file": out.name, "duration": round(dur, 2)}


@app.get("/api/custom")
async def custom_list():
    import custom_classes as cc
    return {"classes": cc.list_classes()}


@app.post("/api/custom/add")
async def custom_add(file: UploadFile = File(...), name: str = Form(...),
                     threshold: float = Form(0.0)):
    raw = await file.read()
    if not raw:
        return JSONResponse({"ok": False, "error": "文件为空"}, status_code=400)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse({"ok": False, "error": f"文件超过 {MAX_UPLOAD_MB}MB 上限"},
                            status_code=400)
    try:
        res = await run_in_threadpool(_register_custom, raw,
                                      file.filename or "clip.wav", name, threshold)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    print(f"[自定义类] 注册「{name}」成功（{res['windows']} 个窗口）")
    return res


class CustomNameReq(BaseModel):
    name: str


@app.post("/api/custom/remove")
async def custom_remove(req: CustomNameReq):
    import custom_classes as cc
    ok = cc.remove_class(req.name)
    return {"ok": ok, "error": None if ok else "没有这个类别"}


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
