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
from fastapi import (FastAPI, File, Form, UploadFile, WebSocket,
                     WebSocketDisconnect)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from backbones import load_backbone
from config import (BACKBONE, DESED_EVAL_DIR, ESC50_DIR, RAW_DIR, REPORTS_DIR,
                    SAMPLE_RATE, STATIC_DIR, UPLOAD_DIR)
from infer import EVENT_KEYS, resolve_map
from pipeline import RULES
from stream import (ReplayAudioPlayer, StreamingDetector, file_blocks,
                    mic_blocks)

import archive
import calibration
import policy
import storage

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
        self.session_id = None
        self.player = None          # 回放模式下的外放线程
        self.sound = False

    # ---------------- 生命周期 ----------------
    def start(self, kind, path=None, loop=False, speed=1.0, sound=False):
        with self._lock:
            self._stop_locked()
            if kind == "replay" and (not path or not Path(path).exists()):
                raise FileNotFoundError(f"找不到音频文件：{path}")
            det = StreamingDetector(MODEL["backbone"], MODEL["label_map"],
                                    force_fallback=MODEL["force_fallback"],
                                    backbone_kind=MODEL["backbone_kind"])
            stop = threading.Event()
            player = None
            if kind == "replay":
                src = file_blocks(path, speed, loop=loop)
                if sound:
                    player = ReplayAudioPlayer(path, loop=loop, speed=speed)
                    player.start()
            else:
                src = mic_blocks(device=MODEL.get("device"))
            self.kind = kind
            self.file = Path(path).name if path else None
            self.player = player
            self.sound = bool(sound) if kind == "replay" else False
            self.session_id = storage.create_session(self.kind, self.file)
            th = threading.Thread(target=self._worker, args=(src, stop, det),
                                  daemon=True)
            self.detector, self.stop_event, self.thread = det, stop, th
            th.start()
            HUB.publish({"type": "mode", "kind": self.kind, "file": self.file,
                         "mode": MODEL["cn"], "events": []})
            return self.snapshot()

    def _stop_locked(self):
        if self.stop_event is not None:
            self.stop_event.set()
        if self.player is not None:
            try:
                self.player.stop()
            except Exception:
                pass
            self.player = None
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.session_id is not None:
            try:
                storage.close_session(self.session_id)
            except Exception:
                pass
        self.detector, self.thread, self.stop_event = None, None, None
        self.session_id = None
        self.kind, self.file, self.sound = "idle", None, False

    def stop(self):
        with self._lock:
            self._stop_locked()
            HUB.publish({"type": "mode", "kind": "idle", "file": None,
                         "mode": MODEL["cn"], "events": []})

    # ---------------- 检测线程 ----------------
    def _worker(self, src, stop, det):
        sid = self.session_id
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
                                    "file": self.file, "session_id": sid})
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
            "sound": self.sound,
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
    all_rules = policy.all_rules()
    return {
        "mode": snap["mode"],
        "kind": snap["kind"],
        "file": snap["file"],
        "sound": snap.get("sound", False),
        "events": len(snap["events"]),
        "vad": vad_on,
        "mic": dev,
        "calibration": calibration.active_summary(),
        "rules": {k: {"threshold": v["threshold"],
                      "min_duration": v.get("min_duration", 0),
                      "cooldown": v.get("cooldown", 0),
                      "level": v["level"]}
                  for k, v in all_rules.items()},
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
        (UPLOAD_DIR, "上传录音", False),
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


# ---------------------------------------------------------------- 规则引擎 / 环境校准
@app.get("/api/rules")
async def get_rules():
    """外置规则配置（config/rules.json，支持热加载）。"""
    cfg, mtime = policy.load_config()
    return {"config": cfg, "path": str(policy.RULES_PATH), "mtime": mtime}


@app.post("/api/rules/reload")
async def rules_reload():
    cfg, mtime = policy.reload_rules()
    return {"ok": True, "mtime": mtime, "version": cfg.get("version")}


def _resolve_audio(name: str) -> Path:
    name = str(name or "")
    p = Path(name)
    if p.is_absolute() and p.is_file():
        return p
    for cand in (RAW_DIR / name, DESED_EVAL_DIR / name, ESC50_DIR / name, p):
        if cand.is_file():
            return cand
    if ESC50_DIR.exists():
        for cand in ESC50_DIR.rglob(Path(name).name):
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"找不到音频文件：{name}")


class CalibrateReq(BaseModel):
    name: str = "宿舍"
    seconds: float = 8.0
    file: str | None = None
    activate: bool = True


class ProfileReq(BaseModel):
    name: str | None = None


@app.get("/api/calibration")
async def calibration_info():
    cfg, _ = policy.load_config()
    return {
        "active": calibration.active_summary(),
        "profiles": calibration.list_profiles(),
        "settings": cfg.get("calibration") or {},
    }


@app.post("/api/calibrate")
async def calibrate_env(req: CalibrateReq):
    """学习当前环境底噪：file 指定音频，或从当前麦克风/环形缓冲录 seconds 秒。"""
    try:
        if req.file:
            p = _resolve_audio(req.file)
            import librosa
            y, _ = await run_in_threadpool(librosa.load, str(p),
                                           sr=SAMPLE_RATE, mono=True)
            source = f"file:{p.name}"
        else:
            secs = max(1.0, min(float(req.seconds), 30.0))
            det = SESSION.detector
            need = int(secs * SAMPLE_RATE)
            if SESSION.kind == "mic" and det is not None:
                # 麦克风会话已经在跑：等待环形缓冲里攒够"新鲜"的 secs 秒再取，
                # 不能直接拿旧缓冲瞬间返回（否则界面看起来"刚开始就结束"）。
                start_total = det.total
                deadline = time.time() + secs + 6.0
                while time.time() < deadline:
                    if SESSION.kind != "mic" or SESSION.detector is not det:
                        break
                    if det.total - start_total >= need:
                        break
                    await asyncio.sleep(0.2)
                if det.total - start_total >= need:
                    y = det.ring.tail(secs)
                    source = "mic(live)"
                elif det.total >= need:
                    y = det.ring.tail(secs)
                    source = "mic(ring)"
                else:
                    y = await run_in_threadpool(calibration.record_mic, secs,
                                                MODEL.get("device"))
                    source = "mic"
            else:
                y = await run_in_threadpool(calibration.record_mic, secs,
                                            MODEL.get("device"))
                source = "mic"
        prof = await run_in_threadpool(calibration.compute_and_save,
                                       y, SAMPLE_RATE, req.name, source)
        if req.activate:
            calibration.set_active(prof["name"])
        print(f"[校准] 学习环境「{prof['name']}」：底噪中位 {prof['rms_db_median']} dBFS，"
              f"{prof['windows']} 窗")
        return {"ok": True, "profile": prof,
                "active": calibration.active_summary()}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/calibration/activate")
async def calibration_activate(req: ProfileReq):
    try:
        calibration.set_active(req.name)
        return {"ok": True, "active": calibration.active_summary()}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/calibration/delete")
async def calibration_delete(req: ProfileReq):
    ok = calibration.delete_profile(req.name or "")
    return {"ok": ok, "active": calibration.active_summary()}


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

    frames = sliding_inference(y, SAMPLE_RATE, MODEL["backbone"],
                               MODEL["label_map"],
                               force_fallback=MODEL["force_fallback"],
                               backbone_kind=MODEL["backbone_kind"])
    events = decide(frames, sensitivity=1.0, y=y, sr=SAMPLE_RATE)
    if frames:
        keys = [k for k in frames[0]["scores"] if k != "noise"]
        mean_scores = {k: round(float(np.mean([f["scores"][k] for f in frames])), 3)
                       for k in keys}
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
def _register_custom(raws, filenames, name, threshold):
    """上传多段录音 → 提取嵌入 → 注册/追加为新类别（同步函数，跑在线程池）。

    新类别至少需要 custom_classes.MIN_REGISTER_SAMPLES 段；已有类别可继续追加。
    多段录音会合并成更稳的类质心，并为每段保存一个样本原型用于打分。
    """
    import librosa
    import soundfile as sf
    import custom_classes as cc

    if MODEL["backbone"] is None:
        raise ValueError("模型未加载，无法注册新类别")
    name = (name or "").strip()
    if not name:
        raise ValueError("类别名不能为空")
    if len(name) > 24:
        raise ValueError("类别名太长（最多 24 个字符）")

    existing = {c["name"] for c in cc.list_classes()}
    is_new = name not in existing
    if is_new and len(raws) < cc.MIN_REGISTER_SAMPLES:
        raise ValueError(
            f"新类别至少需要 {cc.MIN_REGISTER_SAMPLES} 段录音（当前 {len(raws)} 段）；"
            "可以点「录音」录满 3 段，或一次选中多个文件")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    emb_list, saved, durs = [], [], []
    for i, (raw, filename) in enumerate(zip(raws, filenames), start=1):
        suffix = Path(filename or "clip.wav").suffix.lower() or ".wav"
        tmp = UPLOAD_DIR / f".custom_tmp_{i}{suffix}"
        tmp.write_bytes(raw)
        try:
            y, _ = librosa.load(str(tmp), sr=SAMPLE_RATE, mono=True)
        finally:
            tmp.unlink(missing_ok=True)
        dur = len(y) / SAMPLE_RATE
        if dur < 2.0:
            raise ValueError(
                f"第 {i} 段录音太短（{dur:.1f}s），每段至少需要 2 秒干净录音")
        if dur > MAX_UPLOAD_SEC:
            raise ValueError(
                f"第 {i} 段录音太长（{dur:.1f}s），请裁剪到 {MAX_UPLOAD_SEC:.0f} 秒以内")
        safe = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", Path(filename).stem)[:32] or "sample"
        out = UPLOAD_DIR / f"cls_{safe}_{time.strftime('%H%M%S')}_{i}.wav"
        n = 1
        while out.exists():
            out = out.with_name(out.stem + f"_{n}" + out.suffix)
            n += 1
        sf.write(out, y, SAMPLE_RATE, subtype="PCM_16")
        embs = cc.embed_windows(y, SAMPLE_RATE, MODEL["backbone"])
        emb_list.append(embs)
        saved.append(out.name)
        durs.append(round(dur, 2))

    meta = cc.add_samples(name, emb_list,
                          threshold=(threshold if threshold > 0 else None))
    return {"ok": True, "class": meta,
            "windows": int(sum(len(e) for e in emb_list)),
            "samples_added": len(emb_list),
            "files": saved, "durations": durs}


@app.get("/api/custom")
async def custom_list():
    import custom_classes as cc
    return {"classes": cc.list_classes()}


@app.post("/api/custom/add")
async def custom_add(name: str = Form(...), threshold: float = Form(0.0),
                     files: list[UploadFile] | None = File(None),
                     file: UploadFile | None = File(None)):
    """注册/追加自定义类别：一次可传多段录音（字段名 files，兼容旧字段 file）。"""
    ups = list(files or [])
    if file is not None:
        ups.append(file)
    if not ups:
        return JSONResponse({"ok": False, "error": "请至少上传一段录音"},
                            status_code=400)
    raw_list, name_list = [], []
    for u in ups:
        raw = await u.read()
        if not raw:
            return JSONResponse({"ok": False,
                                 "error": f"文件为空：{u.filename}"},
                                status_code=400)
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            return JSONResponse(
                {"ok": False,
                 "error": f"文件超过 {MAX_UPLOAD_MB}MB 上限：{u.filename}"},
                status_code=400)
        raw_list.append(raw)
        name_list.append(u.filename or "clip.wav")
    try:
        res = await run_in_threadpool(_register_custom, raw_list, name_list,
                                      name, threshold)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    print(f"[自定义类] {name}：本次 {res['samples_added']} 段，"
          f"累计 {res['class']['samples']} 段，{res['windows']} 个窗口")
    return res


class CustomNameReq(BaseModel):
    name: str


@app.post("/api/custom/remove")
async def custom_remove(req: CustomNameReq):
    import custom_classes as cc
    ok = cc.remove_class(req.name)
    return {"ok": ok, "error": None if ok else "没有这个类别"}


@app.get("/api/events/query")
async def query_events(type: str | None = None, level: str | None = None,
                       since: str | None = None, until: str | None = None,
                       page: int = 1, page_size: int = 50, order: str = "desc"):
    """事件明细查询：按类型/等级/时间筛选 + 分页。"""
    return storage.query_events(type=type, level=level, since=since, until=until,
                                page=page, page_size=page_size, order=order)


@app.get("/api/incidents")
async def incidents(limit: int = 50, type: str | None = None,
                    since: str | None = None):
    """告警聚合列表：同类型 30 秒内的事件合并为一次 incident。"""
    rows = storage.query_incidents(limit=max(1, min(limit, 500)),
                                   type=type, since=since)
    return {"incidents": rows, "count": len(rows)}


@app.get("/api/export/events.csv")
async def export_events_csv(type: str | None = None, level: str | None = None,
                            since: str | None = None, until: str | None = None):
    """按当前筛选条件导出事件明细 CSV。"""
    text = storage.export_events_csv(type=type, level=level, since=since, until=until)
    fname = f"audiosense_events_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(content=text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.get("/api/stats")
async def stats(hours: int = 24):
    """历史事件统计：按类、按小时、按级别。

    数据来自 SQLite 事件库（data/audiosense.db），**服务重启后历史仍在**。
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
    sound: bool = True        # 回放文件时是否同时外放声音到电脑默认扬声器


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
            snap = SESSION.start("replay", path, loop=req.loop, speed=req.speed,
                                 sound=req.sound)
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
    ap.add_argument("--no-sound", action="store_true",
                    help="回放文件时不外放声音（默认外放到电脑默认扬声器）")
    ap.add_argument("--device", type=int, default=None,
                    help="麦克风设备号（见 python src/record.py list）")
    ap.add_argument("--mic", action="store_true",
                    help="启动时自动打开麦克风（默认空闲，等网页里点「麦克风」再开）")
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
                          else Path(args.replay), loop=args.loop, speed=args.speed,
                          sound=not args.no_sound)
        elif args.mic:
            SESSION.start("mic")
        else:
            print("[音源] 默认空闲：请在网页点击「麦克风」或「回放文件」开始检测")
    except Exception as exc:
        print(f"[启动音源失败] {exc}")

    print(f"[模式] {MODEL['cn']}")
    print(f"[打开] http://127.0.0.1:{args.port}   （Ctrl+C 退出）\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
