# -*- coding: utf-8 -*-
"""回归测试：确认 v2 的所有关键路径都能跑通。

不是单元测试，而是"交付前的自检"——每一项对应一个曾经真实出过的问题。
任何一项失败都意味着改坏了东西。

用法：
    python tests/regression.py            # 全部检查（约 2 分钟）
    python tests/regression.py --fast     # 跳过需要加载权重的项
"""
import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "_tools"))
sys.path.insert(0, str(ROOT / "tests"))

PY = sys.executable
RESULTS = []


def check(name, fn, needs_model=True, fast_skip=False):
    """跑一项检查并记录结果。"""
    if fast_skip:
        RESULTS.append((name, "SKIP", ""))
        print(f"[SKIP] {name}")
        return
    try:
        detail = fn()
        RESULTS.append((name, "PASS", detail or ""))
        print(f"[PASS] {name}  {detail or ''}")
    except Exception as exc:
        RESULTS.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
        print(f"[FAIL] {name}  {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=2)


# ---------------------------------------------------------------- 各检查项
def t_config():
    from config import (AUDIOSET_EVENT_MAP, BACKBONE, CLASSES, DESED_EVAL_DIR,
                        MODEL_SR, SAMPLE_RATE, WIN_SEC)
    assert BACKBONE in ("ced", "panns"), f"BACKBONE 非法：{BACKBONE}"
    assert SAMPLE_RATE == 16000
    assert MODEL_SR == 32000
    # v3：业务类别从 4 类扩到 8 类，外加 noise 负样本
    event_keys = [k for k in CLASSES if k != "noise"]
    assert len(event_keys) == 8, f"事件类应为 8 个，实际 {len(event_keys)}"
    assert "noise" in CLASSES, "缺少 noise 负样本类"
    # 每个事件类都必须有 AudioSet 映射，否则识别链路会整类失效
    missing = [k for k in event_keys if not AUDIOSET_EVENT_MAP.get(k)]
    assert not missing, f"这些类没有 AudioSet 映射：{missing}"
    n_labels = sum(len(v) for v in AUDIOSET_EVENT_MAP.values())
    assert n_labels >= 60, f"映射表条目过少：{n_labels}"
    return f"BACKBONE={BACKBONE} 事件类={len(event_keys)} 映射条目={n_labels}"


def t_label_alias():
    """v1 的坑：换骨干后 AudioSet 标签名变了，整类证据静默消失。"""
    from infer import resolve_map
    # 模拟 CED 的精简标签表与 PANNs 的全名标签表
    short = ["Crying", "Baby cry", "Whimper", "Wail", "Shout", "Dishes",
             "Vacuum cleaner", "Thump", "Beep", "Ratchet"]
    long = ["Crying, sobbing", "Baby cry, infant cry", "Whimper",
            "Wail, moan", "Shout", "Thump, thud", "Beep, bleep",
            "Ratchet, pawl"]
    r_short, _ = resolve_map(short, verbose=False)
    r_long, _ = resolve_map(long, verbose=False)
    assert r_short["cry"], "CED 精简标签下 cry 一个都没匹配上"
    assert r_short["impact"], "CED 精简标签下 impact 一个都没匹配上"
    assert r_long["cry"], "PANNs 全名标签下 cry 一个都没匹配上"
    return (f"精简标签匹配 cry={len(r_short['cry'])} "
            f"impact={len(r_short['impact'])}；"
            f"全名匹配 cry={len(r_long['cry'])}")


def t_ced_head():
    """v1 的坑：CED 分类头会静默丢失，tag() 返回 768 维嵌入而非 527 类概率。"""
    import numpy as np
    from backbones import get_backbone
    bb = get_backbone("ced")
    p = bb.tag(np.zeros((1, 16000), dtype=np.float32))
    assert p.shape == (1, 527), f"tag() 输出形状应为 (1,527)，实际 {p.shape}"
    assert 0.0 <= float(p.min()) and float(p.max()) <= 1.0, "tag() 输出不是概率"
    e = bb.embed(np.zeros((1, 16000), dtype=np.float32))
    assert e.shape == (1, 768), f"embed() 输出形状应为 (1,768)，实际 {e.shape}"
    assert abs(float(np.linalg.norm(e[0])) - 1.0) < 1e-4, "embed() 未做 L2 归一化"
    labels = bb.labels()
    assert len(labels) == 527, f"CED 标签表应有 527 项，实际 {len(labels)}"
    return f"tag={p.shape} embed={e.shape} labels={len(labels)}"


def t_panns_backbone():
    import numpy as np
    from backbones import get_backbone
    bb = get_backbone("panns")
    e = bb.embed(np.zeros((1, 16000), dtype=np.float32))
    assert e.shape == (1, 2048), f"PANNs embed 形状应为 (1,2048)，实际 {e.shape}"
    return f"embed={e.shape}"


def t_probe():
    """探针文件必须与骨干匹配（维度不同会崩）。"""
    from infer import load_classifier, probe_path
    p_ced = probe_path("ced")
    p_panns = probe_path("panns")
    assert p_ced.name == "probe_ced.pkl"
    assert p_panns.name == "probe_panns.pkl"
    clf = load_classifier("ced")
    assert clf is not None, f"找不到 {p_ced}，先跑 train_classifier.py"
    assert clf._backbone == "ced", f"探针骨干标记错误：{clf._backbone}"
    return f"{p_ced.name} 类别={list(clf.classes_)}"


def t_classify_backend():
    """v1 的坑：静默降级。backend 字段必须如实反映实际通路。"""
    import numpy as np
    from backbones import get_backbone
    from config import CLASSES
    from infer import EVENT_KEYS, classify, resolve_map
    bb = get_backbone("ced")
    lm, _ = resolve_map(bb.labels(), verbose=False)
    y = np.random.randn(16000).astype(np.float32) * 0.01
    scores, info = classify(y, 16000, bb, lm, backbone_kind="ced")
    assert "backend" in info, "info 里没有 backend 字段"
    assert info["backend"] in ("clf", "fusion", "dsp"), \
        f"backend 取值非法：{info['backend']}"
    # 8 类必须全部出现在得分里（少一类就意味着前端整整一类永远是 0）
    expected = {k for k in CLASSES if k != "noise"}
    assert set(scores) == expected, \
        f"得分类别不完整：缺 {expected - set(scores)}，多 {set(scores) - expected}"
    assert set(EVENT_KEYS) == expected, "EVENT_KEYS 与 CLASSES 不一致"
    # fallback 必须明确标成 dsp
    _, info2 = classify(y, 16000, None, None, force_fallback=True)
    assert info2["backend"] == "dsp", f"降级路径 backend 应为 dsp，实际 {info2['backend']}"
    return f"正常={info['backend']} 降级={info2['backend']} 类别={len(scores)}"


def t_pipeline():
    from pipeline import decide, sliding_inference
    import numpy as np
    y = np.zeros(16000 * 5, dtype=np.float32)
    frames = sliding_inference(y, 16000, None, None, force_fallback=True)
    assert frames, "滑窗推理没有产出任何帧"
    events = decide(frames, y=y, sr=16000)
    assert isinstance(events, list)
    return f"{len(frames)} 窗 → {len(events)} 事件"


def t_policy_engine():
    """策略引擎：单窗尖峰不报事件；持续命中才确认（N-of-M + 最短持续 + 滞回）。"""
    from policy import PolicyEngine, STATE_ACTIVE

    def frame(t0, scores):
        feat = {"rms_db": -35.0, "transient": 1.5, "peak_db": -30.0,
                "harmonicity": 0.6, "flatness": 0.1, "low_ratio": 0.3,
                "flux": 0.1, "env_cv": 0.2, "centroid": 2000.0}
        return {"start": t0, "end": t0 + 1.0, "scores": dict(scores),
                "features": feat}

    # 1) 单个窗尖峰（宿舍底噪的典型误报）不应确认
    eng = PolicyEngine(emit_mode="end")
    out = []
    for i in range(12):
        sc = {"machine": 0.99 if i == 5 else 0.02, "water": 0.01}
        out.extend(eng.step(frame(i * 0.5, sc), emit_mode="end"))
    out.extend(eng.flush())
    assert not out, f"单窗尖峰不应产生事件，实际 {out}"

    # 2) 持续 6 窗命中应确认 1 个 machine 事件
    eng = PolicyEngine(emit_mode="end")
    out = []
    for i in range(8):
        sc = {"machine": 0.92, "water": 0.05}
        out.extend(eng.step(frame(i * 0.5, sc), emit_mode="end"))
    out.extend(eng.flush())
    types = [e["type"] for e in out]
    assert types == ["machine"], f"持续命中应只报 machine，实际 {types}"
    return f"尖峰=0 事件；持续命中={types}"


def t_calibration():
    """环境自校准：底噪画像能识别相似窗并压制 machine/water 得分。"""
    import numpy as np
    from calibration import apply_to_frame, compute_profile
    from infer import extract_features

    rng = np.random.default_rng(0)
    y = (rng.standard_normal(16000 * 6) * 0.02).astype(np.float32)
    prof = compute_profile(y, 16000, name="test", source="test")
    assert prof["windows"] >= 5 and len(prof["band_profile"]) == 16
    feat = extract_features(y[:16000], 16000)
    fr = {"start": 0.0, "end": 1.0, "features": feat,
          "scores": {"machine": 0.9, "water": 0.8}}
    nf, amb = apply_to_frame(fr, prof)
    assert amb, "与底噪同分布的窗应判为 ambient_like"
    assert nf["scores"]["machine"] < 0.5 and nf["scores"]["water"] < 0.5
    return f"画像窗数={prof['windows']} ambient={amb} 压制后={nf['scores']}"


def t_storage():
    """SQLite 事件库：写入、告警聚合（30s 内合并）、筛选分页、CSV 导出、统计、清空。"""
    import shutil
    from datetime import datetime, timedelta

    import storage

    old_db = storage.DB_PATH
    tmpdir = ROOT / "data" / "_test_storage"
    tmpdir.mkdir(parents=True, exist_ok=True)
    storage.DB_PATH = tmpdir / "test.db"
    storage.init_db(force=True)
    try:
        sid = storage.create_session("replay", "x.wav")
        now = datetime.now()
        base = {"session_id": sid, "type": "machine", "label": "机器异响",
                "level": "warning", "score": 0.9, "start": 1.0, "end": 2.0,
                "duration": 1.0, "source": "replay", "file": "x.wav"}
        t0 = now.isoformat(timespec="seconds")
        t1 = (now + timedelta(seconds=5)).isoformat(timespec="seconds")
        t2 = (now + timedelta(seconds=60)).isoformat(timespec="seconds")
        storage.append_event({**base, "wall_time": t0})
        storage.append_event({**base, "wall_time": t1, "score": 0.95})
        storage.append_event({**base, "wall_time": t2, "score": 0.8})
        inc = storage.query_incidents(limit=10)
        assert len(inc) == 2, f"应聚合为 2 次告警，实际 {inc}"
        assert inc[1]["count"] == 2 and abs(inc[1]["peak_score"] - 0.95) < 1e-6
        q = storage.query_events(type="machine", page=1, page_size=2)
        assert q["total"] == 3 and len(q["items"]) == 2 and q["pages"] == 2, q
        csv_text = storage.export_events_csv(type="machine")
        assert "wall_time" in csv_text and csv_text.count("\n") >= 4
        st = storage.stats(hours=24)
        assert st["total"] == 3 and st["by_type"]["machine"] == 3, st
        storage.clear()
        assert storage.query_events()["total"] == 0
        return f"聚合={len(inc)} 分页=2/2 CSV/统计/清空 OK"
    finally:
        storage.close_session(sid)
        storage.DB_PATH = old_db
        storage.init_db(force=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def t_desed_data():
    """数据完整性：修正后不应有标注越界或静音片段。"""
    import soundfile as sf
    from eval_events import DESED_TO_EVENT, load_ground_truth
    from config import DESED_EVAL_DIR
    base = ROOT / "data" / "eval_desed"
    if not base.exists():
        raise FileNotFoundError("缺少 data/eval_desed，先跑 fetch_desed.py")
    gt, dur, classes, files = load_ground_truth(base, DESED_TO_EVENT)
    assert len(files) > 300, f"clip 数过少：{len(files)}"
    over = [r for r in gt if float(r[2]) > dur[r[0]] + 0.01]
    assert not over, f"{len(over)} 条标注越界（说明解包脚本把事件切片当成了整个 clip）"
    full = sum(1 for f in files if dur[f] >= 9.9)
    frac = full / len(files)
    assert frac > 0.9, f"只有 {frac:.1%} 的 clip 接近 10 秒，解包可能有问题"
    return f"{len(files)} clip / {len(gt)} 事件 / {frac:.0%} 为完整 10s"


def t_eval_metrics():
    """评测管线自洽性：真值当预测必须 F1=1.0。"""
    from eval_events import DESED_TO_EVENT, evaluate_events, load_ground_truth
    base = ROOT / "data" / "eval_desed"
    gt, dur, classes, files = load_ground_truth(base, DESED_TO_EVENT)
    gt = gt[:200]
    m = evaluate_events(list(gt), gt, dur, classes)
    f1 = m["event_based"]["overall"]["f1"]
    assert abs(f1 - 1.0) < 1e-6, f"真值当预测 F1 应为 1.0，实际 {f1}"
    # 空预测必须 F1=0
    m0 = evaluate_events([], gt, dur, classes)
    assert m0["event_based"]["overall"]["f1"] == 0.0
    return f"自洽性 OK（真值={f1:.1f}，空预测=0.0）"


def t_reports():
    """关键报告必须存在且非空。"""
    need = ["clip_eval.md", "eval_events_ced.md", "probe_ced_desed.md",
            "oracle_ceiling_ced.json"]
    missing = [n for n in need if not (ROOT / "reports" / n).exists()]
    assert not missing, f"缺少报告：{missing}"
    return f"{len(need)} 份报告齐全"


def t_server_import():
    import server  # noqa: F401
    return "server 可导入"


def t_cli():
    """各 CLI 的 --help 必须能跑（语法/参数定义没写坏）。

    ⚠️ Windows 上必须显式指定 `encoding="utf-8"`：
    `config.py` 会把子进程的 stdout 重配置成 UTF-8，而 `subprocess.run(text=True)`
    默认用系统 ANSI 代码页（中文 Windows 是 GBK）解码，会直接
    `UnicodeDecodeError: 'gbk' codec can't decode byte`，
    于是每一项都"失败"——这是测试代码本身的 bug，不是 CLI 的问题。
    """
    cmds = [
        [PY, str(ROOT / "src" / "infer.py"), "--help"],
        [PY, str(ROOT / "src" / "pipeline.py"), "--help"],
        [PY, str(ROOT / "src" / "stream.py"), "--help"],
        [PY, str(ROOT / "src" / "server.py"), "--help"],
        [PY, str(ROOT / "tests" / "eval_events.py"), "--help"],
        [PY, str(ROOT / "tests" / "fine_grained.py"), "--help"],
        [PY, str(ROOT / "tests" / "two_stage.py"), "--help"],
        [PY, str(ROOT / "_tools" / "train_classifier.py"), "--help"],
        [PY, str(ROOT / "_tools" / "fetch_models.py"), "--help"],
        [PY, str(ROOT / "_tools" / "fetch_desed.py"), "--help"],
    ]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    bad = []
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True, timeout=120,
                           encoding="utf-8", errors="replace", env=env)
        if r.returncode != 0 or "usage:" not in (r.stdout or ""):
            bad.append(f"{Path(c[1]).name}(rc={r.returncode})")
    assert not bad, f"这些 CLI 的 --help 失败：{bad}"
    return f"{len(cmds)} 个 CLI 正常"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="跳过加载权重的检查")
    args = ap.parse_args()

    print("=" * 66)
    print("audiosense v2 回归测试")
    print("=" * 66)

    check("config 配置项", t_config)
    check("AudioSet 标签别名兼容", t_label_alias)
    check("CLI 参数定义", t_cli)

    check("CED 分类头复原", t_ced_head, fast_skip=args.fast)
    check("PANNs 骨干", t_panns_backbone, fast_skip=args.fast)
    check("探针与骨干匹配", t_probe, fast_skip=args.fast)
    check("backend 不静默降级", t_classify_backend, fast_skip=args.fast)
    check("pipeline 端到端", t_pipeline)
    check("策略引擎（状态机/投票）", t_policy_engine)
    check("环境自校准画像", t_calibration)
    check("SQLite 事件库与聚合", t_storage)

    check("DESED 数据完整性", t_desed_data)
    check("评测指标自洽性", t_eval_metrics)
    check("关键报告存在", t_reports)
    check("server 可导入", t_server_import)

    print("\n" + "=" * 66)
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    for name, st, detail in RESULTS:
        if st == "FAIL":
            print(f"  [FAIL] {name}: {detail}")
    print(f"[汇总] {n_pass} 通过 / {n_fail} 失败 / {n_skip} 跳过")
    print("=" * 66)

    out = ROOT / "reports" / "regression.json"
    out.write_text(json.dumps(
        [{"name": n, "status": s, "detail": d} for n, s, d in RESULTS],
        ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
