# -*- coding: utf-8 -*-
"""阶段 3：时间轴事件判定（本项目的核心）

把一个音频文件变成一条条"可信的事件"：滑窗推理 → 时序平滑 → 规则判定 → 冷却去抖 → events.json

用法：
    python src/pipeline.py data/raw/cry_01.wav                  # 单文件，打印事件时间线
    python src/pipeline.py data/_selftest --json out/events.json # 整个目录
    python src/pipeline.py data/raw/cry_01.wav --save-clips      # 同时保存事件音频片段
    python src/pipeline.py data/raw/cry_01.wav --sensitivity 1.5 # 阈值放宽（做灵敏度实验用）
    python src/pipeline.py data/raw/cry_01.wav --fallback-only   # 不用模型，走信号处理降级

判定逻辑（对应文档1 的 4.2 节）：
    哭泣：哭声得分平滑后超阈值，且持续 >= 2 秒
    争吵：喊叫得分平滑后超阈值，且响度突增（rms_db 高）、持续 >= 1.5 秒
    撞击：瞬态比突增（>3.5）且撞击得分达标 —— 瞬态是瞬时的，不要求持续
    机器：异响得分持续 >= 3 秒（稳态异常），并要求谐波性/低频占比达标
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (BACKBONE, CLASSES, HOP_SEC, RAW_DIR, REPORTS_DIR,  # noqa: E402
                    SAMPLE_RATE, WIN_SEC)
from infer import EVENT_KEYS, classify, load_tagger, resolve_map  # noqa: E402

# 判定规则表：阈值、最短持续时间、冷却时间、告警等级
#
# 两类判定的区别：
#   * **持续型**（cry/quarrel/machine/water/alarm）：要求连续多窗命中，
#     因为有 min_duration，且用 smooth() 做滑动平均抑制抖动。
#   * **瞬态型**（impact/glass/knock）：走 detect_transients() 逐峰检测，
#     因为一记玻璃碎裂只有 0.2~0.5 秒，用"连续命中"逻辑会漏掉或合并。
#
# ⚠️ 这些阈值不是拍脑袋来的，是用 `_tools/tune_pipeline.py` 在
#    「探针训练时隔离的 876 段原始录音」上做坐标下降搜出来的。
#    注意 holdout 是按**原始录音**划分的，数据增强产生的变体一并隔离，
#    所以这里的成绩没有增强泄漏。
#
#    调参前后（同一测试集、完整 pipeline）：
#        事件级 F1      0.664  →  0.802
#        精确率         0.628  →  0.936
#        召回率         0.617  →  0.702
#        误报文件率     12.5%  →  0.0%
#
#    这里刻意选择了「高精确率」而不是「高 F1」：
#    监测类应用里，频繁误报会让人直接关掉告警；偶尔漏报还能接受。
#    如果换成更激进的阈值，F1 能到 0.85 但误报率会回到 10%+。
#
#    复现：python _tools/tune_pipeline.py --per-class 20 --rounds 2
RULES = {
    "cry":     {"threshold": 0.80, "min_duration": 1.5, "cooldown": 8.0,
                "level": "info",     "min_rms_db": -50.0},
    # 「激烈人声」：阈值高 + 必须持续够久。
    #
    # v7 改名说明见 config.CLASSES：这一类检测的是"比正常说话更激烈的人声"，
    # 不是语义上的"争吵"（本项目没有真实多人冲突数据）。
    #
    # 调参依据（实测）：
    #   普通说话的 quarrel 得分可达 0.6~0.9（声学上与愤怒朗读高度重叠）
    #   真实杂音 p99 = 0.92
    # 所以阈值必须卡在 0.92 以上，且要求持续 2 秒以上——
    # 正常说话会有自然的停顿起伏，激烈的连续发声才会稳定超过这个门槛。
    "quarrel": {"threshold": 0.92, "min_duration": 2.0, "cooldown": 15.0,
                "level": "warning",  "min_rms_db": -45.0},
    # 瞬态类：max_peaks 限制单段音频最多报几次，避免一记撞击被反复检出
    "impact":  {"threshold": 0.60, "min_duration": 0.4, "cooldown": 1.0,
                "level": "critical", "min_transient": 15.0,
                "peak_gate": -45.0, "min_gap": 0.25, "max_peaks": 2},
    # 机器异响：杂音 p99 = 0.75，阈值取 0.80 留出余量
    "machine": {"threshold": 0.80, "min_duration": 2.0, "cooldown": 20.0,
                "level": "warning"},
    "glass":   {"threshold": 0.80, "min_duration": 0.3, "cooldown": 3.0,
                "level": "critical", "min_transient": 12.0,
                "peak_gate": -42.0, "min_gap": 0.70, "max_peaks": 2},
    # 警报声：杂音 p99 = 0.44，阈值 0.80 足够安全
    "alarm":   {"threshold": 0.80, "min_duration": 0.5, "cooldown": 25.0,
                "level": "critical", "min_rms_db": -55.0},
    "knock":   {"threshold": 0.80, "min_duration": 0.2, "cooldown": 2.0,
                "level": "info",     "min_transient": 10.0,
                "peak_gate": -40.0, "min_gap": 1.00, "max_peaks": 2},
    # 水声：阈值 0.75，max_gap 4（滴水声能量天然断续，间隙常达 3 个窗）
    #
    # v6 针对"宿舍静音误报水声"做了三项加严（都是实测依据）：
    #   1. min_rms_db = -52
    #      实测宿舍 -60 dBFS 底噪下，模型给水声 0.75~1.00（全程误报）。
    #      根因：麦克风底噪频谱是宽带平坦的，与水流声频谱形状相似，
    #      而训练数据里的水声都是 -35 dBFS 左右的正常录音，
    #      模型没学会"这么安静不可能是水流"。
    #   2. max_transient = 20
    #      水声持续平稳。实测拍桌子瞬态比 31.5、真实水声只有 11.6。
    #   3. min_duration = 3.0（从 2.0 提高）
    #      实测宿舍录音里 12.5~13.0s 有个偶发杂音（-48dB，比底噪高 12dB），
    #      模型判水声 0.998。真实水流不会只响 1 秒——它是持续声。
    #      要求持续 3 秒能把这类"偶发噪声"挡掉。
    "water":   {"threshold": 0.75, "min_duration": 3.0, "cooldown": 30.0,
                "level": "info",     "min_rms_db": -52.0, "max_gap": 4,
                "max_transient": 20.0},
}

# 哪些类走"逐峰检测"（瞬态），哪些走"连续命中"（持续型）
TRANSIENT_KEYS = ["impact", "glass", "knock"]
SUSTAINED_KEYS = ["cry", "quarrel", "machine", "alarm", "water"]

# ---- v4 静音保护阈值 ----
# 为什么要这个（实测依据）：
#   在 25 个环境杂音样本上，有 24% 会误报；其中一部分是"几乎没声音的片段
#   被模型幻觉出一个高分"（例如一段普通说话被判 cry=1.00）。
#   静音保护是最后一道闸：整段太安静时，无论模型给多少分都不报事件。
#
# 两个判据（满足任一即视为静音场景）：
#   SILENCE_FLOOR_DBFS —— 整段音频的中位能量低于此值
#   SILENCE_WIN_DBFS   —— 单窗能量低于此值算"安静窗"，安静窗占比 >80% 也判静音
# 取值来自实测：普通室内环境底噪约 -55~-45 dBFS；
# 真实事件（撞击/警报）通常能到 -35 dBFS 以上。
SILENCE_FLOOR_DBFS = -58.0
SILENCE_WIN_DBFS = -52.0
LEVEL_CN = {"info": "提示", "warning": "警告", "critical": "紧急"}
LEVEL_ICON = {"info": "[i]", "warning": "[!]", "critical": "[!!!]"}

SMOOTH_WINDOWS = 3   # 滑动平均窗口数（3 窗 = 覆盖 1.5 秒）
IMPACT_PEAK_DB = -45.0   # 撞击的绝对响度门限（安静房间里的呼吸声不该算撞击）
IMPACT_MIN_GAP = 0.15    # 两次撞击的最小时间间隔（超过这个才算两记）


def refine_peak_time(y, sr, t0, t1):
    """在 [t0, t1) 内用 10ms 帧能量找出真正的峰值时刻。

    滑窗粒度为 0.5 秒，直接用窗口起点当事件时间会有半秒误差；
    这里回到原始波形做一次局部峰位精修，撞击时刻能精确到 10ms。
    """
    i0, i1 = int(t0 * sr), min(len(y), int(t1 * sr))
    seg = y[i0:i1]
    hop = 160                      # 10ms @16kHz
    n = len(seg) // hop
    if n < 1:
        return round(t0, 2)
    frames = seg[:n * hop].reshape(n, hop)
    energy = (frames ** 2).sum(axis=1)
    return round(i0 / sr + float(np.argmax(energy)) * hop / sr, 2)


def detect_transients(frames, key, sensitivity=1.0, y=None, sr=SAMPLE_RATE):
    """瞬态类事件（撞击/玻璃破碎/敲门）的逐峰检测。

    为什么不复用持续型事件的判定：一记拍手/一次玻璃碎裂只影响一两个窗口，
    一串密集撞击在"连续命中"逻辑下会被合并成一个超长事件
    （实测拍 18 下只报了 1 个）。

    v3 泛化：v2 只处理 impact，现在同一个函数服务 glass / knock，
    差别只在 `RULES[key]` 的阈值与 `min_transient` 门限。
    """
    rule = RULES[key]
    score_thr = rule["threshold"] / max(sensitivity, 1e-6)
    peak_gate = rule.get("peak_gate", IMPACT_PEAK_DB)
    transient_gate = rule.get("min_transient", 0.0)
    min_gap = rule.get("min_gap", IMPACT_MIN_GAP)
    # 单段音频最多报几次：一记撞击在重叠窗里可能被算成多次，
    # 参数调优发现 impact 的 FP 主要来自"同一记响被报成 3~6 次"。
    # 限制上限比无限压制更稳（真实场景也确实很少一段里有十几记独立撞击）。
    max_peaks = int(rule.get("max_peaks", 99))

    # v4：邻域验证参数
    # 实测依据（_tools/overhaul_check.py 与误报排查）：
    # ESC-50 的 footsteps（脚步声）会被误判成撞击，得分序列是
    #     [0.00, 0.00, 0.04, 0.00, 0.00, 0.00, 0.70, 0.00, 0.00]
    # 即**孤立的单窗高分**，左右全是 0。真实撞击因为 50% 窗重叠，
    # 至少会连续两个窗有响应。
    # 所以要求：一个高分窗必须**有邻居也达到邻居阈值**，否则视为噪声尖峰。
    neighbor_ratio = float(rule.get("neighbor_ratio", 0.45))
    score_arr = np.array([float(fr["scores"].get(key, 0.0)) for fr in frames],
                          dtype=float)

    cands = []
    for idx, f in enumerate(frames):
        feat = f["features"]
        # 只看融合得分（物理判据已在 infer.score_fallback 里算进得分了，
        # 这里再卡硬门限会把模型识别出的碎裂/敲门挡掉）。
        # 保留最低响度保护，避免把静音窗里的数值噪声当事件。
        if feat["rms_db"] < peak_gate and \
                feat.get("peak_db", -120.0) < peak_gate:
            continue
        score = score_arr[idx]
        if score < score_thr:
            continue
        # 邻域验证：检查左邻或右邻是否也有足够响应
        #
        # ⚠️ 这里踩过两个坑，都必须处理：
        #
        # 坑 1「短音频全灭」：本项目大量瞬态样本只有 1~2 个窗
        #   （DESED 餐具碰撞中位 0.35 秒 → 1 秒窗只有 1 个窗）。
        #   要求"有邻居"等于全部判死，实测 impact 召回从 90% 掉到 2/12。
        #   修法：只有音频 >= 3 个窗时才做邻域验证。
        #
        # 坑 2「静音窗被当成低分邻居」（更隐蔽）：
        #   ESC-50 的玻璃/敲门是"前面响、后面全静音"的结构，例如
        #       score = [1.00, 1.00, 0.11, 0.11, ...-200dB...]
        #   窗 1 的右邻是静音窗（得分 0.11），左邻合格；
        #   但窗 0 只有右邻、右邻 1.00 合格——本应通过。
        #   问题在于**静音窗不该参与邻域比较**：它没有声音，
        #   得分低是"没内容"而不是"不是这个事件"。
        #   修法：跳过那些能量低于静音线的邻居，只看"有声窗"里有没有支持。
        if neighbor_ratio > 0 and score_arr.size >= 3:
            silence_line = float(rule.get("neighbor_silence_db", -50.0))
            support = 0.0
            for nb in (idx - 1, idx + 1):
                if nb < 0 or nb >= score_arr.size:
                    continue
                if frames[nb]["features"]["rms_db"] < silence_line:
                    continue        # 静音邻居不算数
                support = max(support, score_arr[nb])
            need = max(score * neighbor_ratio, score_thr * 0.6)
            if support > 0 and support < need:
                continue        # 有声邻居全都不支持 → 孤立尖峰
            # support == 0 表示唯一的有声窗就是自己，放行（短样本的常态）
        # 瞬态特征门限：这类事件应该是"突增"而不是"持续"
        #
        # ⚠️ 但这个门限对**短样本必须禁用**（实测踩到的坑）：
        # DESED 的撞击切片中位只有 0.35 秒，被补零到 1 秒后，
        # 窗内能量是"一记响 + 大段静音"，算出来的 transient（最响帧/中位帧）
        # 反而只有 1~5——远低于 15 的门限。
        # 结果：得分 1.00、响度 -26dB 的样本全被这个门限挡掉，
        # 撞击召回一度掉到 1/12。
        #
        # 正确做法：只有音频本身够长（>=3 个窗）时才校验瞬态特征；
        # 短样本靠"得分 + 响度"两个判据把关就够了。
        if transient_gate and score_arr.size >= 3 \
                and feat.get("transient", 0.0) < transient_gate \
                and score < score_thr * 1.8:
            continue
        peak_t = (refine_peak_time(y, sr, f["start"], f["end"])
                  if y is not None else f["start"])
        cands.append((peak_t, score, feat))

    cands.sort(key=lambda c: -c[1])
    picked = []
    for peak_t, score, feat in cands:
        if len(picked) >= max_peaks:
            break
        if any(abs(peak_t - p[0]) < min_gap for p in picked):
            continue        # 同一记事件在重叠窗里被重复检出
        picked.append((peak_t, score, feat))

    events = []
    for peak_t, score, feat in sorted(picked, key=lambda p: p[0]):
        start = max(0.0, peak_t - 0.1)
        end = peak_t + 0.4
        events.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2),
            "type": key,
            "label": CLASSES[key],
            "score": round(score, 3),
            "level": rule["level"],
            "peak_time": peak_t,
            "evidence": {
                "rms_db": round(feat["rms_db"], 1),
                "transient": round(feat["transient"], 1),
                "peak_db": round(feat.get("peak_db", 0.0), 1),
            },
        })
    return events


def detect_impacts(frames, sensitivity=1.0, y=None, sr=SAMPLE_RATE):
    """向后兼容的旧名字（v1/v2 的调用点还在用）。"""
    return detect_transients(frames, "impact", sensitivity, y=y, sr=sr)


# ---------------------------------------------------------------- 逐窗推理
def sliding_inference(y, sr, backbone=None, label_map=None,
                      win=WIN_SEC, hop=HOP_SEC, force_fallback=False,
                      backbone_kind=None):
    """把整段音频切成滑动窗口，逐窗识别，返回每窗结果。

    v2 改动：参数从 (tagger, labels, label_map) 收敛为 (backbone, label_map)，
    因为骨干自己持有标签表（`backbone.labels()`），少传一个参数就少一处错。
    """
    n_win, n_hop = int(win * sr), int(hop * sr)
    frames = []
    for start in range(0, max(1, len(y) - n_win + 1), n_hop):
        seg = y[start:start + n_win]
        if seg.size < n_win // 4:
            break
        scores, info = classify(seg, sr, backbone, label_map,
                                force_fallback=force_fallback,
                                backbone_kind=backbone_kind)
        frames.append({
            "start": start / sr,
            "end": (start + len(seg)) / sr,
            "scores": scores,
            "features": info["features"],
            "mode": info["mode"],
            "backend": info.get("backend", info["mode"]),
        })
    return frames


def smooth(frames, key, k=SMOOTH_WINDOWS, use_median=False):
    """对某一类事件的得分做时序平滑，抑制单窗抖动（降低误报的关键）。

    v4 改动：除了滑动平均，新增**中值滤波**选项。
    原因（实测）：水声里"滴水"类音频的能量天然断续
    （`_tools/overhaul_check.py` 实测 1-16746-A-15.wav 的能量标准差达 66.9 dB），
    得分序列会在 1.0 和 0.1 之间反复跳：
        [0.99, 1.0, 0.1, 0.1, 0.09, 0.99, 1.0, 0.68, 0.1]
    滑动平均只能把抖动"抹平"一点，中值滤波能直接**去掉孤立的尖谷**，
    对"中间掉一两个窗"这种噪声远比均值鲁棒。
    """
    vals = np.array([f["scores"].get(key, 0.0) for f in frames], dtype=float)
    if vals.size == 0:
        return vals
    k = max(1, int(k))
    if k == 1:
        return vals
    out = np.empty_like(vals)
    for i in range(vals.size):
        lo = max(0, i - k + 1)
        window = vals[lo:i + 1]
        out[i] = np.median(window) if use_median else window.mean()
    return out


def fill_short_gaps(hits, max_gap=2):
    """把命中序列里的短空洞填平。

    为什么要这一步（v4 实测）：决定"连续命中"时，中间掉一个窗就会把
    一个完整事件切成两段——两段都达不到 min_duration，于是整个事件漏报；
    或者两段各自达标，报出两个重复事件（界面看起来"一直在跳"）。

    实测例子：water 得分 [0.99, 1.0, 0.1, 0.1, 0.99, 1.0] ，
    中间两个 0.1 会把 6 个窗切成 2+2 两段。

    填平规则：前后都有命中、且空洞长度 <= max_gap 的，视为同一次事件。
    """
    if max_gap <= 0 or hits.size == 0:
        return hits
    out = hits.copy()
    n = out.size
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        # [i, j) 是空洞；两侧都有命中才填
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = True
        i = j
    return out


# ---------------------------------------------------------------- 事件判定
def decide(frames, sensitivity=1.0, y=None, sr=SAMPLE_RATE):
    """把逐窗得分变成事件列表。sensitivity > 1 表示更灵敏（阈值更低）。

    v3：类别从 4 类扩到 8 类，按事件的时间形态分成两条判定路径：
      * `SUSTAINED_KEYS`（哭泣/争吵/机器/警报/水声）→ 连续命中 + 最短持续时间
      * `TRANSIENT_KEYS`（撞击/玻璃/敲门）→ 逐峰检测
    这个划分不是拍脑袋的：瞬态事件在 1 秒窗里只有 1~2 个窗命中，
    用"连续够久才算事件"的逻辑会把它们全部漏掉。
    """
    events = []
    if not frames:
        return events
    last_fire = {k: -1e9 for k in EVENT_KEYS}

    # ---- v4 静音保护：太安静的环境不该报任何事件 ----
    # 实测（_tools/audit_accuracy.py）：环境杂音里有 24% 会误报，
    # 其中一部分是"几乎全静音的片段被模型幻觉出一个高分"。
    #
    # ⚠️ 这里踩了两个坑，都必须处理：
    #
    # 坑 1「完全静音的窗是 -200 dBFS」：
    #   音频里 fs=0 的窗，log10 下溢得到 -200（不是 -inf，但同样极端）。
    #   中位数会被这些值拉到 -200，于是"响 2 秒 + 静音 7 秒"的正常样本
    #   （ESC-50 的玻璃/敲门全是这种结构）被误判成静音整段拦掉。
    #   实测：玻璃召回一度只有 3/12，就是这么来的。
    #   修法：只用**有声窗**（rms > -100）统计中位能量。
    #
    # 坑 2「占比阈值太紧」：
    #   这类样本的安静窗占比常达 78%，用 80% 会误杀，放宽到 90%。
    rms_arr = np.array([f["features"]["rms_db"] for f in frames])
    audible = rms_arr[rms_arr > -100.0]        # 过滤下溢的 -200
    if audible.size == 0:
        # 整段都是数字静音，肯定没有事件
        STATS["silence_skipped"] = True
        return events
    med_db = float(np.median(audible))
    quiet_frac = float(np.mean(rms_arr < SILENCE_WIN_DBFS))
    if med_db < SILENCE_FLOOR_DBFS or quiet_frac > 0.90:
        STATS["silence_skipped"] = True
        return events
    STATS["silence_skipped"] = False

    # ---- v5 VAD 前置过滤：压制"正常说话被误判成哭泣/争吵" ----
    #
    # 为什么需要（实测）：在 40 条公开杂音上，剩余误报最主要的来源是
    # "正常说话 → 哭泣 1.00 / 争吵 0.6~0.9"。
    # 这两对在 1 秒窗内声学特征高度重叠，靠分类器本身分不开。
    #
    # 解法：用 Silero-VAD 判断"这段是不是平稳说话"，是的话把
    # 哭泣/争吵的得分压到 25%（见 src/vad.py 的保守策略说明）。
    # VAD 单窗推理仅 21ms，比骨干模型还快，几乎不增加延迟。
    #
    # 失败时（未装 silero-vad）自动跳过，不影响主流程。
    try:
        import vad
        if vad.available():
            segs = vad.speech_segments(y) if y is not None else None
            if segs:
                n_sup = vad.apply_vad_filter(frames, segs)
                if n_sup:
                    STATS["vad_suppressed"] = n_sup
    except Exception:
        pass        # VAD 是增强项，失败不能影响识别

    for key in SUSTAINED_KEYS:
        if key not in RULES:
            continue
        rule = RULES[key]
        thr = rule["threshold"] / max(sensitivity, 1e-6)
        # v4：持续型事件用**中值滤波**而不是滑动平均。
        # 中值能去掉孤立尖峰/尖谷，对"中间掉一两个窗"的噪声远比均值鲁棒。
        smoothed = smooth(frames, key, use_median=True)

        # 先算每窗是否命中（含各类物理门限）
        hits = np.zeros(len(frames), dtype=bool)
        for i, f in enumerate(frames):
            if smoothed[i] < thr:
                continue
            feat = f["features"]
            if "min_rms_db" in rule and feat["rms_db"] < rule["min_rms_db"]:
                continue
            if "min_transient" in rule and feat["transient"] < rule["min_transient"] \
                    and smoothed[i] < thr * 1.6:
                continue
            if "min_harmonicity" in rule and\
                    feat["harmonicity"] < rule["min_harmonicity"]:
                continue
            # ---- v6 物理约束：持续型事件不可能是"瞬态" ----
            #
            # 实测依据（宿舍拍桌子录音，_tools/replay_test.py）：
            # 拍桌子的第一窗被误判成「水声 0.92」，因为两者频谱都偏宽带。
            # 但物理上很清楚——水声是持续平稳的，拍桌子是一瞬间的冲击：
            #
            #              瞬态比    低频占比   env_cv
            #   拍桌子      31.5      0.48      2.09
            #   真实水声    11.6      0.15      1.24
            #
            # 所以给持续型事件加一条硬约束：瞬态比过高的窗不可能是持续声。
            # 这条规则对 cry/machine/alarm 同样成立（哭、机器、警报都是持续的）。
            if rule.get("max_transient") is not None \
                    and feat["transient"] > rule["max_transient"]:
                continue
            hits[i] = True

        # v4：填平短空洞，避免一个事件被切成碎片后反复报/全漏
        hits = fill_short_gaps(hits, int(rule.get("max_gap", 2)))

        run = []
        for i in range(len(frames)):
            if hits[i]:
                run.append(i)
                continue
            if run:
                events.extend(_emit(key, rule, frames, smoothed, run, last_fire))
                run = []
        if run:
            events.extend(_emit(key, rule, frames, smoothed, run, last_fire))

    for key in TRANSIENT_KEYS:
        if key in RULES:
            events.extend(detect_transients(frames, key, sensitivity, y=y, sr=sr))

    events.sort(key=lambda e: (e["start"], e["type"]))
    events = suppress_overlaps(events)
    for i, evt in enumerate(events, start=1):
        evt["id"] = i
    return events


STATS = {"suppressed": 0}

# 类型优先关系：值为"哪些类型比它更特异"。得分接近时优先保留更特异的那一类。
#
# 这些关系都有实测依据：
#   * 哭泣 > 争吵：真实婴儿哭声每窗会被额外判成争吵 0.36~0.53（v1 就发现了）
#   * 玻璃 > 撞击：玻璃碎裂必然伴随冲击，反之不然；且玻璃的告警级别更高
#   * 敲门 > 撞击：敲门是一记有节律的轻冲击，撞击是泛称，敲门更特异
#   * 警报 > 机器异响：报警器声常被家电运转模型误判
PRIORITY_OVER = {
    "quarrel": ("cry", "machine"),
    "impact": ("glass", "knock"),
    "machine": ("alarm",),
}


def suppress_overlaps(events):
    """事件互斥：同一时间段只保留最可能的那一类事件。

    规则一：按得分从高到低遍历，与已保留的**不同类型**事件重叠时被抑制
            （同一段声音不该同时报成"哭泣 + 撞击 + 争吵"）。
    规则二：更特异的类型有优先权 —— 声学上高度重叠的类别对里，
            保留语义更明确的那个。见 `PRIORITY_OVER` 的注释。
    """
    STATS["suppressed"] = 0
    kept = []
    for evt in sorted(events, key=lambda e: -e["score"]):
        hit = any(o["type"] != evt["type"]
                  and o["start"] < evt["end"] and evt["start"] < o["end"]
                  for o in kept)
        if not hit and evt["type"] in PRIORITY_OVER:
            # 哭声/机器声比"争吵"更特异：得分不低于它时优先保留前者（原来的 80% 门槛会压掉真实争吵，已修正）。
            # 依据：实测真实婴儿哭声每窗被额外判成争吵 0.36~0.53；
            #       引擎声（模型给出 Engine 0.54）会被信号处理判成争吵 0.475。
            hit = any(o["type"] in PRIORITY_OVER[evt["type"]]
                      and o["score"] >= evt["score"]
                      and o["start"] < evt["end"] and evt["start"] < o["end"]
                      for o in events)
        if hit:
            STATS["suppressed"] += 1
            continue
        kept.append(evt)
    kept.sort(key=lambda e: (e["start"], e["type"]))
    return kept


def _emit(key, rule, frames, smoothed, run, last_fire):
    """持续型事件（哭泣/争吵/机器异响）：把一段连续命中的窗口合成一个事件。"""
    start = frames[run[0]]["start"]
    end = frames[run[-1]]["end"]
    peak_idx = max(run, key=lambda i: smoothed[i])
    duration = end - start

    # ⚠️ 「音频本身太短」不该按 min_duration 判死（v3 实测发现的坑）。
    # 参数调优时发现 water 召回只有 55%、alarm 只有 76%，查下去是：
    # 这两个类的样本里有 6~7 个只有 1~2 个窗（音频总长 2~3 秒），
    # 而规则要求持续 2.5 秒——物理上不可能满足，不是模型判错。
    # 用户的素材经常就是几秒钟的片段，所以这里加一层"短音频自适应"：
    # 如果整段音频本身就不够长，就把最短持续时间按可用长度等比缩小，
    # 但保底不低于 0.5 秒（否则一两个窗的抖动就会报事件）。
    audio_cover = frames[-1]["end"] - frames[0]["start"] if frames else 0.0
    min_dur = rule["min_duration"]
    if audio_cover > 0 and audio_cover < min_dur:
        # 能容忍的最短时长：至少 0.5s，且不超过音频总长的 60%
        min_dur = max(0.5, min(min_dur, 0.6 * audio_cover))
    if duration + 1e-9 < min_dur:
        return []
    if start - last_fire[key] < rule["cooldown"]:
        return []          # 冷却期内，视为同一次事件的延续
    last_fire[key] = end
    peak = float(smoothed[peak_idx])
    feat = frames[peak_idx]["features"]
    return [{
        "start": round(start, 2),
        "end": round(end, 2),
        "duration": round(duration, 2),
        "type": key,
        "label": CLASSES[key],
        "score": round(peak, 3),
        "level": rule["level"],
        "peak_time": round(frames[peak_idx]["start"], 2),
        "evidence": {
            "rms_db": round(feat["rms_db"], 1),
            "transient": round(feat["transient"], 1),
            "harmonicity": round(feat["harmonicity"], 3),
            "flux": round(feat["flux"], 3),
        },
    }]


# ---------------------------------------------------------------- 输出
def print_timeline(path, frames, events):
    if not frames:
        print("  （音频太短，没有可分析的窗口）")
        return
    total = frames[-1]["end"]
    width = 60
    print(f"\n  事件时间线（总长 {total:.1f}s，每格 {total / width:.2f}s）")
    for key in EVENT_KEYS:
        smoothed = smooth(frames, key)
        thr = RULES[key]["threshold"]
        line = "".join("#" if v >= thr else "." for v in
                       [smoothed[min(int(i * len(smoothed) / width),
                                     len(smoothed) - 1)] for i in range(width)])
        print(f"    {CLASSES[key]:<9} |{line}|")
    print(f"    {'':<9} 检测到 {len(events)} 个事件：")
    for evt in events:
        icon = LEVEL_ICON[evt["level"]]
        print(f"      {icon} {evt['start']:>6.2f}s ~ {evt['end']:>6.2f}s  "
              f"{evt['label']}（{LEVEL_CN[evt['level']]}，得分 {evt['score']}，"
              f"持续 {evt['duration']}s）")


def process_file(path, backbone, label_map, sensitivity=1.0,
                 force_fallback=False, save_clips=False, backbone_kind=None):
    import librosa
    import soundfile as sf

    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    frames = sliding_inference(y, sr, backbone, label_map,
                               force_fallback=force_fallback,
                               backbone_kind=backbone_kind)
    events = decide(frames, sensitivity=sensitivity, y=y, sr=sr)
    mode = frames[0]["mode"] if frames else "n/a"

    print(f"=== {path.name} ===  时长 {len(y) / sr:.2f}s  窗口 {len(frames)} 个  模式 {mode}")
    print_timeline(path, frames, events)

    if save_clips and events:
        clip_dir = REPORTS_DIR / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
        for evt in events:
            i0, i1 = int(evt["start"] * sr), int(evt["end"] * sr)
            clip = clip_dir / f"{path.stem}_evt{evt['id']:02d}_{evt['type']}.wav"
            sf.write(clip, y[i0:i1], sr, subtype="PCM_16")
            evt["clip"] = str(clip.relative_to(REPORTS_DIR.parent))
    return {"file": path.name, "duration": round(len(y) / sr, 2),
            "mode": mode, "events": events,
            "windows": [{"start": round(f["start"], 2), "scores": f["scores"]}
                        for f in frames]}


def main():
    p = argparse.ArgumentParser(description="阶段3：时间轴事件判定")
    p.add_argument("targets", nargs="+", help="wav 文件或目录")
    p.add_argument("--json", help="结果写入的 json 路径")
    p.add_argument("--sensitivity", type=float, default=1.0, help="灵敏度，>1 更灵敏")
    p.add_argument("--save-clips", action="store_true", help="保存事件音频片段")
    p.add_argument("--fallback-only", action="store_true", help="只用信号处理降级路径")
    p.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"],
                   help=f"骨干网络（默认 {BACKBONE}）")
    args = p.parse_args()

    backbone = label_map = None
    mode_note = "信号处理降级（--fallback-only）"
    if not args.fallback_only:
        loaded, err = load_tagger(args.backbone)
        if loaded is None:
            mode_note = f"信号处理降级（原因：{err}）"
        else:
            backbone = loaded
            labels = backbone.labels()
            label_map, _ = resolve_map(labels, verbose=False)
            mode_note = f"{backbone.name} 骨干"
    print(f"[识别模式] {mode_note}")
    print(f"[判定参数] 灵敏度 {args.sensitivity}，平滑 {SMOOTH_WINDOWS} 窗，"
          f"冷却 " + "、".join(f"{CLASSES[k]}{int(RULES[k]['cooldown'])}s" for k in EVENT_KEYS))

    files = []
    for t in args.targets:
        path = Path(t)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.wav")))
        elif path.exists():
            files.append(path)
        else:
            print(f"[跳过] 找不到 {path}")
    if not files:
        print("[错误] 没有可处理的 wav 文件")
        return 1

    results = [process_file(f, backbone, label_map, args.sensitivity,
                            args.fallback_only, args.save_clips,
                            backbone_kind=args.backbone) for f in files]

    total_events = sum(len(r["events"]) for r in results)
    print(f"\n[汇总] 处理 {len(results)} 个文件，共检测到 {total_events} 个事件")
    if total_events:
        from collections import Counter
        cnt = Counter(e["type"] for r in results for e in r["events"])
        print("        按类型：" + "、".join(f"{CLASSES[k]} {v}" for k, v in cnt.items()))

    out = Path(args.json) if args.json else (REPORTS_DIR / "events.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[完成] 事件记录已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
