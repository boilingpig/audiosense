# -*- coding: utf-8 -*-
"""阶段 2：环境声音事件识别（预训练骨干 + 迁移学习探针 + 信号处理降级）

用法：
    python src/infer.py data/raw/cry_01.wav                 # 单文件识别
    python src/infer.py data/raw/*.wav --json out.json      # 批量识别，结果存 json
    python src/infer.py data/raw/cry_01.wav --fallback-only # 强制走信号处理降级
    python src/infer.py data/raw/x.wav --backbone panns     # 换回旧骨干做对照
    python src/infer.py --check-map                         # 检查标签映射表

三条识别通路（优先级从高到低）
------------------------------
1. **迁移学习探针**：骨干嵌入 -> 逻辑回归（事件类别 + none）。有模型文件就跑它。
2. **双路融合**：AudioSet 527 类映射 + 信号处理规则加权取大。
3. **纯信号处理**：没权重/没网时的降级路径，保证离线演示不崩。

关于"换骨干"这件事（v2 的主要改动）
-----------------------------------
v1 把 PANNs 写死在代码里。v2 抽出 `backbones.py`，默认改用 CED-Base，
理由是实测（不是论文里的数字，是本项目在 DESED 上跑出来的）：

    | 骨干 | mAP (95% CI)        | micro-F1 | 嵌入维度 | 探针训练 |
    |------|---------------------|----------|----------|----------|
    | PANNs| 0.546 [0.520,0.588] | 0.601    | 2048     | 30.4s    |
    | CED  | 0.764 [0.740,0.790] | 0.726    | 768      | 11.6s    |

5 次独立分组划分中 CED 5/5 胜出，最差一次(0.730)仍高于 PANNs 最好一次(0.621)。
详见 reports/clip_eval.md、reports/robustness.json。
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import load_backbone  # noqa: E402
from config import (AUDIOSET_EVENT_MAP, BACKBONE, CLASSES, MODELS_DIR,  # noqa: E402
                    N_FFT, SAMPLE_RATE)

EVENT_KEYS = [k for k in CLASSES if k != "noise"]


# ---------------------------------------------------------------- 标签映射
def normalize(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def build_label_index(labels):
    """把 AudioSet 标签表建成 {归一化名: 下标} 以便模糊匹配。"""
    return {normalize(lab): i for i, lab in enumerate(labels)}


def resolve_map(labels, verbose=True):
    """把 config 里的映射表解析成 {事件: [(下标, 标签原文), ...]}。

    映射表的每一项可以是单个标签名，也可以是 `"全名|精简名"` 形式的别名串
    （见 config 里的说明：PANNs 用 AudioSet 全名，CED 用精简名）。
    解析时按顺序取**第一个**能在当前骨干标签表里找到的写法。

    返回 (resolved, unmatched)，unmatched 里记录所有没找到的条目，
    供 `--check-map` 打印出来人工确认。
    """
    index = build_label_index(labels)
    resolved, unmatched = {}, []
    for event, names in AUDIOSET_EVENT_MAP.items():
        hits, seen = [], set()
        for raw in names:
            candidates = raw.split("|") if "|" in raw else [raw]
            found = False
            for name in candidates:
                key = normalize(name)
                if key in index:
                    i = index[key]
                    if i not in seen:
                        seen.add(i)
                        hits.append((i, labels[i]))
                    found = True
                    break
                close = difflib.get_close_matches(key, list(index), n=1,
                                                  cutoff=0.86)
                if close:
                    i = index[close[0]]
                    if i not in seen:
                        seen.add(i)
                        hits.append((i, labels[i]))
                        unmatched.append((name, labels[i], "模糊匹配"))
                    found = True
                    break
            if not found:
                unmatched.append((raw, None, "未找到"))
        resolved[event] = hits
    if verbose:
        total = sum(len(v) for v in resolved.values())
        print(f"[映射] AudioSet {len(labels)} 类中匹配到 {total} 个标签")
        for event, hits in resolved.items():
            print(f"    {event:<8} <- " + "、".join(f"{lab}({i})" for i, lab in hits))
        if unmatched:
            print("[映射] 需要人工确认的条目：")
            for name, got, why in unmatched:
                tip = f" -> 建议改为 {got}" if got else "（该标签不在当前骨干的标签表里，建议删除或换名）"
                print(f"    {name}：{why}{tip}")
    return resolved, unmatched


# ---------------------------------------------------------------- 特征与降级判定
def extract_features(y, sr=SAMPLE_RATE):
    """提取一组可解释的声学特征，既用于降级判定，也用于报告里的特征指纹。"""
    import librosa

    if y.size < N_FFT:
        y = np.pad(y, (0, max(0, N_FFT - y.size)))
    rms = float(np.sqrt(np.mean(y ** 2)))
    frame = librosa.feature.rms(y=y, frame_length=N_FFT,
                                hop_length=N_FFT // 4)[0]
    med = float(np.median(frame)) + 1e-9
    transient = float(np.max(frame) / med)
    peak_db = 20 * np.log10(float(np.max(frame)) + 1e-10)   # 最响那一帧的绝对响度
    # 撞击的补充判据（只看"瞬态比"会误报）：
    #   crest_p95 —— 最响帧 / 95 分位帧。一记拍手只有 1~2 帧很响（比值几十），
    #                而连续的哭喊有大量响帧（比值只有 2~3）。
    #   burst_frac —— 超过 3 倍中位数的帧占比。瞬态很短（<0.35），持续声很长。
    p95 = float(np.percentile(frame, 95)) + 1e-9
    crest_p95 = float(np.max(frame) / p95)
    burst_frac = float(np.mean(frame > 3 * med))
    # 包络起伏 env_cv：帧能量的变异系数。密集撞击（掌声）起伏大；
    # 雨声、风扇这类稳定宽带噪声起伏小 —— 用来区分"密集撞击"和"宽带噪声"。
    env_cv = float(np.std(frame) / (np.mean(frame) + 1e-9))
    # 峰后衰减 decay：物理上"撞击/掉落 = 尖峰 + 快速衰减"。
    # 取最响帧之后 100~200ms 的平均能量 ÷ 最响帧能量。
    # 拍手/掉落：后面就是静音，比值很小；人声起音（喊叫的开头）后面还有持续能量，比值大。
    hop = N_FFT // 4
    idx = int(np.argmax(frame))
    n100 = max(1, int(0.10 * sr / hop))
    after = frame[idx + n100: idx + 2 * n100]
    decay = float((np.mean(after) if after.size else 0.0) / (float(frame[idx]) + 1e-9))
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT).mean()
    flat = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT).mean()
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT).mean()
    S = np.abs(librosa.stft(y, n_fft=N_FFT))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    # 16 个对数频带的能量占比：环境底噪画像 / 相似度比较用（calibration.py）
    edges = np.geomspace(max(50.0, freqs[1]), sr / 2.0, 17)
    band_energy = []
    for i in range(16):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        band_energy.append(float(S[mask].sum()) if mask.any() else 0.0)
    band_sum = sum(band_energy) + 1e-9
    band_profile = [round(v / band_sum, 5) for v in band_energy]
    total = float(S.sum()) + 1e-9
    low = float(S[freqs < 300].sum() / total)          # 低频占比（机器嗡鸣）
    speech = float(S[(freqs >= 300) & (freqs < 3400)].sum() / total)  # 人声频段
    high = float(S[freqs > 4000].sum() / total)        # 高频占比（噪声/冲击）
    # 自相关周期性（机器嗡鸣、哭声的谐波都很强）
    ac = librosa.autocorrelate(y - y.mean())
    ac = ac[:len(ac) // 2] / (ac[0] + 1e-9)
    harmonicity = float(np.max(ac[10:])) if ac.size > 10 else 0.0
    # 谱通量（稳定性：机器声平稳，人声/事件起伏大）
    flux = float(np.mean(np.abs(np.diff(S, axis=1))))
    return {
        "rms_db": 20 * np.log10(rms + 1e-10),
        "transient": transient,
        "peak_db": peak_db,
        "crest_p95": crest_p95,
        "burst_frac": burst_frac,
        "env_cv": env_cv,
        "decay": decay,
        "centroid": float(cent),
        "flatness": float(flat),
        "zcr": float(zcr),
        "low_ratio": low,
        "speech_ratio": speech,
        "high_ratio": high,
        "harmonicity": harmonicity,
        "flux": flux,
        "band_profile": band_profile,
    }


def score_fallback(feat):
    """信号处理降级路径：用规则把特征映射成 8 类事件得分（0~1）。

    公式里的分界点不是拍脑袋定的，是拿 data/_selftest 五类合成音频校准出来的
    （见 tools 里的自测流程）：撞击靠瞬态比、机器靠谐波性+低频占比、
    哭声靠人声频段+谐波性+窄带、争吵靠人声频段+响度+谱通量。

    注：v1 里同一批变量被算了两次、后一次覆盖前一次（调参残留）。
    v2 已清理为单次计算，行为保持不变——被覆盖的正是最终生效的那一版。
    """
    def clip01(x):
        return float(min(1.0, max(0.0, x)))

    loud = clip01((feat["rms_db"] + 45) / 30)                  # -45dBFS 以下算安静
    # 哭声（门限来自真实素材标定：婴儿哭 人声0.61~0.88/低频0.04~0.23，
    #       而引擎 人声0.58/低频0.25、吸尘器 人声0.47 都会被这两个门限排除）
    speech = clip01((feat["speech_ratio"] - 0.62) / 0.15)
    speech_loose = clip01((feat["speech_ratio"] - 0.28) / 0.22)  # 争吵用宽松门限
    harm = clip01((feat["harmonicity"] - 0.35) / 0.35)
    harm_hi = clip01((feat["harmonicity"] - 0.50) / 0.40)      # 机器嗡鸣才有的高周期性
    tonal = clip01((0.30 - feat["flatness"]) / 0.30)           # 越窄带越像音调
    noisy = clip01((feat["flatness"] - 0.05) / 0.35)           # 越宽带越像噪声/冲击
    flat_hi = clip01((feat["flatness"] - 0.005) / 0.06)        # 人声的宽带成分
    flux_sharp = clip01((feat["flux"] - 0.50) / 0.40)          # 争吵的快速起伏
    stable = clip01((0.40 - feat["flux"]) / 0.30)              # 机器声的平稳性
    vocal = clip01((0.25 - feat["zcr"]) / 0.15)                # 排除噪声/冲击（过零率过高）
    rough = clip01((0.75 - feat["harmonicity"]) / 0.35)        # 争吵比哭声"粗"

    # 撞击通路一：孤立瞬态（一记拍手、东西掉落）
    #   阈值来自实测：真实拍手 瞬态比 71~471 / 峰后衰减 0.002~0.019；
    #   持续哭喊 瞬态比 ≤44.8 / 人声起音 衰减 0.28~0.70。
    #   峰值门限 —— 实测真实撞击峰值 -33~-43dBFS，键盘敲击 -41~-46dBFS；
    #              把门限提到 -44dBFS 起算，可以排除安静房间里的细小杂音。
    loud_peak = clip01((feat.get("peak_db", -120.0) + 44.0) / 10.0)
    transient_gate = clip01((feat["transient"] - 40.0) / 40.0)
    decay_gate = clip01((0.15 - feat.get("decay", 1.0)) / 0.10)
    isolated = transient_gate * decay_gate * (0.6 + 0.4 * noisy) * loud_peak

    # 撞击通路二：密集撞击（掌声、整段碎玻璃）
    #   这类声音在 1 秒窗里没有孤立尖峰（瞬态比只有 2~15），但"宽带 + 非谐波 +
    #   低频少 + 包络起伏大"这四条同时成立；雨声/风扇虽然也是宽带，但包络平稳，会被 env_cv 排除。
    #   再加一条响度门限：实测键盘敲击（-35~-46dBFS）也是宽带高起伏，
    #   但比掌声/碎裂（-10~-24dBFS）安静得多，用它把键盘排除掉。
    loud_dense = clip01((feat["rms_db"] + 32.0) / 8.0)
    dense = (clip01((feat["flatness"] - 0.06) / 0.10)
             * clip01((0.50 - feat["harmonicity"]) / 0.35)
             * clip01((0.35 - feat["low_ratio"]) / 0.25)
             * clip01((feat["env_cv"] - 0.60) / 0.60) * loud * loud_dense)
    impact = max(isolated, dense)

    machine = harm_hi * clip01(feat["low_ratio"] / 0.50) * tonal * stable
    cry = speech * harm * clip01(0.5 + (0.35 - feat["flatness"]) / 0.30) \
        * (0.5 + 0.5 * loud)
    quarrel = clip01(0.25 * speech_loose + 0.20 * loud + 0.25 * flux_sharp
                     + 0.15 * flat_hi + 0.15 * rough) * vocal

    # ---- v3 新增四类的纯信号处理判据 ----
    # 这几类的降级判定可信度明显低于模型路径（模型有 AudioSet 语义），
    # 所以打分刻意保守：宁可漏报也不误报，避免"没装模型时满屏假警报"。

    # 玻璃破碎：极短的宽带冲击 + 高频占比高。和撞击的区别在于高频更突出、
    # 且衰减更快（玻璃是脆性断裂，能量瞬间释放）。
    high_energy = clip01((feat["high_ratio"] - 0.25) / 0.30)
    fast_decay = clip01((0.08 - feat.get("decay", 1.0)) / 0.06)
    glass = clip01(feat["transient"] / 60.0) * fast_decay * high_energy \
        * (0.5 + 0.5 * noisy) * loud_peak

    # 警报声：窄带 + 高谐波周期性 + 持续（报警器是纯音/和弦，几乎不可能是自然声）
    # 门限比机器异响更严：要求同时具备"很窄带"和"强周期性"
    alarm = clip01((feat["harmonicity"] - 0.55) / 0.35) \
        * clip01((0.18 - feat["flatness"]) / 0.18) \
        * stable * clip01(feat["env_cv"] / 0.35)

    # 敲门：中低频的短冲击，且必须"响度足够但不算爆响"（排除远处的碰撞）
    mid_ratio = clip01(1.0 - abs(feat["centroid"] - 1200.0) / 1800.0)
    knock = clip01(feat["transient"] / 30.0) * mid_ratio \
        * clip01((0.55 - feat["harmonicity"]) / 0.45) \
        * clip01((feat["peak_db"] + 55.0) / 15.0) \
        * clip01((0.20 - feat.get("decay", 1.0)) / 0.15)

    # 水声/漏水：宽带、低频占比不低、平稳（水流是稳定噪声，没有明显瞬态）
    water = clip01((feat["flatness"] - 0.02) / 0.12) \
        * clip01(feat["env_cv"] / 0.6) \
        * clip01((0.55 - feat["harmonicity"]) / 0.45) \
        * clip01((feat["rms_db"] + 55.0) / 25.0) * stable

    return {"cry": clip01(cry), "quarrel": clip01(quarrel),
            "impact": clip01(impact), "machine": clip01(machine),
            "glass": clip01(glass), "alarm": clip01(alarm),
            "knock": clip01(knock), "water": clip01(water)}


# ---------------------------------------------------------------- 模型路径
def score_model(y, backbone, label_map):
    """主路径：骨干推理 -> 527 类概率 -> 归并成事件得分。

    同时返回嵌入（训练好的探针要用它），一次前向两用，不额外耗时。
    """
    audio = np.asarray(y, dtype=np.float32)[None, :]
    # 一次前向同时拿到 527 类概率与嵌入；tag+embed 各算一遍会翻倍耗时。
    if hasattr(backbone, "tag_and_embed"):
        probs, emb = backbone.tag_and_embed(audio)
        probs, emb = probs[0], emb[0]
    else:                       # PANNs 等未合并的骨干走原路
        probs = backbone.tag(audio)[0]
        emb = backbone.embed(audio)[0]
    labels = backbone.labels()
    scores, evidence = {}, {}
    for event, hits in label_map.items():
        if not hits:
            scores[event] = 0.0
            evidence[event] = "-"
            continue
        best_i, best_p = max(((i, float(probs[i])) for i, _ in hits),
                             key=lambda x: x[1])
        scores[event] = best_p
        evidence[event] = (labels[best_i] if best_i < len(labels)
                           else str(best_i))
    top5 = sorted(((labels[i] if i < len(labels) else str(i), float(probs[i]))
                   for i in range(len(probs))), key=lambda x: -x[1])[:5]
    return scores, top5, evidence, np.asarray(emb, dtype=np.float32).reshape(-1)


# ---------------------------------------------------------------- 迁移学习分类器
CLF = {"models": {}}
USE_CLASSIFIER = True       # --no-clf 可强制回到规则版
USE_CUSTOM = True           # 是否启用「少样本新类」旁路（评测时可置 False）
DEFAULT_PROBE = "probe_{bb}.pkl"


def probe_path(backbone_kind: str | None = None) -> Path:
    """探针文件名带骨干名：换骨干不会误用另一个骨干的探针（维度不同会炸）。"""
    kind = (backbone_kind or BACKBONE).lower()
    return MODELS_DIR / DEFAULT_PROBE.format(bb=kind)


def load_classifier(backbone_kind: str | None = None):
    """加载在该骨干嵌入上训练好的事件探针（含 none 类）。

    v1 的坑：加载失败时只 print 一行警告就静默降级到规则版，
    使用者以为自己用的是训练版。v2 用 `backend` 字段显式暴露当前实际通路。
    """
    kind = (backbone_kind or BACKBONE).lower()
    if kind in CLF["models"]:
        return CLF["models"][kind]

    path = probe_path(kind)
    model = None
    if path.exists():
        try:
            import pickle
            with open(path, "rb") as fh:
                d = pickle.load(fh)
            model = d["model"]
            model._labels = d.get("labels", EVENT_KEYS)
            model._backbone = d.get("backbone", kind)
        except Exception as exc:
            print(f"[警告] 探针加载失败（{path.name}）：{exc}；回退到规则版")
            model = None
    CLF["models"][kind] = model
    return model


# ---------------------------------------------------------------- 对外接口
# 双路融合权重：模型输出与信号处理规则得分取"加权最大"。
# 瞬态类（撞击/玻璃/敲门）模型概率极低而能量突增很可靠，故权重 1.0/0.9；
# 持续类以模型为主，信号处理只作保底。
FUSION_WEIGHT = {
    "cry": 0.7, "quarrel": 0.7,
    "impact": 1.0, "glass": 1.0, "knock": 0.9,
    "machine": 0.9, "alarm": 0.8, "water": 0.8,
}
MODEL_SILENT = 0.05   # 模型概率低于此值视为"模型不表态"

# 模型否决清单：模型高置信度认出这些"非告警声"时，压掉信号处理路的误报
# （键盘声会被信号处理判成"激烈人声"0.47，模型能给出 Typewriter/Typing）。
VETO_LABELS = {"Typewriter", "Typing", "Computer keyboard", "Keys jangling",
               "Mouse", "Clicking", "Clickety-clack"}
VETO_MIN_SCORE = 0.15

# 绝对响度门限：宿舍 -60 dBFS 底噪下模型给水声 0.75~1.00（训练数据里没有
# 极安静样本）。实测底噪 -60~-58、说话 -55~-45、拍桌/警报 -20~-30。
QUIET_ZERO_DB = -60.0   # 低于此响度，所有得分压到 0
QUIET_FULL_DB = -48.0   # 高于此响度，不压制；中间线性过渡


def _normalize_clipping(y):
    """削顶归一化：峰值接近满幅时整体降增益（玻璃 55%、敲门 48%、撞击 10%
    的原始样本 peak=1.000）。训练侧已降增益，推理侧必须同样处理。"""
    import numpy as np

    if y.size == 0:
        return y
    peak = float(np.abs(y).max())
    if peak >= 0.995:
        return (y * (0.85 / peak)).astype(np.float32)
    return y


def classify(y, sr=SAMPLE_RATE, backbone=None, label_map=None,
             force_fallback=False, use_clf=None, backbone_kind=None):
    """识别一个音频片段，返回 (各类得分, 附加信息)。

    `info["backend"]` 明确告诉调用方这次实际走的是哪条路：
        "clf"      —— 骨干嵌入 + 训练好的探针（最好）
        "fusion"   —— 骨干 AudioSet 映射 + 信号处理融合
        "dsp"      —— 纯信号处理降级
    这个字段是为了修 v1 的"静默降级"：探针加载失败时输出看起来一样，
    用户无从知道自己在用规则版。
    """
    use_clf = USE_CLASSIFIER if use_clf is None else use_clf
    # 削顶归一化必须在提取特征之前做（特征和模型都受影响）
    y = _normalize_clipping(np.asarray(y, dtype=np.float32))
    feat = extract_features(y, sr)
    dsp = score_fallback(feat)
    info = {"backend": "dsp", "mode": "dsp", "features": feat, "dsp_scores": dsp,
            "top5": [], "evidence": {}, "source": {k: "dsp" for k in EVENT_KEYS}}
    scores = dict(dsp)

    if force_fallback or backbone is None or label_map is None:
        info["scores"] = scores
        info["label"] = max(scores, key=scores.get)
        info["score"] = scores[info["label"]]
        return scores, info

    try:
        m_scores, top5, evidence, emb = score_model(y, backbone, label_map)
        fused, source = {}, {}
        for key in EVENT_KEYS:
            w = FUSION_WEIGHT[key]
            if m_scores[key] < MODEL_SILENT:
                # 模型不表态时完全采用信号处理判定
                fused[key], source[key] = dsp[key], "dsp"
            elif m_scores[key] >= w * dsp[key]:
                fused[key], source[key] = m_scores[key], "model"
            else:
                fused[key], source[key] = w * dsp[key], "dsp"
        # 否决机制：模型明确认出"键盘/点击"等非告警声 → 本窗不产生任何事件
        if top5:
            top_name, top_score = top5[0]
            if top_name in VETO_LABELS and top_score >= VETO_MIN_SCORE:
                fused = {k: min(v, 0.05) for k, v in fused.items()}
                source = {k: "veto" for k in EVENT_KEYS}
                info["veto"] = f"{top_name}({top_score:.2f})"
        scores = fused
        info.update(mode="fusion", top5=top5, evidence=evidence,
                    model_scores=m_scores, source=source)

        # ---- 第一优先级：训练好的嵌入探针 ----
        if use_clf:
            clf = load_classifier(backbone_kind)
            if clf is not None and emb is not None and emb.size:
                proba = clf.predict_proba(emb.reshape(1, -1))[0]
                classes = list(getattr(clf, "classes_", []))
                p = {c: float(v) for c, v in zip(classes, proba)}

                # 探针只对训练过的类可信：训练过的用探针概率，
                # 没训练过的保留融合路径得分（v2 曾把它们全填 0 并覆盖融合结果）。
                trained = [c for c in classes if c in EVENT_KEYS]
                clf_scores = dict(fused)          # 先用融合结果打底
                for c in trained:
                    clf_scores[c] = p[c]

                # 撞击这一类有物理判据兜底（瞬态检测极可靠），取两者较大值
                if "impact" in clf_scores:
                    clf_scores["impact"] = max(clf_scores["impact"],
                                              0.8 * dsp["impact"])

                if p.get("none", 0.0) >= 0.5:
                    # 探针认为"这不是任何已训练的事件"（正常说话/噪声）
                    # → 只压掉**探针训练过**的那几类，别误伤融合路径覆盖的类别
                    for c in trained:
                        clf_scores[c] = min(clf_scores[c], 0.10)
                    info["clf_none"] = round(p["none"], 3)

                scores = clf_scores
                info["mode"] = "clf"
                info["backend"] = "clf"
                info["clf_proba"] = {k: round(v, 3) for k, v in p.items()}
                info["clf_trained"] = trained
                info["source"] = {k: ("clf" if k in trained else "fusion")
                                  for k in EVENT_KEYS}

        # ---- 少样本新类（方案 A：嵌入质心 + 相对判断）----
        if USE_CUSTOM and emb is not None and emb.size:
            try:
                import custom_classes as cc
                if cc.has_classes():
                    c_sims, base_max = cc.score_relative(emb)
                    c_rules = cc.rules()
                    hit = {}
                    for k, s in c_sims.items():
                        thr = float(c_rules.get(k, {}).get("threshold", 0.7))
                        # 两个条件：够像（绝对阈值），且比最像的基础类还像（相对判断）
                        if s >= thr and s >= base_max:
                            hit[k] = s
                    for k in c_sims:
                        scores[k] = 0.0
                    if hit:
                        best_k = max(hit, key=hit.get)
                        best_s = hit[best_k]
                        # 用户教过的新类优先：压掉基础类的得分，避免同一段声音被报成两类
                        for k in EVENT_KEYS:
                            scores[k] = min(scores[k], 0.30 * (1.0 - best_s))
                        scores[best_k] = best_s
                        info["custom_hit"] = {best_k: round(best_s, 3)}
                        info["mode"] = "custom"
            except Exception as exc:
                info["custom_error"] = str(exc)
    except Exception as exc:
        info["model_error"] = f"{type(exc).__name__}: {exc}"
        if not CLF.get("warned"):
            CLF["warned"] = True
            print(f"[警告] 识别路径异常（已降级为信号处理）：{info['model_error']}")

    # 绝对响度门限：按响度给所有得分乘一个增益（平滑衰减，避免边界跳变）
    rms_db = float(feat.get("rms_db", -120.0))
    if rms_db <= QUIET_ZERO_DB:
        gain = 0.0
    elif rms_db >= QUIET_FULL_DB:
        gain = 1.0
    else:
        gain = (rms_db - QUIET_ZERO_DB) / (QUIET_FULL_DB - QUIET_ZERO_DB)
    if gain < 1.0:
        scores = {k: v * gain for k, v in scores.items()}
        info["quiet_gain"] = round(gain, 3)

    info["scores"] = scores
    info["label"] = max(scores, key=scores.get)
    info["score"] = scores[info["label"]]
    return scores, info


def display_label(key):
    """类别 key -> 中文显示名（内置类别查 CLASSES，自定义类别查注册表）。"""
    if key in CLASSES:
        return CLASSES[key]
    try:
        import custom_classes
        return custom_classes.label_of(key) or key
    except Exception:
        return key


def main():
    p = argparse.ArgumentParser(description="阶段2：环境声音事件识别")
    p.add_argument("files", nargs="*", help="wav 文件")
    p.add_argument("--json", help="把结果写入 json 文件")
    p.add_argument("--fallback-only", action="store_true", help="只用信号处理降级路径")
    p.add_argument("--check-map", action="store_true", help="只检查标签映射表")
    p.add_argument("--top5", action="store_true", help="打印模型 Top-5 标签")
    p.add_argument("--backbone", default=BACKBONE, choices=["ced", "panns"],
                   help=f"骨干网络（默认 {BACKBONE}）")
    p.add_argument("--no-clf", action="store_true", help="禁用探针，走规则版")
    args = p.parse_args()

    bb = label_map = None
    mode_note = "信号处理降级（--fallback-only）"
    if not args.fallback_only:
        loaded, err = load_backbone(args.backbone)
        if loaded is None:
            mode_note = f"信号处理降级（原因：{err}）"
        else:
            bb = loaded
            labels = bb.labels()
            if not labels:
                print("[警告] 骨干未提供标签表，无法做 AudioSet 映射，"
                      "只能依赖探针或信号处理")
            else:
                # 只在 --check-map 时打印完整映射表，正常识别时安静
                label_map, _ = resolve_map(labels, verbose=args.check_map)
            mode_note = f"{bb.name} 骨干"

    if args.check_map:
        return 0 if bb is not None else 1

    print(f"[模式] {mode_note}")
    probe = probe_path(args.backbone)
    print(f"[探针] {probe.name} "
          f"{'存在' if probe.exists() else '不存在（将用融合/规则版）'}\n")

    results = []
    for path_str in args.files:
        path = Path(path_str)
        if not path.exists():
            print(f"[跳过] 找不到 {path}")
            continue
        import librosa
        y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        scores, info = classify(y, sr, bb, label_map,
                                force_fallback=args.fallback_only,
                                use_clf=not args.no_clf,
                                backbone_kind=args.backbone)
        order = sorted(scores.items(), key=lambda x: -x[1])
        print(f"=== {path.name} ===  [{info['backend']}]")
        f = info["features"]
        print(f"  特征: 响度 {f['rms_db']:.1f}dBFS  瞬态比 {f['transient']:.1f}  "
              f"谐波性 {f['harmonicity']:.2f}  谱平坦度 {f['flatness']:.4f}  "
              f"谱通量 {f['flux']:.2f}")
        print(f"        低频占比 {f['low_ratio']:.2f}  人声频段 {f['speech_ratio']:.2f}  "
              f"高频占比 {f['high_ratio']:.2f}  谱质心 {f['centroid']:.0f}Hz  "
              f"过零率 {f['zcr']:.3f}")
        for key, val in order:
            tag = ""
            if info["backend"] == "clf":
                tag = "  <- 训练好的探针"
                if info.get("clf_none") is not None:
                    tag = f"  <- 探针判为「无事件」(none={info['clf_none']})，已压制"
            if key in (info.get("custom_hit") or {}):
                tag = "  <- 少样本自定义类"
            elif info["mode"] == "fusion":
                if info["source"][key] == "model":
                    tag = f"  <- 骨干（{info['evidence'].get(key, '-')}）"
                elif info["model_scores"][key] < MODEL_SILENT:
                    tag = "  <- 信号处理（骨干未响应）"
                else:
                    tag = "  <- 信号处理（融合保底）"
            bar = "#" * int(val * 30)
            print(f"  {display_label(key):<9} {val:5.3f} |{bar:<30}|{tag}")
        if info["backend"] == "clf":
            proba = info.get("clf_proba", {})
            if proba:
                print("  探针概率: " + "  ".join(
                    f"{display_label(k)}={v:.2f}" for k, v in
                    sorted(proba.items(), key=lambda x: -x[1])))
        elif info["mode"] == "fusion" and args.top5:
            print("  骨干 Top-5: " + "、".join(f"{n}({s:.2f})" for n, s in info["top5"]))
        print()
        results.append({"file": path.name, "backend": info["backend"],
                        "mode": info["mode"],
                        "scores": scores, "label": info["label"],
                        "score": info["score"], "features": info["features"]})

    if args.json and results:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"[完成] 结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
