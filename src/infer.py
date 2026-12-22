# -*- coding: utf-8 -*-
"""阶段 2：环境声音事件识别（预训练模型 + 信号处理降级双路）

用法：
    python src/infer.py data/raw/cry_01.wav                 # 单文件识别，打印 Top-5 与四类得分
    python src/infer.py data/raw/*.wav --json out.json      # 批量识别，结果存 json
    python src/infer.py data/raw/cry_01.wav --fallback-only # 强制走信号处理降级路径
    python src/infer.py --check-map                         # 检查标签映射表哪些名字对不上

设计说明（对应文档1 的 3.4.3 与异常处理）：
    主路径：PANNs CNN14（AudioSet 527 类预训练）→ 概率 → 按映射表归并为四类业务事件。
    降级路径：模型权重缺失 / 没网 / 加载失败时，用 log-Mel 统计特征 + 规则打分，
              保证系统在离线演示环境下依然可用。
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (AUDIOSET_EVENT_MAP, CLASSES, FMAX, FMIN, MODEL_CHECKPOINT,  # noqa: E402
                    MODEL_MIRROR_URL, MODELS_DIR, N_FFT, N_MELS, SAMPLE_RATE)

MODEL_SR = 32000        # PANNs 预训练模型的输入采样率
EVENT_KEYS = ["cry", "quarrel", "impact", "machine"]


# ---------------------------------------------------------------- 标签映射
def normalize(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def build_label_index(labels):
    """把 AudioSet 标签表建成 {归一化名: 下标} 以便模糊匹配。"""
    return {normalize(lab): i for i, lab in enumerate(labels)}


def resolve_map(labels, verbose=True):
    """把 config 里的映射表解析成 {事件: [(下标, 标签原文), ...]}，并报告对不上的名字。"""
    index = build_label_index(labels)
    resolved, unmatched = {}, []
    for event, names in AUDIOSET_EVENT_MAP.items():
        hits = []
        for name in names:
            key = normalize(name)
            if key in index:
                hits.append((index[key], labels[index[key]]))
                continue
            close = difflib.get_close_matches(key, list(index), n=2, cutoff=0.82)
            if close:
                hits.append((index[close[0]], labels[index[close[0]]]))
                unmatched.append((name, labels[index[close[0]]], "模糊匹配"))
            else:
                unmatched.append((name, None, "未找到"))
        resolved[event] = hits
    if verbose:
        total = sum(len(v) for v in resolved.values())
        print(f"[映射] AudioSet 527 类中匹配到 {total} 个标签")
        for event, hits in resolved.items():
            print(f"    {event:<8} <- " + "、".join(f"{lab}({i})" for i, lab in hits))
        if unmatched:
            print("[映射] 需要人工确认的条目：")
            for name, got, why in unmatched:
                tip = f" -> 建议改为 {got}" if got else "（该标签在 AudioSet 中不存在，建议删除或换名）"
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
    }


def score_fallback(feat):
    """信号处理降级路径：用规则把特征映射成四类事件得分（0~1）。

    公式里的分界点不是拍脑袋定的，是拿 data/_selftest 五类合成音频校准出来的
    （见 tools 里的自测流程）：撞击靠瞬态比、机器靠谐波性+低频占比、
    哭声靠人声频段+谐波性+窄带、争吵靠人声频段+响度+谱通量。
    """
    def clip01(x):
        return float(min(1.0, max(0.0, x)))

    loud = clip01((feat["rms_db"] + 45) / 30)                  # -45dBFS 以下算安静
    # 哭声（门限来自真实素材标定：婴儿哭 人声0.61~0.88/低频0.04~0.23，
    #       而引擎 人声0.58/低频0.25、吸尘器 人声0.47 都会被这两个门限排除）
    speech = clip01((feat["speech_ratio"] - 0.62) / 0.15)
    low_gate = clip01((0.20 - feat["low_ratio"]) / 0.15)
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

    machine = harm * clip01(feat["low_ratio"] / 0.30) * tonal * stable
    cry = speech * low_gate * harm * clip01(0.5 + (0.35 - feat["flatness"]) / 0.30) \
        * (0.5 + 0.5 * loud)
    quarrel = clip01(0.25 * speech_loose + 0.20 * loud + 0.25 * flux_sharp
                     + 0.15 * flat_hi + 0.15 * rough) * vocal
    machine = harm_hi * clip01(feat["low_ratio"] / 0.50) * tonal * stable
    cry = speech * harm * clip01(0.5 + (0.35 - feat["flatness"]) / 0.30) * (0.5 + 0.5 * loud)
    quarrel = clip01(0.25 * speech_loose + 0.20 * loud + 0.25 * flux_sharp
                     + 0.15 * flat_hi + 0.15 * rough) * vocal
    return {"cry": clip01(cry), "quarrel": clip01(quarrel),
            "impact": clip01(impact), "machine": clip01(machine)}


# ---------------------------------------------------------------- 模型路径
def load_tagger(model_name="Cnn14"):
    """加载预训练音频事件模型；失败则返回 (None, 原因)。

    权重默认放项目内 models/Cnn14_mAP=0.431.pth。
    注意：panns_inference 自带下载逻辑用的是 wget（Windows 没有），
    所以本项目改为自己下载权重、显式传路径，顺便实现离线可用。
    """
    try:
        import torch
        from panns_inference import AudioTagging
    except Exception as exc:
        return None, f"未安装 torch / panns-inference（{exc}）"

    ckpt = MODEL_CHECKPOINT
    if not ckpt.exists():
        return None, (
            f"找不到模型权重 {ckpt.name}。请下载后放到 {ckpt.parent}：\n"
            f"        官方：https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth\n"
            f"        镜像：{MODEL_MIRROR_URL}")
    try:
        tagger = AudioTagging(checkpoint_path=str(ckpt), device="cpu")
    except Exception as exc:
        return None, f"加载模型权重失败（{exc}）"
    labels = getattr(tagger, "labels", None)
    if labels is None:
        try:
            from panns_inference import labels as labels
        except Exception:
            labels = None
    return (tagger, labels), None


def score_model(y, sr, tagger, labels, label_map):
    """主路径：模型推理 -> 527 类概率 -> 归并成四类事件得分。

    同时返回 2048 维嵌入（训练好的分类器要用它），一次前向两用，不额外耗时。
    """
    import librosa

    if sr != MODEL_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=MODEL_SR)
    audio = np.asarray(y, dtype=np.float32)[None, :]
    clipwise, embedding = tagger.inference(audio)
    probs = np.asarray(clipwise)[0]
    scores, evidence = {}, {}
    for event, hits in label_map.items():
        if not hits:
            scores[event] = 0.0
            evidence[event] = "-"
            continue
        best_i, best_p = max(((i, float(probs[i])) for i, _ in hits),
                             key=lambda x: x[1])
        scores[event] = best_p
        evidence[event] = labels[best_i]
    top5 = sorted(((labels[i], float(probs[i])) for i in range(len(probs))),
                  key=lambda x: -x[1])[:5]
    emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
    return scores, top5, evidence, emb


# ---------------------------------------------------------------- 迁移学习分类器
CLF = {"model": None, "labels": None, "loaded": False}
USE_CLASSIFIER = True       # 训练好分类器后置 True；--no-clf 可强制回到规则版
USE_CUSTOM = True           # 是否启用「少样本新类」旁路（评测时可置 False）


def load_classifier():
    """加载在 PANNs 嵌入上训练好的 4+1 类分类器（models/event_clf.pkl）。"""
    if CLF["loaded"]:
        return CLF["model"]
    CLF["loaded"] = True
    path = MODELS_DIR / "event_clf.pkl"
    if not path.exists():
        return None
    try:
        import pickle
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        CLF["model"] = d["model"]
        CLF["labels"] = d.get("labels", EVENT_KEYS)
        return CLF["model"]
    except Exception as exc:
        print(f"[警告] 分类器加载失败：{exc}")
        return None


# ---------------------------------------------------------------- 对外接口
# 双路融合权重：模型输出与信号处理规则得分取"加权最大"。
# 依据：撞击/掉落是瞬态事件，预训练模型在一个 1 秒窗里往往只给零点零几的概率，
#       而帧能量突增检测非常可靠，因此撞击完全信任信号处理路；
#       哭声/争吵是持续事件，以模型为主，信号处理只作为保底（离线降级）。
FUSION_WEIGHT = {"cry": 0.7, "quarrel": 0.7, "impact": 1.0, "machine": 0.9}
MODEL_SILENT = 0.05   # 模型概率低于此值视为"模型不表态"

# 模型否决清单：这些是"已知的非告警声"。模型高置信度认出它们时，
# 直接压掉信号处理路可能产生的误报。
# 实测依据：键盘声（-19dBFS 的 loud 样本）会被信号处理判成"争吵"0.47，
# 而模型能明确给出 Typewriter / Typing / Keys jangling。
VETO_LABELS = {"Typewriter", "Typing", "Computer keyboard", "Keys jangling",
               "Mouse", "Clicking", "Clickety-clack"}
VETO_MIN_SCORE = 0.15


def classify(y, sr=SAMPLE_RATE, tagger=None, labels=None, label_map=None,
             force_fallback=False):
    """识别一个音频片段，返回 (四类得分, 附加信息)。

    三条路，优先级从高到低：
      1) 迁移学习分类器（在 PANNs 嵌入上训练，5 类含 none）——有就跑它；
      2) 双路融合：AudioSet 527 类映射 + 信号处理规则；
      3) 纯信号处理（没模型时的降级路径）。
    撞击/掉落始终与信号处理的瞬态证据取较大值：这是物理规律，学习模型也未必更稳。
    """
    feat = extract_features(y, sr)
    dsp = score_fallback(feat)
    info = {"mode": "dsp", "features": feat, "dsp_scores": dsp,
            "top5": [], "evidence": {}, "source": {k: "dsp" for k in EVENT_KEYS}}
    scores = dict(dsp)

    if not force_fallback and tagger is not None and label_map is not None:
        try:
            m_scores, top5, evidence, emb = score_model(y, sr, tagger, labels, label_map)
            fused, source = {}, {}
            for key in EVENT_KEYS:
                w = FUSION_WEIGHT[key]
                if m_scores[key] < MODEL_SILENT:
                    # 模型对这类事件没有任何响应（概率接近 0）时视为"不表态"，
                    # 完全采用信号处理判定，避免把可靠的特征证据打折压到阈值以下。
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

            # ---- 第一优先级：训练好的嵌入分类器 ----
            if USE_CLASSIFIER:
                clf = load_classifier()
                if clf is not None and emb is not None and emb.size:
                    proba = clf.predict_proba(emb.reshape(1, -1))[0]
                    classes = list(getattr(clf, "classes_", []))
                    p = {c: float(v) for c, v in zip(classes, proba)}
                    clf_scores = {k: p.get(k, 0.0) for k in EVENT_KEYS}
                    clf_scores["impact"] = max(clf_scores["impact"],
                                               0.8 * dsp["impact"])
                    if p.get("none", 0.0) >= 0.5:
                        # 分类器认为"这不是任何一类事件"（正常说话/噪声）→ 压掉告警
                        clf_scores = {k: min(v, 0.10) for k, v in clf_scores.items()}
                        info["clf_none"] = round(p["none"], 3)
                    scores = clf_scores
                    info["mode"] = "clf"
                    info["clf_proba"] = {k: round(v, 3) for k, v in p.items()}
                    info["source"] = {k: "clf" for k in EVENT_KEYS}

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
            info["model_error"] = str(exc)
            if not CLF.get("warned"):
                CLF["warned"] = True
                print(f"[警告] 识别路径异常（已降级为信号处理）：{type(exc).__name__}: {exc}")

    info["scores"] = scores
    info["label"] = max(scores, key=scores.get)
    info["score"] = scores[info["label"]]
    return scores, info


def display_label(key):
    """类别 key -> 中文显示名（内置四类查 CLASSES，自定义类别查注册表）。"""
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
    args = p.parse_args()

    if args.check_map:
        loaded, err = load_tagger()
        if loaded is None:
            print(f"[错误] 无法加载模型做映射检查：{err}")
            return 1
        _, labels = loaded
        resolve_map(labels)
        return 0

    tagger = labels = label_map = None
    mode_note = "信号处理降级（--fallback-only）"
    if not args.fallback_only:
        loaded, err = load_tagger()
        if loaded is None:
            mode_note = f"信号处理降级（原因：{err}）"
        else:
            tagger, labels = loaded
            label_map, _ = resolve_map(labels)
            mode_note = "PANNs CNN14 预训练模型"

    print(f"[模式] {mode_note}\n")

    results = []
    for path_str in args.files:
        path = Path(path_str)
        if not path.exists():
            print(f"[跳过] 找不到 {path}")
            continue
        import librosa
        y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        scores, info = classify(y, sr, tagger, labels, label_map,
                                force_fallback=args.fallback_only)
        order = sorted(scores.items(), key=lambda x: -x[1])
        print(f"=== {path.name} ===")
        f = info["features"]
        print(f"  特征: 响度 {f['rms_db']:.1f}dBFS  瞬态比 {f['transient']:.1f}  "
              f"谐波性 {f['harmonicity']:.2f}  谱平坦度 {f['flatness']:.4f}  "
              f"谱通量 {f['flux']:.2f}")
        print(f"        低频占比 {f['low_ratio']:.2f}  人声频段 {f['speech_ratio']:.2f}  "
              f"高频占比 {f['high_ratio']:.2f}  谱质心 {f['centroid']:.0f}Hz  "
              f"过零率 {f['zcr']:.3f}")
        for key, val in order:
            tag = ""
            if info["mode"] == "clf":
                tag = "  <- 训练好的分类器"
                if info.get("clf_none") is not None:
                    tag = f"  <- 分类器判为「无事件」(none={info['clf_none']})，已压制"
            elif info["mode"] == "fusion":
                if info["source"][key] == "model":
                    tag = f"  <- 模型（{info['evidence'].get(key, '-')}）"
                elif info["model_scores"][key] < MODEL_SILENT:
                    tag = "  <- 信号处理（模型未响应）"
                else:
                    tag = "  <- 信号处理（融合保底）"
            bar = "#" * int(val * 30)
            print(f"  {display_label(key):<12} {val:5.3f} |{bar:<30}|{tag}")
        if info["mode"] == "clf":
            proba = info.get("clf_proba", {})
            if proba:
                print("  分类器概率: " + "  ".join(
                    f"{CLASSES.get(k, k)}={v:.2f}" for k, v in
                    sorted(proba.items(), key=lambda x: -x[1])))
        elif info["mode"] == "fusion":
            if args.top5:
                print("  模型 Top-5: " + "、".join(f"{n}({s:.2f})" for n, s in info["top5"]))
        else:
            print(f"  [降级模式] {info.get('model_error', '')}")
        print()
        results.append({"file": path.name, "mode": info["mode"],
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
