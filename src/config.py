"""
全局配置：所有脚本共用，改参数只改这里。
阶段 0 / 1 只用到前一半，阶段 2 以后再用到 AUDIOSET_EVENT_MAP。
"""
import os
from pathlib import Path
import sys

# Windows 控制台默认 GBK，遇到设备名里的 ® 之类字符会直接抛 UnicodeEncodeError。
# 统一把标准输出改成 UTF-8 + 行缓冲，保证中文能打印、且被管道接管时进度也能实时看到。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ---------------- 路径 ----------------
ROOT = Path(__file__).resolve().parents[1]

# ⚠️ 必须在 import transformers 之前设置 HuggingFace 缓存目录。
# 原因（本项目实测）：Windows 上受限权限下，Python 进程无法在
# `C:\Users\<用户>\.cache\huggingface\modules` 下创建子目录，
# CED 走 trust_remote_code 时会抛
#     PermissionError: [WinError 5] 拒绝访问
# 把缓存指到项目内的 .hfcache/ 就绕开了。
# 这里用 setdefault：如果用户自己在环境里设了 HF_HOME，尊重用户的设置。
_HF_CACHE = ROOT / ".hfcache"
_HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_CACHE))
os.environ.setdefault("HF_MODULES_CACHE", str(_HF_CACHE / "modules"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# ⚠️ 必须离线：CED 的权重是 `_tools/fetch_models.py` 直接下到 models/ced-base/
# 的本地目录，transformers 加载时**不应**再尝试连 huggingface.co。
# 否则网络不通时它会先卡在超时上，然后抛
#     OSError: We couldn't connect to 'https://huggingface.co' ...
# 于是整个系统静默降级到信号处理路径（实测踩到）。
# 这里强制离线，保证"有本地权重就能跑"。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# 国内网络下可选：设 HF_ENDPOINT=https://hf-mirror.com 走镜像
# （但本项目下载走 _tools/fetch.py，不依赖 HF 的下载器）

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # 原始录音：cry_01.wav / quarrel_02.wav ...
PROCESSED_DIR = DATA_DIR / "processed"  # 滑窗切片后的结果
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGS_DIR = REPORTS_DIR / "figs"       # 交付给报告的图片
STATIC_DIR = ROOT / "static"          # 阶段4 网页

# 公开评测集（DESED public eval）。由 `python _tools/fetch_desed.py` 生成。
# 它同时充当"没录素材时的演示音源"和"事件级评测的测试集"。
DESED_EVAL_DIR = DATA_DIR / "eval_desed" / "wav"

# ESC-50 解包后的音频（`_tools/fetch_esc50.py` 生成），结构是 wav/<业务类别>/*.wav。
# 它补上了 DESED 缺失的哭泣 / 玻璃破碎 / 敲门，也是训练 8 类探针的数据来源。
ESC50_DIR = DATA_DIR / "esc50" / "wav"

# ---------------- 音频参数（全项目统一，别中途改）----------------
SAMPLE_RATE = 16000   # 16kHz 单声道，够用且所有预训练模型都吃这个
WIN_SEC = 1.0         # 滑窗长度（秒）
HOP_SEC = 0.5         # 滑窗步长（秒）
SILENCE_DBFS = -50.0  # 低于这个响度的窗口当静音丢掉

# 特征参数（画梅尔谱用）
N_FFT = 1024
N_MELS = 64
FMIN = 50
FMAX = 8000
FEATURE_HOP = 160     # 10ms 一帧，只用于画图和分析

# ---------------- 业务类别（文件名前缀必须用这些 key）----------------
# 目录名 -> 中文名。录素材时用 key 当文件名前缀，例如 cry_01.wav
CLASSES = {
    "cry": "哭泣",
    # ⚠️ 这里原本叫「争吵」，v7 改名为「激烈人声」。原因是一次实测诊断：
    #
    #   本类训练数据来自 RAVDESS 的 angry（单人、录音棚、按剧本朗读情绪），
    #   本质是「用愤怒语气说话」，**不是两人以上的争吵**。
    #   而 AudioSet 527 类里根本没有 Quarrel/Argument/Fight 这类标签。
    #
    #   后果：模型学成了「有人说话 + 语气激烈 → 争吵」，
    #   而"有人说话"太容易满足，导致宿舍里**静音/说话/假哭/拍桌全被判成争吵**。
    #
    #   实测（正常信噪比录音）：
    #     宿舍静音 -> 争吵 1.00    正常说话 -> 争吵 1.00
    #     成人假哭 -> 争吵 1.00    拍桌子   -> 争吵 0.96
    #
    #   想真正检测「争吵」需要真实的多人冲突对话录音（涉及隐私，公开数据集极少）。
    #   本项目数据条件不具备，所以**如实改名**：它检测的是"激烈的人声"，
    #   不是语义上的"争吵"。这样用户预期与系统行为一致。
    "quarrel": "激烈人声",
    "impact": "撞击/掉落",
    "machine": "机器异响",
    # v3 新增：四类都有明确的现实用途，且都是 AudioSet 原生类别
    "glass": "玻璃破碎",
    "alarm": "警报声",
    "knock": "敲门",
    "water": "水声/漏水",
    "noise": "背景噪声",      # 负样本，必须录！防止演示时疯狂误报
}

# ---------------- 阶段2 模型 ----------------
# 预训练模型偏好的输入采样率。PANNs CNN14 要 32kHz，全项目统一 16kHz，
# 所以用它时每次推理都要重采样；CED 原生吃 16kHz，没有这一步开销。
MODEL_SR = 32000

# 用哪个骨干当"耳朵"。可选 "ced"（默认，推荐）/ "panns"（原方案，留作对照）。
# 实测依据见 reports/backbone_compare.md 与 reports/clip_eval.md：
#   PANNs CNN14  mAP=0.546   2048 维   探针训练 30.4s
#   CED-Base     mAP=0.764   768 维    探针训练 11.6s
# 5 次独立分组划分中 CED 全胜，且最差一次(0.730)仍高于 PANNs 最好一次(0.621)。
BACKBONE = "ced"

# CED-Base（小米，ICASSP 2024）：AudioSet mAP 0.500 / 86M 参数 / 768 维嵌入
CED_BACKBONE_DIR = MODELS_DIR / "ced-base"
CED_REPO = "mispeech/ced-base"
CED_MIRROR_URL = ("https://huggingface.co/mispeech/ced-base/resolve/main/")

# PANNs CNN14（原方案，保留对照）：AudioSet mAP 0.431 / 80.8M 参数 / 2048 维嵌入
MODEL_CHECKPOINT = MODELS_DIR / "Cnn14_mAP=0.431.pth"
PANNS_CHECKPOINT = MODEL_CHECKPOINT
PANNS_REPO = "thelou1s/panns-inference"
MODEL_MIRROR_URL = ("https://huggingface.co/thelou1s/panns-inference/resolve/main/"
                    "Cnn14_mAP%3D0.431.pth")

# ---------------- 阶段2 用：AudioSet 527类 -> 我们的4类事件 ----------------
# 预训练模型输出的都是 AudioSet 标签，需要映射成业务事件。
#
# ⚠️ 换骨干会换掉一批标签名（这是本项目实测踩到的坑，写在这里免得后人重踩）：
#   PANNs / 官方 AudioSet 用**全名**： "Crying, sobbing" / "Thump, thud"
#   CED 的 config.json 用**精简名**： "Crying" / "Thump"
# 如果只按一种写法维护映射表，换骨干后会出现"哭泣类一个标签都没匹配上"，
# 而代码不会报错——只是静默地少了一整类证据。
#
# v2 的解决办法：同时维护两种写法（用 `|` 分隔全名与精简名），
# `infer.resolve_map` 会取第一个能匹配上的。这样两套骨干都能用。
def _alias(*names):
    """一个标签的多种写法，按优先级排列，用 | 连接后交给映射解析器。"""
    return "|".join(names)


AUDIOSET_EVENT_MAP = {
    # 哭泣：人声类里最特异的四类
    "cry": [_alias("Crying, sobbing", "Crying"),
            _alias("Baby cry, infant cry", "Baby cry"),
            "Whimper",
            _alias("Wail, moan", "Wail")],
    # 争吵：喊叫 + 多人杂乱说话（后者用来覆盖"吵架时听不清内容"的情况）
    "quarrel": ["Shout", "Yell", "Bellow", "Children shouting", "Screaming",
                "Chatter",
                _alias("Hubbub, speech noise, speech babble", "Hubbub")],
    # 撞击/掉落：孤立撞击 + 碎裂 + 掌声（密集撞击）+ 硬币/揉纸/滴水等细小撞击
    "impact": ["Clapping", "Applause", "Tap", "Knock", "Bang",
               _alias("Thump, thud", "Thump"),
               "Clang", "Clatter",
               _alias("Chink, clink", "Chink"),
               "Shatter", "Glass",
               _alias("Smash, crash", "Smash"),
               "Breaking", "Crack", "Finger snapping",
               _alias("Slap, smack", "Slap"),
               _alias("Whack, thwack", "Whack"),
               "Coin (dropping)",
               _alias("Crumpling, crinkling", "Crumpling"),
               "Tearing", "Drip"],
    # 机器异响：发动机/家电运转 + 告警提示音 + 机械摩擦
    "machine": ["Aircraft engine", "Jet engine", "Engine",
                "Light engine (high frequency)", "Medium engine (mid frequency)",
                "Heavy engine (low frequency)", "Engine knocking", "Engine starting",
                "Idling", "Vacuum cleaner", "Mechanical fan", "Pump (liquid)",
                "Drill",
                _alias("Dental drill, dentist's drill", "Dental drill"),
                "Chainsaw", "Sawing",
                "Lawn mower", "Air conditioning", "Blender", "Power tool",
                "Sewing machine", "Hum", "Mains hum", "Buzz", "Buzzer",
                _alias("Beep, bleep", "Beep"),
                "Reversing beeps", "Alarm", "Alarm clock",
                _alias("Smoke detector, smoke alarm", "Smoke detector"),
                "Fire alarm", "Siren",
                "Gears",
                _alias("Ratchet, pawl", "Ratchet"),
                "Clock", "Tick", "Tick-tock",
                "Squeal", "Scrape"],

    # ---- v3 新增四类：都是 AudioSet 原生类别，且都有明确的现实意义 ----
    # 玻璃破碎：安防监控里最重要的报警事件之一
    "glass": ["Glass", "Shatter",
              _alias("Smash, crash", "Smash"),
              "Breaking", "Crockery breaking",
              _alias("Chink, clink", "Chink")],
    # 警报声：火灾报警器 / 烟雾报警器 / 汽笛 / 蜂鸣器 —— 安防核心事件
    "alarm": [_alias("Smoke detector, smoke alarm", "Smoke detector"),
              "Fire alarm", "Siren", "Alarm", "Alarm clock",
              "Buzzer", "Reversing beeps"],
    # 敲门：独居/安防场景的典型事件
    "knock": ["Knock", "Tap", "Door", "Doorbell", "Slam"],
    # 水声异常：流水 / 漏水 / 滴水的持续声（漏水监测）
    "water": ["Running water", "Water", "Drip",
              _alias("Splashing, sploshing", "Splash")],
}

# 类别的展示元信息：中文名、严重级别、图标。
# 严重级别决定告警颜色与排序（critical > warning > info）。
EVENT_META = {
    "cry":     {"cn": "哭泣",     "level": "info",     "icon": "哭"},
    "quarrel": {"cn": "争吵",     "level": "warning",  "icon": "吵"},
    "impact":  {"cn": "撞击/掉落", "level": "critical", "icon": "撞"},
    "machine": {"cn": "机器异响",  "level": "warning",  "icon": "机"},
    "glass":   {"cn": "玻璃破碎",  "level": "critical", "icon": "碎"},
    "alarm":   {"cn": "警报声",    "level": "critical", "icon": "警"},
    "knock":   {"cn": "敲门",      "level": "info",     "icon": "敲"},
    "water":   {"cn": "水声/漏水", "level": "info",     "icon": "水"},
}
