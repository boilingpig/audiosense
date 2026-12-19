"""
全局配置：所有脚本共用，改参数只改这里。
阶段 0 / 1 只用到前一半，阶段 2 以后再用到 AUDIOSET_EVENT_MAP。
"""
import os
from pathlib import Path
import sys

# Windows 控制台默认 GBK，中文/® 会抛 UnicodeEncodeError；统一改成 UTF-8 行缓冲。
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

# HF 缓存指到项目内 .hfcache/：Windows 受限权限下默认缓存目录建不了子目录，
# CED 走 trust_remote_code 会 PermissionError。setdefault 保留用户已有设置。
_HF_CACHE = ROOT / ".hfcache"
_HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_CACHE))
os.environ.setdefault("HF_MODULES_CACHE", str(_HF_CACHE / "modules"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# 强制离线：权重由 _tools/fetch_models.py 下到 models/ 本地目录，
# 否则断网时会卡超时再静默降级到信号处理路径。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # 原始录音：cry_01.wav / quarrel_02.wav ...
PROCESSED_DIR = DATA_DIR / "processed"  # 滑窗切片后的结果
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGS_DIR = REPORTS_DIR / "figs"       # 交付给报告的图片
STATIC_DIR = ROOT / "static"          # 阶段4 网页

# DESED 公开评测集：演示音源 + 事件级评测测试集（_tools/fetch_desed.py 生成）
DESED_EVAL_DIR = DATA_DIR / "eval_desed" / "wav"

# ESC-50 解包后的音频（wav/<业务类别>/*.wav），补 DESED 缺的哭泣/玻璃/敲门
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
CLASSES = {
    "cry": "哭泣",
    # v7 从「争吵」改名：训练数据是 RAVDESS 单人愤怒朗读，不是两人争吵；
    # AudioSet 也没有 Quarrel 标签。宿舍实测静音/说话/假哭/拍桌全被判成争吵，
    # 所以如实改名为「激烈人声」。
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
# PANNs CNN14 要 32kHz（每次推理需重采样）；CED 原生吃 16kHz。
MODEL_SR = 32000

# 默认骨干；"panns" 是原方案，留作对照（reports/backbone_compare.md）。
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

# ---------------- AudioSet 527 类 -> 业务事件 ----------------
# 换骨干会换标签名：PANNs 用全名（"Crying, sobbing"），CED 用精简名（"Crying"）。
# 两种写法都用 `|` 分隔维护，resolve_map 取第一个能匹配上的。
def _alias(*names):
    """一个标签的多种写法，按优先级排列，用 | 连接后交给映射解析器。"""
    return "|".join(names)


AUDIOSET_EVENT_MAP = {
    # 哭泣
    "cry": [_alias("Crying, sobbing", "Crying"),
            _alias("Baby cry, infant cry", "Baby cry"),
            "Whimper",
            _alias("Wail, moan", "Wail")],
    # 激烈人声：喊叫 + 多人杂乱说话
    "quarrel": ["Shout", "Yell", "Bellow", "Children shouting", "Screaming",
                "Chatter",
                _alias("Hubbub, speech noise, speech babble", "Hubbub")],
    # 撞击/掉落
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
    # 机器异响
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

    # ---- v3 新增四类 ----
    "glass": ["Glass", "Shatter",
              _alias("Smash, crash", "Smash"),
              "Breaking", "Crockery breaking",
              _alias("Chink, clink", "Chink")],
    # 警报声
    "alarm": [_alias("Smoke detector, smoke alarm", "Smoke detector"),
              "Fire alarm", "Siren", "Alarm", "Alarm clock",
              "Buzzer", "Reversing beeps"],
    # 敲门
    "knock": ["Knock", "Tap", "Door", "Doorbell", "Slam"],
    # 水声异常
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
