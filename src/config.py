"""
全局配置：所有脚本共用，改参数只改这里。
阶段 0 / 1 只用到前一半，阶段 2 以后再用到 AUDIOSET_EVENT_MAP。
"""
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
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # 原始录音：cry_01.wav / quarrel_02.wav ...
PROCESSED_DIR = DATA_DIR / "processed"  # 滑窗切片后的结果
UPLOAD_DIR = DATA_DIR / "uploads"     # 网页上传的录音（用户输入 -> 保存 -> 识别）
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGS_DIR = REPORTS_DIR / "figs"       # 交付给报告的图片
STATIC_DIR = ROOT / "static"          # 阶段4 网页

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
    "quarrel": "争吵",
    "impact": "撞击/掉落",
    "machine": "机器异响",
    "noise": "背景噪声",      # 负样本，必须录！防止演示时疯狂误报
}

# ---------------- 阶段2 模型 ----------------
# PANNs CNN14 权重（AudioSet 527 类预训练）。放在项目内，便于离线与迁移。
MODEL_CHECKPOINT = MODELS_DIR / "Cnn14_mAP=0.431.pth"
# 官方权重在 Zenodo（国内常常超时），国内可用 hf-mirror 镜像：
MODEL_MIRROR_URL = ("https://hf-mirror.com/thelou1s/panns-inference/resolve/main/"
                    "Cnn14_mAP%3D0.431.pth")

# ---------------- 阶段2 用：AudioSet 527类 -> 我们的4类事件 ----------------
# 预训练模型（PANNs CNN14 / YAMNet）输出的是 AudioSet 标签，需要映射成业务事件。
# 阶段2 拿到真实的 Top-5 输出后，再来这里补充/调整。
AUDIOSET_EVENT_MAP = {
    # 哭泣：人声类里最特异的四类
    "cry": ["Crying, sobbing", "Baby cry, infant cry", "Whimper", "Wail, moan"],
    # 争吵：喊叫 + 多人杂乱说话（后者用来覆盖"吵架时听不清内容"的情况）
    "quarrel": ["Shout", "Yell", "Bellow", "Children shouting", "Screaming",
                "Chatter", "Hubbub, speech noise, speech babble"],
    # 撞击/掉落：孤立撞击 + 碎裂 + 掌声（密集撞击）+ 硬币/揉纸/滴水等细小撞击
    "impact": ["Clapping", "Applause", "Tap", "Knock", "Bang", "Thump, thud",
               "Clang", "Clatter", "Chink, clink", "Shatter", "Glass",
               "Smash, crash", "Breaking", "Crack", "Finger snapping",
               "Slap, smack", "Whack, thwack", "Coin (dropping)",
               "Crumpling, crinkling", "Tearing", "Drip"],
    # 机器异响：发动机/家电运转 + 告警提示音 + 机械摩擦
    "machine": ["Aircraft engine", "Jet engine", "Engine",
                "Light engine (high frequency)", "Medium engine (mid frequency)",
                "Heavy engine (low frequency)", "Engine knocking", "Engine starting",
                "Idling", "Vacuum cleaner", "Mechanical fan", "Pump (liquid)",
                "Drill", "Dental drill, dentist's drill", "Chainsaw", "Sawing",
                "Lawn mower", "Air conditioning", "Blender", "Power tool",
                "Sewing machine", "Hum", "Mains hum", "Buzz", "Buzzer",
                "Beep, bleep", "Reversing beeps", "Alarm", "Alarm clock",
                "Smoke detector, smoke alarm", "Fire alarm", "Siren",
                "Gears", "Ratchet, pawl", "Clock", "Tick", "Tick-tock",
                "Squeal", "Scrape"],
}
