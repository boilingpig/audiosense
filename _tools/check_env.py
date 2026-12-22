"""
环境自检：装完依赖先跑这个，缺什么它会告诉你。

    python _tools/check_env.py
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REQUIRED = ["numpy", "scipy", "librosa", "soundfile", "sounddevice", "matplotlib"]
OPTIONAL = [("torch", "阶段2 模型推理"), ("torchaudio", "阶段2 模型推理"),
            ("panns_inference", "阶段2 预训练模型"), ("fastapi", "阶段4 服务"),
            ("uvicorn", "阶段4 服务")]


def check(mod_name):
    try:
        mod = importlib.import_module(mod_name)
    except Exception as exc:
        return None, str(exc)
    return getattr(mod, "__version__", "未知版本"), None


def main():
    print(f"Python  {sys.version.split()[0]}   路径 {sys.executable}")
    if sys.version_info[:2] not in [(3, 10), (3, 11), (3, 12)]:
        print("  [提示] 建议用 Python 3.10~3.12；3.13 上部分音频库可能装不上")

    print("\n--- 阶段0/1 必需依赖 ---")
    missing = []
    for name in REQUIRED:
        ver, err = check(name)
        if ver:
            print(f"  [OK]   {name:<14} {ver}")
        else:
            print(f"  [缺失] {name:<14} {err.splitlines()[0] if err else ''}")
            missing.append(name)

    print("\n--- 阶段2/4 后续依赖（现在没装不影响）---")
    for name, why in OPTIONAL:
        ver, _ = check(name)
        flag = "已装" if ver else "未装"
        print(f"  [{flag}] {name:<16} {'' if ver else why}")

    print("\n--- 音频设备 ---")
    try:
        import sounddevice as sd
        print(f"  默认输入设备：{sd.query_devices(kind='input')['name']}")
        print(f"  输入设备总数：{len(sd.query_devices())}")
    except Exception as exc:
        print(f"  [警告] 查询设备失败：{exc}")

    print("\n--- 数据目录 ---")
    from config import CLASSES, FIGS_DIR, PROCESSED_DIR, RAW_DIR
    for d in (RAW_DIR, PROCESSED_DIR, FIGS_DIR):
        print(f"  {'存在' if d.exists() else '未建'}  {d.relative_to(ROOT)}")
    wavs = sorted(RAW_DIR.glob("*.wav")) if RAW_DIR.exists() else []
    print(f"\n  data/raw 里共 {len(wavs)} 个 wav：")
    for key, cn in CLASSES.items():
        n = len(list(RAW_DIR.glob(f"{key}_*.wav"))) if RAW_DIR.exists() else 0
        mark = "OK" if n >= 3 else "还差"
        print(f"    {key:<9}({cn}) {n:>3} 段   [{mark}]")

    if missing:
        print(f"\n请先安装缺失依赖：pip install {' '.join(missing)}")
        return 1
    print("\n环境检查通过，可以开始阶段0录音了。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
