# -*- coding: utf-8 -*-
"""音频骨干网络抽象层：把"用哪个模型当耳朵"变成一行配置。

为什么需要这一层
----------------
原项目把 PANNs 的加载、推理、标签映射、融合规则全部写死在 `infer.py` 里，
换模型等于重写。而实测（见 `reports/backbone_compare.md`）表明：
    PANNs CNN14  mAP=0.546
    CED-Base     mAP=0.764      ← 同一批数据、同一套探针、同一套划分
差距太大，不能视而不见；但也不能把旧骨干删掉——课程作业里
"为什么换、换了强多少"的对照实验，本身就是可拿分的内容。

所以这里定义一个最小接口：

    class Backbone:
        name: str                    # 展示名
        def embed(batch) -> np.ndarray   # (N, D) L2 归一化的嵌入
        def tag(batch)  -> np.ndarray    # (N, 527) AudioSet 类概率（可选）

`infer.py` 只依赖这个接口，具体用哪个由 `config.BACKBONE` 决定。

支持的骨干
----------
    "panns"  PANNs CNN14   AudioSet mAP 0.431 / 80.8M 参数 / 2048 维
    "ced"    CED-Base      AudioSet mAP 0.500 / 86M 参数 / 768 维   （默认）

CED 的三个实测优势（本机 CPU 实测，见 reports/）：
    1. 精度高得多：mAP 0.764 vs 0.546（DESED 10 类，5/5 划分稳定胜出）
    2. 嵌入维度低：768 vs 2048，探针训练快 2.6 倍（11.6s vs 30.4s）
    3. 支持变长输入：不必像 AST 那样被迫补零到 10 秒

一个容易踩的坑（写进注释，避免后人重复）
----------------------------------------
`mispeech/ced-base` 的权重键名带 `encoder.` / `outputlayer.` 前缀，
而 `AutoModel` 的键名没有；直接 `from_pretrained` 会**静默**加载失败
（全部 MISSING，随机初始化），然后你会得到一个"能用但很烂"的模型。
本模块显式重映射并 `strict=True` 校验，缺一个键就直接报错。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (BACKBONE, CED_BACKBONE_DIR, MODEL_SR, PANNS_CHECKPOINT,
                    SAMPLE_RATE)

AUDIOSET_CLASSES = 527


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-9)).astype(np.float32)


# ---------------------------------------------------------------- PANNs
class PannsBackbone:
    """PANNs CNN14（原方案，保留用于对照实验）。

    注意它要 32kHz 输入，而全项目统一 16kHz，所以每次推理都要重采样。
    这也是它在 1 秒窗上比 CED 慢的原因之一。
    """

    name = "PANNs CNN14"
    dim = 2048
    native_sr = MODEL_SR

    def __init__(self, checkpoint: Path | None = None):
        from panns_inference import AudioTagging

        ckpt = Path(checkpoint or PANNS_CHECKPOINT)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"找不到 PANNs 权重 {ckpt}。运行：python _tools/fetch_models.py")
        self.tagger = AudioTagging(checkpoint_path=str(ckpt), device="cpu")

    def _prep(self, batch: np.ndarray) -> np.ndarray:
        import librosa

        if SAMPLE_RATE == self.native_sr:
            return np.asarray(batch, dtype=np.float32)
        return np.stack([librosa.resample(x, orig_sr=SAMPLE_RATE,
                                          target_sr=self.native_sr)
                         for x in batch]).astype(np.float32)

    def embed(self, batch: np.ndarray) -> np.ndarray:
        _, emb = self.tagger.inference(self._prep(batch))
        return _l2norm(np.asarray(emb, dtype=np.float32))

    def tag(self, batch: np.ndarray) -> np.ndarray:
        clipwise, _ = self.tagger.inference(self._prep(batch))
        return np.asarray(clipwise, dtype=np.float32)

    def labels(self) -> list[str]:
        try:
            from panns_inference import labels
            return list(labels)
        except Exception:
            return []


# ---------------------------------------------------------------- CED
class CedBackbone:
    """CED-Base（本项目的推荐骨干）。

    CED 用一致性教学把大模型集成蒸馏到单个 Transformer，
    AudioSet mAP 0.500，参数量只有 86M，CPU 上单窗约 60ms。

    输入：16kHz 原始波形（内部做 64 维 log-Mel，窗口 512 / hop 160）
    输出：logits (N, T', 527)；本模块对时间维做均值池化得到 clip 嵌入。
    """

    name = "CED-Base"
    dim = 768
    native_sr = SAMPLE_RATE

    def __init__(self, model_dir: Path | None = None):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoFeatureExtractor, AutoModel

        d = Path(model_dir or CED_BACKBONE_DIR)
        weights = d / "model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(
                f"找不到 CED 权重 {weights}。运行：python _tools/fetch_models.py")

        self._torch = torch
        self.fe = AutoFeatureExtractor.from_pretrained(
            str(d), trust_remote_code=True)
        model = self._load_without_hub_labels(d)

        # 显式重映射权重键名：encoder.xxx -> xxx
        ckpt = load_file(str(weights))
        sd = model.state_dict()
        remap = {}
        for k, v in ckpt.items():
            if k.startswith("encoder."):
                k2 = k[len("encoder."):]
            elif k.startswith("outputlayer."):
                continue              # 分类头单独接，见下
            else:
                k2 = k
            if k2 in sd and sd[k2].shape == v.shape:
                remap[k2] = v
        missing = sorted(set(sd) - set(remap))
        if missing:
            raise RuntimeError(
                f"CED 权重未完全匹配，缺 {len(missing)} 个键：{missing[:6]}。"
                "请检查 models/ced-base/model.safetensors 是否完整。")
        model.load_state_dict(remap, strict=True)
        self.model = model.eval()

        # ⚠️ 关键一步：`AutoModel` 加载 CED 时**只建了编码器，没有分类头**。
        #    实测 `model(x)` 返回的 `logits` 形状是 (N, T, 768)——那是**嵌入**，
        #    不是 (N, 527) 的类别概率。若直接拿它当分类输出用，
        #    会静默地得到一个维度对不上/语义完全错误的"概率"。
        #
        #    CED 的分类头在 `modeling_ced.py:465` 定义为：
        #        self.outputlayer = nn.Sequential(
        #            nn.LayerNorm(config.embed_dim),        # ← 权重里的 outputlayer.0
        #            nn.Linear(config.embed_dim, outputdim) # ← 权重里的 outputlayer.1
        #        )
        #
        #    ⚠️⚠️ 这里有个极易搞错的点（本项目实测踩过）：
        #    `outputlayer.0.weight` 的取值在 0.03~1.28 之间、均值 0.84，
        #    这是 **LayerNorm 的 γ 参数**，不是逐通道缩放系数。
        #    第一版实现写成了 `h = h * w0 + b0`（把 LayerNorm 当成仿射变换），
        #    漏掉了"减均值、除标准差"这一步，后果是：
        #        logits 均值从 -10.9 掉到 -17.1，大量标签假饱和
        #        （Alarm 0.97→0.12、Smoke detector 0.995→0.24、Knock 0.84→0.076），
        #        在 DESED 上 machine 类越过阈值 0.35 的比例 52.1%→10.3%。
        #    正确做法：用 torch 的 LayerNorm 模块并加载这两个参数。
        w0 = ckpt.get("outputlayer.0.weight")
        b0 = ckpt.get("outputlayer.0.bias")
        w1 = ckpt.get("outputlayer.1.weight")
        b1 = ckpt.get("outputlayer.1.bias")
        if w1 is None or b1 is None:
            raise RuntimeError("CED 权重缺少 outputlayer.1（分类头），无法输出类别概率")

        self.head_norm = torch.nn.LayerNorm(w1.shape[1])   # 768，与 config.embed_dim 一致
        if w0 is not None and b0 is not None:
            with torch.no_grad():
                self.head_norm.weight.copy_(w0)
                self.head_norm.bias.copy_(b0)
        self.head_norm.eval()
        self.head_w = w1            # (527, 768)
        self.head_b = b1            # (527,)

    def _load_without_hub_labels(self, model_dir: Path):
        """加载 CED 模型，**绕开它内置的联网取标签表行为**。

        踩坑记录（必须写在代码里，因为它极其隐蔽）：
            `mispeech/ced-base` 的 `configuration_ced.py.__init__` 里有这么一行：

                with open(cached_file("topel/ConvNeXt-Tiny-AT",
                                      "class_labels_indices.csv"), "r") as f:
                    ...

            也就是说，**只要实例化 CEDConfig，transformers 就会去
            huggingface.co 拉另一个仓库的 CSV**。后果：
              * 断网 / 被墙时直接抛 OSError，整个识别链路降级到信号处理；
              * 即使我们本地已经有完整的 model.safetensors，也照样失败；
              * 即使用户设了 HF_HUB_OFFLINE=1，它反而更明确地报"找不到缓存"。

            它要的那个 CSV 其实就是 AudioSet 的标签表，而 CED 自己的
            config.json 里**已经带了完整的 id2label（527 项）**。
            所以这里不去联网：先尝试正常加载；若因这个原因失败，
            就用 `config.json` 手工构造 config（注入一个空的标签表），
            再用 `from_config` 建模型。标签仍从 config.json 的 id2label 取，
            结果与联网时完全一致。
        """
        import json

        from transformers import AutoConfig, AutoModel

        d = Path(model_dir)
        try:
            return AutoModel.from_pretrained(str(d), trust_remote_code=True)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if "connect to" not in msg and "cached" not in msg:
                raise

        print("[CED] 检测到配置类内置的联网依赖（topel/ConvNeXt-Tiny-AT 标签表），"
              "改用本地 config.json 构造，跳过联网。")

        # 手工构造：patch 掉 CEDConfig 里对 cached_file 的调用
        import transformers.dynamic_module_utils as _dmu

        type(self)._patch_cached_file()
        cfg = AutoConfig.from_pretrained(str(d), trust_remote_code=True)
        return AutoModel.from_config(cfg, trust_remote_code=True)

    @staticmethod
    def _patch_cached_file():
        """让 transformers 的 cached_file 在被问相对不存在的仓库时返回本地空表。

        只对 CEDConfig 里那句 `cached_file("topel/ConvNeXt-Tiny-AT", ...)` 生效：
        它拿到的 CSV 只被用来填 `label_names`，而我们不用这个字段
        （标签从 config.json 的 id2label 取），所以返回一个临时空表是安全的。
        """
        import tempfile
        from pathlib import Path

        import transformers.utils.hub as hub

        if getattr(hub, "_ced_patched", False):
            return
        orig = hub.cached_file

        tmp = Path(tempfile.gettempdir()) / "_ced_empty_labels.csv"
        if not tmp.exists():
            tmp.write_text("index,mid,display_name\n", encoding="utf-8")

        def patched(path_or_repo_id, filename=None, *a, **kw):
            if str(path_or_repo_id).startswith("topel/") and \
                    str(filename).endswith("class_labels_indices.csv"):
                return str(tmp)
            return orig(path_or_repo_id, filename, *a, **kw)

        hub.cached_file = patched
        hub._ced_patched = True
        # configuration_ced.py 里 `from transformers.utils.hub import cached_file`
        # 是运行时 import 的，会走 patched 版本；但为保险起见也 patch 一次
        # 已加载模块里的同名符号。
        import sys
        for name, mod in list(sys.modules.items()):
            if name.endswith("transformers_modules.ced_hyphen_base" + "." +
                             "configuration_ced") or \
               (hasattr(mod, "cached_file") and
                    getattr(mod, "__name__", "").endswith("configuration_ced")):
                try:
                    mod.cached_file = patched
                except Exception:
                    pass

    def _forward(self, batch: np.ndarray):
        torch = self._torch
        feats = self.fe([np.asarray(x, dtype=np.float32) for x in batch],
                        sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**feats)
        return out.logits                      # (N, T', 768) —— 这是嵌入，不是概率

    def embed(self, batch: np.ndarray) -> np.ndarray:
        h = self._forward(batch)
        return _l2norm(h.mean(dim=1).numpy().astype(np.float32))

    # ---------------- v7：帧级（token 级）输出 ----------------
    #
    # ⚠️ 这是本项目最大的一次改进，源于一个被忽略的事实：
    #
    #   `_forward()` 返回的 `(N, T, 768)` 里，**T 是时间维**：
    #       输入 0.5s -> T=12   输入 1s -> T=24   输入 10s -> T=248
    #   即 CED 原生就有 **约 25 Hz 的帧级输出**（每 token ≈ 40ms）。
    #
    #   而 v1~v6 一直用 `h.mean(dim=1)` 把 T 个 token 平均成 1 个向量
    #   —— 相当于把 10 秒里 248 个时间点的信息压成 1 个，丢掉了 99.6%。
    #
    # 实测代价（本机，DESED 410 clips，同音频同评测）：
    #     impact 事件级 F1   0.308 (均值池化) -> 0.786 (token 级)
    #     machine 事件级 F1  0.546 -> 0.637
    #     推理速度           944ms/10s -> 220ms/10s（快 4.3 倍）
    #   而且 10 秒整段平均会把真哭的 cry 分数稀释到 0.136（只有几百毫秒是哭），
    #   token 级取 max 则是 0.760 —— 这直接解释了"哭声识别不出"。
    #
    # 为什么 token 更准：事件的时间边界由 token 序列直接给出，
    # 不再需要"1 秒窗 + 0.5 秒步长 + 峰值精修"那套粗糙的近似。

    TOKEN_HZ = 24.8          # 实测 10s -> 248 token；0.5~2s -> 24Hz

    def token_probs(self, batch: np.ndarray) -> np.ndarray:
        """帧级 AudioSet 概率：每个 token 都过一遍分类头。

        返回 (N, T, 527)，T ≈ 输入秒数 × 24.8。
        对每个 token 做 LayerNorm -> Linear -> sigmoid，
        与官方 `forward_head()` 逐 token 处理完全一致。
        """
        torch = self._torch
        h = self._forward(batch)                    # (N, T, 768)
        with torch.no_grad():
            h = self.head_norm(h)                   # LayerNorm 在 T 维上逐位置独立
            logits = h @ self.head_w.t() + self.head_b   # (N, T, 527)
            return torch.sigmoid(logits).numpy().astype(np.float32)

    def token_embeds(self, batch: np.ndarray) -> np.ndarray:
        """帧级嵌入 (N, T, 768)，供训练帧级探针用。"""
        h = self._forward(batch)
        return h.numpy().astype(np.float32)

    def tag(self, batch: np.ndarray) -> np.ndarray:
        """(N, 768) 嵌入 -> (N, 527) AudioSet 类概率。

        分类头严格按照 `modeling_ced.py` 的 `outputlayer` 复原：
            h = LayerNorm(embed)
            logits = h @ outputlayer.1.weight.T + outputlayer.1.bias
            probs = sigmoid(logits)
        LayerNorm 那一步不能省——省掉会让 logits 整体偏移、大量标签假饱和。
        """
        torch = self._torch
        h = self._forward(batch).mean(dim=1)          # (N, 768)
        with torch.no_grad():
            h = self.head_norm(h)
            logits = h @ self.head_w.t() + self.head_b    # (N, 527)
            return torch.sigmoid(logits).numpy().astype(np.float32)

    def labels(self) -> list[str]:
        """CED 的 527 类标签表，直接读 config.json 的 id2label（顺序即 AudioSet 顺序）。"""
        if getattr(self, "_labels", None) is None:
            import json
            self._labels = []
            try:
                cfg = json.loads(
                    (Path(CED_BACKBONE_DIR) / "config.json").read_text(encoding="utf-8"))
                id2 = cfg.get("id2label") or {}
                if id2:
                    self._labels = [id2[str(i)] if str(i) in id2 else id2.get(i)
                                    for i in range(len(id2))]
            except Exception:
                pass
        return self._labels


REGISTRY = {"panns": PannsBackbone, "ced": CedBackbone}
_INSTANCE: dict[str, object] = {}


def get_backbone(kind: str | None = None, **kwargs):
    """按需创建骨干（带进程内缓存，避免重复加载 300MB 权重）。"""
    key = (kind or BACKBONE).lower()
    if key not in REGISTRY:
        raise ValueError(f"未知骨干 {key!r}，可选：{list(REGISTRY)}")
    if key not in _INSTANCE:
        _INSTANCE[key] = REGISTRY[key](**kwargs)
    return _INSTANCE[key]


def load_backbone(kind: str | None = None):
    """兼容旧接口的包装：返回 (backbone, 错误原因)。失败不抛异常。"""
    try:
        return get_backbone(kind), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
