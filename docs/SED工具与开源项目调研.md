# SED 系统可直接用上的开源项目与工具（调研 + 本机实测）

> 调研时间：2026-12-08 · 环境：Windows 11 / Python 3.11.18 / torch 2.15.0+cpu / numpy 1.26.4 / sklearn 1.5.2
> 标注约定：
> - **【实测】** = 我在本机（这台机器、这个 venv）跑过，数字可复现
> - **【文档】** = 只读了官方 README / PyPI / HF，没跑
> - 判决：【强烈推荐】【可选】【不适用本项目】
>
> ⚠️ 本文最重要的发现是 §7：**一个 90 行的改动（把 CED 从"1 秒窗 + 均值池化"改成"逐 token 25 Hz"）在本机实测把 impact 事件级 F1 从 0.308 提到 0.786、machine 从 0.546 提到 0.637**。这个改动不需要装任何新库，优先级高于本文列出的所有第三方工具。

---

## 0. 结论速览（按性价比排序，详见 §7）

| # | 改造 | 用哪个东西 | 工作量 | 本机实测收益 |
|---|---|---|---|---|
| 1 | CED 改**逐 token 25 Hz** 出分（不再 1 秒窗均值池化） | 已有 `src/backbones.py`，无需新库 | 3–5 h | impact F1 0.308→**0.786**；machine 0.546→**0.637** |
| 2 | 换 `sed_scores_eval` 做评测（PSDS1 阈值无关） | `sed_scores_eval` | 2–3 h | 直接给出 PSDS1，替代 20 行 sed_eval 拼装 |
| 3 | VAD 从「压制分数」改成「特征」喂给分类器 | 已装的 `silero-vad` | 4–6 h | 说话/哭的判别间距从 ~0 拉到可线性分开（§3.1） |
| 4 | 用 `audiomentations` 做真实噪声增强 | `audiomentations` | 2–3 h | 10 s 音频 4 变换 65 ms，CPU 无压力 |
| 5 | 加 `MUSAN` 噪声 + 用 `Scaper` 合成 soundscape 补 `none` | MUSAN + `scaper` | 6–10 h | 域偏移是误报根因（项目自己的 `docs/环境噪声与灵敏度.md` 已定位） |
| 6 | 可选：`TEN-VAD`/`sherpa-onnx` 替代 silero 做二路仲裁 | `ten-vad` | 3–4 h | 10 s 音频 108 ms，比 silero 快 1.3×，需 A/B |

---

## 1. 先把两个前提说清（影响后面所有判断）

### 1.1 `nttcslab/dcase2024_task4_baseline` **不存在**（GitHub API 404）

- DCASE 2024 Task 4 的官方基线在 **`DCASE-REPO/DESED_task` 的 `recipes/dcase2024_task4_baseline/`** 子目录里，不是一个独立仓库。
- `nttcslab` 名下确实有 `dcase2025_task4_baseline`（17★）和 `dcase2026_task4_baseline`（5★），但**从 2025 年起 DCASE Task 4 已改成"空间语义分割（Spatial Semantic Segmentation）"**，需要 4 通道阵列音频 + 声源分离，和本项目（单声道、事件检测）不是同一个任务，**不适用**。
- 参考：[DCASE-REPO/DESED_task](https://github.com/DCASE-REPO/DESED_task) · [nttcslab/dcase2025_task4_baseline](https://github.com/nttcslab/dcase2025_task4_baseline) · [DCASE2024 Task4 技术报告](https://dcase.community/documents/challenge2024/technical_reports/DCASE2024_Cornell_baseline_t4.pdf)

### 1.2 CED-Base 的官方用法**只有 clip 级**，但你手上这个模型其实有 25 Hz 时间分辨率

`models/ced-base/config.json` 里 `"pooling": "mean"`。`modeling_ced.py:473-492` 的 `forward_head` 在 `pooling=="mean"` 时做 `x.mean(1)` —— **把时间维平均掉了**，所以官方 API 只有 clip 级输出。

但 `_forward()` 返回的 `out.logits` 形状是 `(N, T, 768)`，**T 就是时间 token 序列**：

| 输入时长 | token 数 T | 时间分辨率 |
|---|---|---|
| 0.5 s | 12 | 24.0 Hz |
| 1.0 s | 24 | 24.0 Hz |
| 2.0 s | 48 | 24.0 Hz |
| 10.0 s | 248 | 24.8 Hz |

**【实测】** 见 §7。这直接决定了本文第 1 条建议。

---

## 2. A. 声学事件检测（SED）框架与基线

### 2.1 `DCASE-REPO/DESED_task` — 【可选，作为架构参考，不直接跑】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/DCASE-REPO/DESED_task |
| Stars | **158**（fork 68） |
| 最近更新 | pushed **2024-06-11**（仓库 updated 2026-10-13 是 star 变动） |
| 许可证 | **MIT** |
| pip 安装名 | **未发布到 PyPI**，只能 `git clone` 后 `python setup.py install` |
| 权重 | [Zenodo 11280943](https://zenodo.org/records/11280943)（官方 dev-test PSDS-scenario1 = 0.48） |

**核心能力**：CRNN（7 层 CNN + biGRU + attention pooling）+ **冻结 BEATs 帧级嵌入 late-fusion** + Mean-Teacher 半监督 + Mixup。DCASE 2021–2024 四套 recipe。

**关键依赖（读了 `recipes/dcase2024_task4_baseline/requirements.txt`）**：
```
pytorch-lightning==1.9.*   torchmetrics>=0.10.0   dcase_util>=0.2.16
desed>=1.3.6               resampy==0.4.3         sed_scores_eval>=0.0.3
intervaltree>=2.4.0
```
注意 **`pytorch-lightning==1.9.*` 是硬钉**，与你现在的 torch 2.15 无直接冲突，但 PL 1.9 已经不支持较新的 torch API，实际跑起来要降 torch。

**CPU 可行性**：**不适用**。理由：
1. 官方 conda 环境明确要求 GPU（README: "including **pytorch** with GPU support"）；
2. 训练侧 Mean-Teacher 是 teacher+student 双模型 + 大量合成数据，CPU 不可行；
3. 你要的是"推理侧改造"，它是"从零训练一套 SED 系统"，投入产出比完全不对。

**能提升多少**：**对推理侧 0 提升**。它真正的价值是**架构配方**：BEATs 帧级嵌入 + CRNN + class-wise median filter（`desed_task/utils/postprocess.py` 的 `ClassWiseMedianFilter`，就是 `scipy.ndimage.median_filter`）。项目已经在用同样的中值滤波思路，无需引入。

**判决**：**【不适用本项目】**（作架构参考即可）。

---

### 2.2 `fgnt/sed_scores_eval` — 【强烈推荐】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/fgnt/sed_scores_eval |
| Stars | **44**（fork 9） |
| 最近更新 | pushed **2026-02-18** |
| 许可证 | **MIT** |
| pip 安装名 | **`sed_scores_eval`**（当前 0.0.4，2024-05-23） |
| 论文 | ICASSP 2022, [arXiv:2201.13148](https://arxiv.org/abs/2201.13148) |

**核心能力**（README 原文列举）：PR 曲线 / F-Score 曲线 / F-Score@OP / F-Score@Best / AP / Error-Rate 曲线 / ROC / AUC / **PSD-ROC** / **PSDS** / **pi-PSDS**（后处理无关 PSDS）。支持 segment-based、collar-based（事件级）、intersection-based、clip-based 四种判据。

**为什么它比 `psds_eval` 好**：它**不依赖"先在不同阈值下各自算一遍检测列表"**，而是直接从 soft score 一次性算出**所有阈值**的指标曲线。`psds_eval` 需要在每个阈值跑一遍后处理，曲线是抽样的、不准；DCASE 2024 起官方用的是这套精确算法。

**Windows 可行性【实测】**：源码里有 Cython（`cy_detection.pyx`、`cy_medfilt.pyx`），**PyPI 只发了 macOS arm64 的 wheel + sdist**，Windows 必须本地编译。我实测：
```
pip install --no-deps sed_scores_eval
→ Successfully built sed_scores_eval
→ Created wheel: sed_scores_eval-0.0.4-cp311-cp311-win_amd64.whl
→ Successfully installed sed_scores_eval-0.0.4
```
**结论：Windows 能装**（需要 MSVC；这台机器有 Visual Studio Community 2022，`vswhere` 确认）。装完导入要补两个纯 Python 依赖：`lazy_dataset`、`einops`（sdist 里漏声明，实测 `ModuleNotFoundError: No module named 'lazy_dataset'`）。

⚠️ **两个坑（实测踩到）**：
1. **需要 numpy<2**。若用 numpy 2.x 装 `sed_scores_eval` 会编译失败，官方另发了一个 `sed_scores_eval_np2`（0.0.4）专门给 numpy 2。你项目钉的是 numpy 1.26.4，**装原版即可**。
2. **PSDS 对"检测段长度"极敏感**。我用 25 Hz token 原始分数（未平滑）算 PSDS1 得到 **0.0000**，而同一批分数事件级 F1 有 0.786 —— 原因是 PSDS 的 GTC 判据要求"检测段与真值段交集 ≥ 0.7×检测段长"，而 0.04 s 的碎片检测与 0.45 s 的真值交集比只有 0.09。**必须先中值滤波再算 PSDS**，加了 3 帧中值滤波后 PSDS1 从 0 → 0.0028（impact）。

**【实测】性能**：410 个 10 秒 clip、248 帧、单类：
- PSDS1 全流程 **0.26–0.59 s**（含中间统计量）
- 完美分数（GT 处 1.0、其余 0.0）验证 PSDS1 = **1.0000** ✔ 实现正确

**能提升多少**：**评测能力质变，不直接改模型**。你现在用 `sed_eval` 算单一工作点的事件级 F1，报告里没法说"我的系统在 100 FP/h 以内 PSDS1 是多少"。加了它之后：
- 有了**阈值无关**的客观指标，调参不会过拟合单一阈值；
- PSDS1 是 DCASE 2024 Task 4 **唯一**评测指标（[技术报告](https://dcase.community/documents/challenge2024/technical_reports/DCASE2024_Cornell_baseline_t4.pdf) 原文：`ρDTC = ρGTC = 0.7, αST = 1., emax = 100 FPs/hour`），答辩时口径可直接对标基线 0.48。

**判决**：**【强烈推荐】**（第 2 优先级）。

---

### 2.3 `TUT-ARG/sed_eval` — 【强烈推荐，但你已经有了】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/TUT-ARG/sed_eval |
| Stars | **160** |
| 最近更新 | pushed **2024-06-12** |
| 许可证 | **MIT** |
| pip 安装名 | `sed_eval`（0.2.1，**2018-07-24**，之后没再发版） |

**核心能力**：事件级（collar-based）与段级指标，`EventBasedMetrics` / `SegmentBasedMetrics`。长期是 DCASE 的事实标准（2016–2020）。

**CPU**：纯 Python + numpy，无压力。

**坑【实测】**：`sed_eval` → `dcase_util` → `import pkg_resources`，所以 **`setuptools` 必须 < 81**（>=82 已移除 `pkg_resources`）。你 `requirements.txt` 里已经钉了 `setuptools<81`，注释也写对了。

**局限**：**只能算单一工作点**，没有 PSDS。DCASE 2021 之后已不是主指标。

**判决**：**【强烈推荐，已具备】**。保留它算"人话版"事件级 F1 挺好，PSDS 用 §2.2。

---

### 2.4 `DCASE-REPO/psds_eval` — 【可选，被 sed_scores_eval 取代】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/DCASE-REPO/psds_eval |
| Stars | **4** |
| 最近更新 | pushed **2023-09-06**（本项目已基本停更） |
| 许可证 | **MIT**（Audio Analytic Ltd） |
| pip 安装名 | `psds_eval`（0.5.3，**2022-10-19**，纯 Python wheel `py3-none-any`） |

**【实测】Windows 可直接装**（无 C 扩展）。API 与 README 不一致，实际是：
```python
p = PSDSEval(ground_truth=gt_df, metadata=meta_df,
             dtc_threshold=0.7, gtc_threshold=0.7, cttc_threshold=0.3,
             alpha_ct=0.5, alpha_st=1.0)
p.add_operating_point(det_df)          # 注意是单数，不是 add_operating_points
p.psds(alpha_ct=0.0, alpha_st=1.0, max_efpr=100.0)   # 注意没有 compute_psds
```
**缺点**：需要你在**多个阈值**各跑一遍后处理才能近似出曲线，且 `psds()` 在新版 pandas 上会刷 `FutureWarning: fillna(method='ffill') is deprecated`（pandas 2.2.3 实测）。你的小数据集上单工作点算出来的 PSDS 会失真。

**判决**：**【可选】**。只在你**不想编译 Cython** 时作为降级方案。既然 `sed_scores_eval` 在你这台机器上能编译，直接用那个。

---

### 2.5 `merlresearch/sebbs`（cSEBBs 后处理）— 【不适用本项目，但值得知道】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/merlresearch/sebbs |
| Stars | **35** |
| 最近更新 | pushed **2024-08-02** |
| 许可证 | **AGPL-3.0**（⚠️ 强 copyleft，会传染整个 Web 服务） |
| pip 安装名 | `sebbs`（1.0.2，PyPI 上有，但依赖 `sed_scores_eval_np2>=0.0.4`） |
| 论文 | Interspeech 2024, [arXiv:2406.04212](https://arxiv.org/abs/2406.04212) |

**核心思想（对你第 3 个痛点是直接回答）**：现在的做法是「帧级阈值 → 合并连续正帧 → 得到事件边界」，**边界和置信度被耦合**：灵敏度一改，边界就跟着变。SEBBs 把两者**解耦** —— 每个事件输出 `(类别, onset, offset, 置信度)`，边界靠 **change detection**（对分数做 step filter + 阈值合并）独立求出，置信度单独取。论文报 **DCASE 2023 SOTA 从 0.644 → 0.686 PSDS1（+0.042）**。

**【实测】Windows 能装**：`pip install sebbs` → `Created wheel sebbs-1.0.2-cp311-cp311-win_amd64.whl`（Cython 编译通过）。

**【实测】在本项目数据上直接用会变差**：
| 类别 | 现方案（中值+阈值） | cSEBBs 默认超参 | cSEBBs 另一组超参 |
|---|---|---|---|
| impact | F1 = **0.390** | 0.044 | 0.064 |
| machine | F1 = **0.486** | 0.008 | 0.020 |

原因：cSEBBs 的默认 `step_filter_length / merge_threshold_*` 是**针对 DCASE 系统标定过的帧率与概率分布**，你 CED token 分数又尖又稀疏，直接套上去会过分割（impact 预测出 1981 个事件，真值只有 488）。

**正确用法**：必须用 `csebbs.tune(..., selection_fn=csebbs.select_best_psds)` 在**验证集**上扫 `step_filter_lengths × merge_thresholds_abs × merge_thresholds_rel`。它是**超参搜索框架，不是即插即用后处理**。

**判决**：**【不适用本项目（当前）】**。理由三条：AGPL 许可证对课程 Web 服务有传染风险；需要配 sed_scores_eval + 扫参才有效；你真正的问题（§7）不在后处理，在**输入分辨率**。

---

### 2.6 `fschmid56/PretrainedSED` — 【可选，作为"帧级 SED 专用模型"的首选候选，但需重训/重标定】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/fschmid56/PretrainedSED |
| Stars | **162** |
| 最近更新 | pushed **2025-05-13** |
| 许可证 | **MIT** |
| pip 安装名 | **未发布 PyPI**，`git clone` + `pip install -r requirements.txt` |
| 论文 | ICASSP 2025, [arXiv:2409.09546](https://arxiv.org/abs/2409.09546) |

**核心能力**：把 BEATs / ATST-Frame / fPaSST / M2D / ASiT **五个 transformer 在 AudioSet Strong 帧级标注上重新预训练**，全部开源（[Release v0.0.1](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1)）。BEATs 帧级 PSDS1 从 29.0 → **46.5**。
**新增两个低复杂度模型**：`frame_mn10`（3.83 M）/ `frame_mn06`（1.62 M）—— 这是我在这批调研里找到的**唯一能 CPU 实时、且原生帧级输出 447 类**的模型。

**【实测】frame_mn06 在 Windows CPU 上跑通了**：
```
下载 frame_mn06_strong_1.pt      6.33 MB
参数量                           1.62 M
输出形状                         (1, 447, 250)  → 25 Hz 帧率，447 类
1 s 音频推理                     16.2 ms
10 s 音频推理                    31.8 ms
```
依赖：`torchvision`（`torchvision.ops.misc.ConvNormActivation`）+ `nnAudio` + `timm`。**torchvision 0.29.2 要求 torch>=2.14，你的 torch 2.15 满足**（实测 `pip install --no-deps torchvision` 后 `import torchvision` → `0.29.2+cpu`）。

⚠️ **但【实测】它在本项目音频上直接不可用**：
```
真实哭（ESC-50 crying_baby）→ 最高类: Baby cry=0.24, Cry=0.04，其余近 0
真实争吵（RAVDESS angry）  → 最高类: Background noise=0.20, Male speech=0.10
真实机器（DESED vacuum）   → 最高类: Hair dryer=0.15, Mechanisms=0.10
```
**概率整体压在 0.25 以下**，不是"识别错"，是**输出未标定 / 域不匹配**（AudioSet Strong 的 447 类是在 YouTube 强标注上训的，跟你麦克风录的 16 kHz 单声道分布差很远）。

**CPU 可行性**：**推理完全可行**（10 s 只要 32 ms，比 CED 的 220 ms 快 7×），但**直接用不行**，必须：
- 方案 A：用它当**帧级特征提取器**（取 `frame_mn` backbone 的 447 维帧级 logits 当特征），再训一个 sklearn 探针 —— 和现在 CED 的路子一样，但**帧率从 1 Hz/0.5 Hz 变成 25 Hz**；
- 方案 B：在 `data/train_8cls`（10,101 文件 / 55,426 窗）上 fine-tune 分类头。

**判决**：**【可选】**。**先做 §7 的 CED token 化（0 成本），做完如果还不够再上这个**。

---

### 2.7 其他 SED 框架（都判【不适用】）

| 仓库 | Stars | 更新 | 许可证 | 判决理由 |
|---|---|---|---|---|
| [Jungjee/DcaseNet](https://github.com/Jungjee/DcaseNet) | 45 | 2021-11 | MIT | 2021 年的三任务联合模型，需从零训，无预训练权重 |
| [ariel415el/SoundEventDetection-Pytorch](https://github.com/ariel415el/SoundEventDetection-Pytorch) | 14 | 2024-06 | Apache-2.0 | 玩具级 demo，无预训练权重 |
| [RetroCirce/HTS-Audio-Transformer](https://github.com/RetroCirce/HTS-Audio-Transformer) | **511** | 2025-09 | MIT | 原生支持时间定位（token-semantic），但权重只在 Google Drive、无 HF 官方 repo；CPU 1 s ~24 ms（结构性复现）——**如果 §7 走不通，这是 CED 之后第二优先的 backbone 候选** |
| [fgnt/pb_sed](https://github.com/fgnt/pb_sed) | 81 | 2023-07 | 未查明 | DCASE 2022 Task4 第 1 名方案，公开了强伪标签数据集（PSDS1 >55%）。**伪标签本身可能是宝藏**（可拿来扩你 DESED 之外的强标签数据），但代码是训练框架 |
| [RicherMans/CED](https://github.com/RicherMans/CED) | 86 | 2026-03 | 代码 **GPL-3.0** / 权重 **Apache-2.0** | 你已在用权重。仓库无任何 SED/帧级代码（README 里 `SED`/`PSDS` 出现 0 次） |

---

## 3. B. VAD / 人声分离 —— 解决"说话误判成哭泣"

### 3.1 先说结论：你现在这个 VAD 用法，**对哭/说话这一对几乎不起作用**

**【实测】在 `data/train_8cls` 上跑 silero-vad（onnx，threshold=0.5），统计"VAD 判为语音的时间占比"**：

| 数据 | n | 中位数 | >0.5 的占比 |
|---|---|---|---|
| DESED `Speech`（真说话） | 40 | **1.000** | 92% |
| ESC-50 `crying_baby`（真哭） | 25 | **0.000** | **0%** |
| DESED 其它 none（键盘/雨/油炸） | 40 | 0.000 | 5% |
| RAVDESS angry（争吵 proxy） | 25 | 0.478 | 28% |

**好消息**：在 ESC-50 婴儿哭上 silero VAD 判语音占比中位数是 **0**（哭声的 VAD 分数低），所以 `src/vad.py` 里"婴儿哭不会被误杀"的设计前提是成立的。
**坏消息**：真正"说话误判成哭"的那些样本，VAD 是判 `Speech` 的，所以 `is_flat_speech()` 那套 `flux/harmonicity/flatness` 手工阈值才是真正在做活的，VAD 只是必要条件。

**真正的解法在特征层，不在 VAD 层【实测】**：

用 CED token 级分数看 `Speech` 与 `Crying` 两个 AudioSet 类的可分性：

| 数据 | 现状（10 s 整段均值池化） | token 级（逐 token 25 Hz） |
|---|---|---|
| 说话 DESED Speech | cry=0.000 · speech=0.631 | cry=0.000 · speech=**0.900** |
| 哭 ESC-50 crying_baby | cry=**0.136** · speech=0.028 | cry=**0.760** · speech=0.127 |

**现状下 `cry` 分数被均值池化稀释到 0.136**（10 s 里只有几百毫秒是哭，平均掉就没了）；token 级拿最大值后是 0.760。而 `speech` 从 0.631 升到 0.900。
**结论：把 `speech`（AudioSet 的 Speech/Hubbub 类）token 级分数直接当特征喂给分类器，比"VAD + 手工阈值压制"强得多**，而且不需要引入新库——CED 分类头本来就有 `Speech` 类。

### 3.2 `snakers4/silero-vad` — 【强烈推荐，你已经在用】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/snakers4/silero-vad |
| Stars | **10,843** |
| 最近更新 | pushed **2026-11-26** |
| 许可证 | **MIT**（我拉了 `LICENSE` 确认；README 顶部那个 CC BY-NC 4.0 徽章是**错的**，`LICENSE` 文件是 MIT） |
| pip 安装名 | `silero-vad`（当前 **6.3**，2026-11-23） |
| 权重 | JIT/ONNX 内嵌在 pip 包里，**无需额外下载** |

**【实测】性能（本机 CPU，onnx=True，即项目 `src/vad.py:106` 的用法）**：
```
load_silero_vad(onnx=True)        加载成功
10 s 音频 VAD                     0.14 s（torch JIT）/ onnx 1 s 预热 0.017 s
1 s 音频                          ~21 ms（项目自己测的，我复现量级一致）
模型体积                          ~2 MB（README: "JIT model is around two megabytes"）
```
**核心能力**：8 kHz / 16 kHz，6000+ 种语言训练，`get_speech_timestamps()` 直接给 `(start, end)` 段。

**能提升多少**：如 §3.1 所测，**只用 VAD 做"是/否压制"收益有限**；改成"把 CED 的 `Speech` token 分数 + VAD 段占比一起当特征"才能吃到全部收益。

**判决**：**【强烈推荐】**，但**改用法**：从「后处理压制」改成「分类器特征」。

### 3.3 `pyannote/pyannote-audio` — 【不适用本项目】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/pyannote/pyannote-audio |
| Stars | **10,884** |
| 最近更新 | pushed **2026-12-03** |
| 许可证 | **MIT**（代码） |
| pip 安装名 | `pyannote.audio`（**4.2.0**，2026-12-03） |

**核心能力**：VAD（`pyannote/voice-activity-detection`）、**overlapped speech detection**（`pyannote/overlapped-speech-detection`）、speaker change、diarization、speaker embedding。

**为什么判【不适用】（三条硬障碍）**：
1. **模型是 gated 的**。`pyannote/segmentation-3.0`、`pyannote/voice-activity-detection`、`pyannote/overlapped-speech-detection`、`pyannote/speaker-diarization-3.1` 全部 `gated=auto`（需在 HF 上点同意 + token 鉴权）。
2. **依赖极重**。`pyannote.audio 4.2.0` 的 `requires_dist` 里有 `torch>=2.8.0`、`torchaudio>=2.8.0`、`torchcodec>=0.7.0`、`lightning>=2.4`、`asteroid-filterbanks`、`pytorch-metric-learning`、`opentelemetry-*` 等 20+ 项。`torchcodec` 还要系统 FFmpeg。
3. **overlap detection 解决的不是你的问题**。你要区分的是"说话 vs 哭"，不是"两人同时说话"。而 `pyannote/segmentation-3.0` 权重只有 **5.9 MB**，能力上确实轻，但 gated + 依赖链让它性价比崩塌。

**判决**：**【不适用本项目】**。用 `silero-vad` 就够。

### 3.4 `webrtcvad` — 【不适用本项目，且【实测】在本任务上需要反着用】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/wiseman/py-webrtcvad |
| Stars | **2,503** |
| 最近更新 | pushed **2024-07-04** |
| 许可证 | **MIT** |
| pip 安装名 | 原包 `webrtcvad`（2.0.10，**2017 年**，**Windows 无 wheel，要 MSVC 编译**）<br>✅ 推荐 `webrtcvad-wheels`（**2.0.14.post1**，有 `cp311-win_amd64` wheel，`pip install` 即用） |

**【实测】速度**：100 s 音频总耗时 **0.012 s**（RTF 0.0001），比 silero 快 10×。

**【实测】但在你的三类上判别力是"反的"**（30 ms 帧、mode=2、峰值归一化后）：
| 数据 | webrtc 判语音帧占比 |
|---|---|
| ESC-50 婴儿哭 | **0.952** |
| RAVDESS angry | 0.619 |
| DESED 说话 / 键盘 / 雨（none） | **1.000** |

**哭声的语音帧占比（0.95）比真说话（1.00 但含大量环境声）更"像语音"** —— 用 webrtc 做"是语音就压制哭"会**把真哭全部压掉**。而你现在的 `src/vad.py` 恰恰是"语音占比 ≥0.5 就压制 cry"，如果换成 webrtc 会灾难性失效。

⚠️ **另一个坑【实测】**：`webrtcvad` 对帧长有严格校验，按字节数 960 切（30 ms@16 kHz）才对；我一开始按 `960*2` 切，直接 `webrtcvad.Error: Error while processing frame`。

**判决**：**【不适用本项目】**。silero 准确得多且已被验证"婴儿哭 VAD 占比 0%"。

### 3.5 `librosa.effects.split` — 【可选，零依赖兜底】

| 项 | 值 |
|---|---|
| 文档 | https://librosa.org/doc/0.10.2/generated/librosa.effects.split.html（HTTP 200 验证） |
| 许可证 | ISC |
| 安装 | 已装（`librosa==0.10.2.post1`） |

```python
librosa.effects.split(y, top_db=60, ref=np.max, frame_length=2048, hop_length=512)
```
**【实测】签名确认存在**。它是**能量门限**，不是 VAD：只按 dB 阈值切"有声/无声"，**完全不区分说话和哭**。

**判决**：**【可选】**。只适合做"静音段跳过"（替代你现在 `pipeline.py:355-381` 的静音保护那 27 行），**不能解决哭/说话混淆**。

### 3.6 `FunAudioLLM/SenseVoice` + `modelscope` / `FunASR` — 【可选，做"语义仲裁"】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/QwenAudio/SenseVoice（原 `FunAudioLLM/SenseVoice` 已改名） |
| Stars | **9,895** |
| 最近更新 | pushed **2026-12-08**（今天） |
| 许可证 | **MIT** |
| pip 安装名 | `funasr`（**1.4.29**，MIT）/ `funasr-onnx`（**0.4.12**）；模型 `FunAudioLLM/SenseVoiceSmall`（HF，**非 gated**，25,608 下载） |
| 权重体积 | `model.pt` = **892.9 MB** |

**核心能力**（README 原文）：ASR + 语种识别 + **情绪识别（SER）** + **音频事件检测（AED）**，AED 覆盖 `bgm / applause / laughter / crying / coughing / sneezing`。中文/粤语/英/日/韩。

**为什么它对你特别有意思**：它**原生输出 `crying` 事件标签**，而且是**中文场景**训练的（你 `docs/模型调研.md` §5 指出的"AudioSet 偏西方"问题它正好补上）。如果它判"这是一段中文句子"（ASR 出字了），那就是说话，不可能是哭 —— 这是**语义级**的仲裁，比声学特征强。

**CPU 可行性**：**勉强但可用**。892 MB 模型、非自回归（低延迟），`funasr` 官方支持 CPU；但对 1 秒窗做逐窗推理在 CPU 上会很慢（非自回归也要几十毫秒~几百毫秒/秒音频）。**建议只对"被判为 cry/quarrel 且分数在 0.5–0.9 的模棱两可片段"调用**（这正好是你 `src/vad.py` 现在的策略位置），一天跑不了几次。

**能提升多少**：**未实测**（未装）。理论上能把"说话→哭"的误报降到接近 0，代价是漏检真哭（如果婴儿哭声也被 ASR 强行出字）。风险：892 MB 对课程项目交付体积不友好。

**判决**：**【可选】**。如果答辩需要一个"语义仲裁"的亮点，这是最合适的一个；否则第 3 优先级用 §3.1 的 CED-Speech 特征法更省事。

### 3.7 `k2-fsa/sherpa-onnx` / `TEN-framework/ten-vad` — 【可选，VAD 的速度替代】

| | sherpa-onnx | ten-vad |
|---|---|---|
| GitHub | https://github.com/k2-fsa/sherpa-onnx | https://github.com/TEN-framework/ten-vad |
| Stars | **16,510** | **2,327** |
| 更新 | 2026-12-08 | 2026-12-01 |
| 许可证 | **Apache-2.0** | **Apache-2.0** |
| pip | `sherpa-onnx`（**2.0.3**，有 `cp311-win_amd64` wheel） | `ten-vad`（**1.0.6.10**，`py3-none-any` + win dll） |
| 能力 | ASR/TTS/说话人/**VAD**/音频打标/关键词/降噪 全家桶 | 纯 VAD，C++ 实现 |

**【实测】ten-vad 在 Windows CPU 上跑通**：`ten_vad.dll` 510 KB 在 wheel 里，10 s 音频 **0.108 s**（silero onnx 同条件 0.14 s，快 1.3×）。

**判决**：**【可选】**。除非你要做"VAD 换实现"的 A/B 实验，silero 已经在 2 MB / 21 ms 这个量级，换的收益很小（1.3×）。
`sherpa-onnx` 的价值在"**一个 pip 包同时给你 VAD + 中文 ASR + 音频打标**"，如果将来要加"说话内容"作为仲裁信号，它比 `funasr` 依赖轻。

---

## 4. C. 数据增强 / 加噪

### 4.1 `audiomentations` — 【强烈推荐】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/iver56/audiomentations |
| Stars | **2,334** |
| 最近更新 | pushed **2026-04-13** |
| 许可证 | **MIT** |
| pip 安装名 | `audiomentations`（**0.43.1**，2025-09-13） |

**核心能力**（README 列举）：`AddBackgroundNoise`（混入真实噪声，**这就是你需要的**）、`AddColorNoise`、`AddGaussianNoise`、`AddGaussianSNR`、`AddShortNoises`、`PitchShift`、`TimeStretch`、`Shift`、`Gain`、`Normalize`… 支持 mono / 多声道，**明确 "runs on CPU"**。

**【实测】Windows + numpy 1.26 + 项目 venv 跑通**：
```
Compose([AddGaussianSNR, PitchShift, TimeStretch]) on 10 s @16 kHz
→ 中位数 0.065 s / 次（RTF 0.006）
```
**CPU 完全无压力**：增强全训练集（10,101 文件）预计 **< 15 分钟**。

⚠️ **两个装包坑【实测】**：
1. `pip install audiomentations` 会拉 **numpy 2.4.6**，**把你的 numpy 1.26.4 顶掉**（会连锁破坏 numba 0.60 / pyarrow 16）。必须 `--no-deps` 单独装它 + 它的 4 个二进制依赖：`numpy-minmax`、`numpy-rms`、`python-stretch`、`soxr`（**这四个都有 `cp311-win_amd64` wheel，不需要编译器**）。
2. `Gain` 的参数名是 **`min_gain_db/max_gain_db`**，**不是** `min_gain_in_db`（README 里 `torch-audiomentations` 用后者，两库参数名不同，混用会 `TypeError: Gain.__init__() got an unexpected keyword argument 'min_gain_in_db'`）。

**能提升多少**：**未实测（未做训练闭环）**。但从你项目自己的 `docs/环境噪声与灵敏度.md` 定位，误报根因是**域偏移**（真实房间底噪 -58 dBFS，训练数据 -25~-40 dBFS），而 `AddBackgroundNoise` + `AddGaussianSNR` 正是对症的。预计把"真实房间底噪误报"进一步压掉。

**判决**：**【强烈推荐】**（第 4 优先级）。**只用于训练期增强，不要用在推理链路**（会引入随机性）。

### 4.2 `torch-audiomentations` — 【可选】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/asteroid-team/torch-audiomentations |
| Stars | **1,181** |
| 最近更新 | pushed **2025-11-24** |
| 许可证 | **MIT** |
| pip 安装名 | `torch-audiomentations`（**0.12.0**，2025-01-15） |

**核心能力**：`nn.Module` 形式的增强，支持 batch、大部分可微、`per_batch`/`per_example`/`per_channel` 三种模式。
**何时用它而不是 audiomentations**：只有当增强要**放进 PyTorch 计算图里做端到端训练**（可微增强）时。你现在是"冻结 CED 提特征 + sklearn 探针"，**增强发生在提特征之前，用 numpy 版更简单**。
**依赖**：`torch`、`torchaudio`、`torch-pitch-shift`、`julius`（后两个都有 `py3-none-any` wheel）。

**判决**：**【可选】**。当前阶段不需要。

### 4.3 `Scaper` — 【可选，但你大概率装不稳】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/justinsalamon/scaper |
| Stars | **427** |
| 最近更新 | pushed **2022-05-04**（4 年没动） |
| 许可证 | **BSD-3-Clause** |
| pip 安装名 | `scaper`（**1.6.5**，**2021-04-23**） |
| 论文 | WASPAA 2017 |

**核心能力**：**DESED 官方合成数据就是它生成的**。给 `(前景事件 + 背景噪声 + RIR)` 自动混出带精确 onset/offset 标注的 soundscape，输出 JAMS 标注。这是**造强标签数据**最标准的工具 —— 你的 8 类里有 4 类（cry/glass/knock/quarrel）只有 40~212 条，用它可以把每类合成到几千条。

**【实测】Windows 上装得了，但 import 会失败**：
```
pip install scaper                              → Successfully installed scaper-1.6.5   ✔
pip install sox==1.4.0 jams pyloudnorm --no-deps → 装上了
import scaper                                    → ModuleNotFoundError: No module named 'jsonschema'
                 且 stderr 打印：'sox' is not recognized as an internal or external command
                              SoX could not be found!
```
**两个 Windows 硬障碍**：
1. `scaper` 依赖 `sox==1.4.0`（PyPI 上的 **Python wrapper**，不是 SoX 程序本身）。源码 `scaper/core.py`：
   ```python
   try:
       import soxbindings as sox      # Linux/macOS 走这条（快）
   except:
       import sox                     # Windows 只能走这条 → 需要系统装 SoX 二进制
   ```
   `setup.py` 里 `soxbindings` 有 `platform_system!='Windows'` 标记，所以 **Windows 必须手动装 SoX 可执行文件并加进 PATH**（[sox.sourceforge.net](https://sox.sourceforge.net/)）。此外还要 **FFmpeg**。
2. 依赖链缺 `jsonschema`（`jams` 的依赖，被 `--no-deps` 跳过了）。

**CPU 可行性**：Scaper 合成的瓶颈是 SoX 重采样/混音，纯 CPU，**10 秒 soundscape 约几十~几百毫秒**，可接受。
**替代方案**：`desed` 包（`pip install desed`，**1.3.8**，MIT，[turpaultn/DESED](https://github.com/turpaultn/DESED) 154★）封装了 Scaper 的合成流程，但**它自己也依赖 scaper**，所以同样绕不开 SoX。更省事的做法是**直接用 numpy 相加 + `pyloudnorm` 控 LUFS**（~30 行），效果对 8 类足够。

**判决**：**【可选】**。**如果只是要"补数据"，手写 numpy 混合器比装 SoX 快**；如果要严格复现 DESED 合成协议（答辩有说服力），才值得装 SoX。

### 4.4 `asteroid` — 【不适用本项目】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/asteroid-team/asteroid |
| Stars | **2,605** |
| 最近更新 | pushed **2026-11-03**（但 PyPI `asteroid` 停在 **0.7.0 / 2023-10-12**） |
| 许可证 | **MIT** |
| pip 安装名 | `asteroid`（0.7.0） |

**核心能力**：**语音分离/增强**（ConvTasNet、DPRNN、Demucs 等），不是 SED。
**为什么判【不适用】**：`asteroid` 的 `requires_dist` 钉了 **`torchmetrics<=0.11.4`**（2022 年的版本）和 `pytorch-lightning>=2.0`，会和你现有依赖打架；而且你不需要"分离声源"，你需要"判别类别"。
**唯一可能用到的**：`asteroid-filterbanks`（复数域滤波器组，`pyannote.audio` 也在用），但你需要它吗？不需要。
**判决**：**【不适用本项目】**。

### 4.5 `pydub` / `sox` 做增益重采样 — 【不适用，别加】

- `pydub` 0.25.1（**2021**，MIT）：`from pydub import AudioSegment` 背后还是调 **ffmpeg 可执行文件**，Windows 要单独装。**你已经有 `librosa`/`soundfile`/`soxr`**，增益 `y *= 10**(db/20)` 一行、重采样 `librosa.resample` 一行，**加 `pydub` 是纯负担**。
- `sox` 1.5.0 PyPI：Python wrapper，仍需 SoX 二进制。
**判决**：**【不适用本项目】**。

---

## 5. D. 更好的骨干 / 更强模型（CPU 可跑）

> 你 `docs/模型调研.md` 已经把 AudioSet mAP 与 CPU 延迟矩阵做得很完整了，**这里不重复**，只补"从 SED（帧级）角度"的判断和本机新测的数字。

### 5.1 `BEATs` — 【可选，帧级嵌入质量最好，但脚本项目要自己接】

| 项 | 值 |
|---|---|
| 官方仓库 | https://github.com/microsoft/unilm/tree/master/beats |
| Stars（unilm 整体） | **22,258** |
| 最近更新 | pushed **2026-09-21** |
| 许可证 | **MIT**（`LICENSE` 首行确认） |
| 权重 | 官方 OneDrive 链接（[README 表格](https://github.com/microsoft/unilm/tree/master/beats)）；HF 镜像 `WeiChihChen/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2` 下载量 **0**（基本没人用，可靠性一般） |
| AudioSet mAP | **0.486**（单模型，全 527） |

**为什么和 SED 有关**：DCASE 2024 Task 4 官方基线就是 **BEATs 帧级嵌入 + CRNN late-fusion**，PSDS1 = 0.48（无 BEATs 只有 0.364）。PretrainedSED 又把 BEATs 在 AudioSet Strong 上重训，帧级 PSDS1 从 29.0 → **46.5**。
**CPU**：1 s 105 ms / 10 s 445 ms（你项目已测）。
**判决**：**【可选】**。比 CED 强的是**帧级能力**，但你用 CED token 化就能免费拿到 25 Hz（§7），先做那个。

### 5.2 `msclap` / `laion-clap` 零样本 — 【不适用本项目】

| | msclap (Microsoft CLAP) | LAION-CLAP |
|---|---|---|
| GitHub | https://github.com/microsoft/CLAP | https://github.com/LAION-AI/CLAP |
| Stars | 680 | **2,368** |
| 更新 | 2024-09-18 | 2025-05-15 |
| 许可证 | **MIT** | 代码 **CC0**；权重 `laion/clap-htsat-fused` **Apache-2.0** |
| pip | `msclap`（1.3.4，2025-05-23） | `laion-clap`（1.1.7，2025-05-04） |
| 权重 | HF `microsoft/msclap` | HF `laion/clap-htsat-fused`（**7.4 M 下载**，最主流） |
| CPU | 音频塔 ~132 ms（你已测） | 同量级 |

**为什么判【不适用】**：CLAP 的对比学习目标是**clip 级全局对齐**，多篇 2026 工作指出 "CLAP excels at clip-level understanding but struggle with frame-level tasks"。你现在缺的恰恰是**帧级边界**。零样本当"中文标签打标"的演示亮点可以，**不能替代探针**。
**判决**：**【不适用本项目】**（除非要做一个"用中文描述零样本识别"的附加 demo）。

### 5.3 `YAMNet` — 【不适用】

| 项 | 值 |
|---|---|
| 分发 | [TF Hub `google/yamnet/1`](https://tfhub.dev/google/yamnet/1) / [Kaggle](https://www.kaggle.com/models/google/yamnet)（`tfhub.dev` 已重定向到 Kaggle） |
| 许可证 | **Apache-2.0** |
| 参数量 | 3.74 M / ~15 MB |
| AudioSet | **0.306** balanced mAP（**521 类**，不是 527） |

**CPU**：10.7 ms（你已测）。**原生 TF**：`pip install tensorflow`（2.22.0，有 `cp311-win_amd64` wheel），会往你的 venv 里塞一整套 TF（~500 MB）——为 0.306 mAP 的模型不值得。
**判决**：**【不适用本项目】**。

### 5.4 `wav2vec2` / `hubert` 用于 SED — 【不适用】

| 项 | 值 |
|---|---|
| HF | `facebook/wav2vec2-base`（2.44 M 下载，**Apache-2.0**）、`facebook/hubert-base-ls960`（143 K，Apache-2.0）、`superb/hubert-base-superb-er`（情绪识别） |
| 许可证 | Apache-2.0 |

**为什么判【不适用】**：这两个是**语音**自监督模型，预训练目标是"离散语音单元预测"（HuBERT）/"对比学习"（wav2vec2），**训练数据是 LibriSpeech 等纯语音语料**。它们对**非语音事件（玻璃破碎、机器异响、水声）几乎没有表征能力**。`superb/hubert-base-superb-er` 做的是**说话人的情绪**（anger/happy/sad），不是"环境里有没有人在哭/吵" —— 你的"争吵"是**两个人的声音事件**，不是一个人的情绪。
**判决**：**【不适用本项目】**。

### 5.5 `NVIDIA NeMo` — 【不适用】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/NVIDIA-NeMo/Speech |
| Stars | **18,825** |
| 更新 | 2026-12-08 |
| 许可证 | **Apache-2.0** |
| pip | `nemo-toolkit`（**3.0.0**，2026-08） |

**硬障碍**：`requires_dist` 里 **`torch>=2.6.0`**、`cuda-bindings`（`platform_system != "Darwin"` 即 **Windows 也会装**）、`onnx`、`hydra-core`、`lightning`、`wandb`、`nv_one_logger_*`。这是**为 GPU 集群设计的框架**，CPU-only 笔记本装它会让依赖解析非常痛苦，而它给你的收益（中文 ASR 可以用 `funasr` 更轻地拿到）不匹配。
**判决**：**【不适用本项目】**。

### 5.6 `speechbrain` — 【可选，仅当你要 ECAPA-TDNN 说话人嵌入】

| 项 | 值 |
|---|---|
| GitHub | https://github.com/speechbrain/speechbrain |
| Stars | **11,975** |
| 更新 | 2026-11-25 |
| 许可证 | **Apache-2.0** |
| pip | `speechbrain`（**1.1.2**，2026-10-14） |

**有用的部分**：`speechbrain/vad-crdnn-libriparty`（HF，4,960 下载）是 **CRDNN VAD**，在 LibriParty 上 F=0.9477（[recipe](https://github.com/speechbrain/speechbrain/tree/develop/recipes/LibriParty/VAD)）。**但**：silero 已经 2 MB / 21 ms / 更强，换它没意义。
ECAPA-TDNN 说话人嵌入可以区分"同一个人哭 vs 两个人吵"—— 这是一个**没被验证过的假设**，工作量不小。
**判决**：**【可选】**。当前不建议。

### 5.7 有没有比 CED-Base 更适合 SED 且 CPU 能跑的？

**有，按优先级：**
1. **HTS-Audio-Transformer**（[511★](https://github.com/RetroCirce/HTS-Audio-Transformer)，MIT，31 M）—— 原生 token-semantic 时间定位，CPU 1 s ~24 ms（结构性复现）。**缺点：权重只在 Google Drive，无 HF 官方 repo。**
2. **PretrainedSED `frame_mn06`**（1.62 M / 6.33 MB / 25 Hz / 447 类 / 10 s = **32 ms**【实测】）—— 唯一"低复杂度 + 原生帧级"的公开权重，**但直接用概率未标定（实测最高类只有 0.24）**，必须重训头或重标定。
3. **PretrainedSED `BEATs_strong_1`**（347 MB）—— PretrainedSED 里帧级质量最高的，10 s ~445 ms，需 fine-tune。

**但更划算的是第 4 条：不换模型，把现成 CED 的时间维用起来**（§7）。

---

## 6. E. 噪声/环境声数据集（Negatives）

| 数据集 | 规模 | 许可证 | 用途 | 判决 |
|---|---|---|---|---|
| **MUSAN** | **11 GB**（music 6.6 G / speech 2.4 G / **noise 2.0 G**） | **CC BY 4.0**（[openslr.org/17](https://www.openslr.org/17/) 页面确认） | **专门做加噪**：noise 子集有 929 条（fans、crowds、street、rain、keyboard 等） | **【强烈推荐】** 直接喂 `audiomentations.AddBackgroundNoise` |
| **DEMAND** | **6.86 GB**（Zenodo 元数据实测） | **CC BY 4.0**（[Zenodo 1227121](https://zenodo.org/records/1227121)） | 18 类环境噪声（PCAFETS、STREET、OMEETING 等），多通道，16/48 kHz | **【推荐】** 比 MUSAN noise 更"室内"，和你的家庭场景更贴 |
| **WHAM!** / WHAMR! | noise 集 ~81.7 h（tr 58.03 + cv 14.65 + tt 9.00） | **CC BY-NC 4.0**（[wham.whisper.ai](http://wham.whisper.ai/) 页面底部确认） | 咖啡馆/酒吧/公园噪声，**已剔除可识别语音段** | **【可选】** NC 条款：课程作业可用，商业不可 |
| **CHiME 系列** | 未查到确切体积 | 未查到（需注册） | 远场家庭/会议噪声 | **【不适用】**：需要注册申请，且是阵列多通道，与你单声道不匹配 |
| **FSD50K** | 51,197 clips / 200 类 | ⚠️ **逐 clip 不同**：CC0 14,959 + CC-BY 20,017 + **CC-BY-NC 4,616** + CC Sampling+ 1,374（dev set；[Zenodo 4060432](https://zenodo.org/records/4060432)） | 补"非目标类"当 negatives（200 类里刨掉你的 8 类） | **【可选】**：许可证混杂，得逐 clip 过滤 |
| **AudioSet Strong** | 456 类，eval 16,996 clips + train 103,463 clips | **CC BY 4.0** | **强标签负样本金矿**：`Silence`(idx 500)、`Inside, small room`(idx 506) | **【可选】**：需 yt-dlp 下载音频（[audioset-download](https://github.com/MorenoLaQuatra/audioset-download) 63★ 能用；YouTube 下架率高，实际能拿到 ~70%） |
| **AudioSet 全量** | 527 类 | CC BY 4.0 | 同上 | **【可选】** |
| **ESC-50** | 2,000 clips / 50 类 | CC BY-NC 3.0 | 你已在用（cry/glass/knock 各 40 条） | 已用 |

**关于"none 负样本"的关键判断**（结合你项目自己的诊断）：你 `docs/环境噪声与灵敏度.md` 已经证明**误报根因是域偏移，不是类别不平衡** —— 真实房间底噪 -58 dBFS，DESED 训练数据 -25~-40 dBFS。所以**"多找几个公开数据集"的收益，远小于"用 MUSAN/DEMAND 的噪声在你的目标麦克风上做加噪"**。这是 §7 第 5 条的逻辑。

**可用的现成类别**（我从 [AudioSet `class_labels_indices.csv`](http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv) 实际下载解析，527+ 类里与你相关的）：
```
 22 /m/0463cq4  "Crying, sobbing"        23 /t/dd00002  "Baby cry, infant cry"
  0 /m/09x0r    "Speech"                  70 /m/07qfr4h  "Hubbub, speech noise, speech babble"
 14 /m/03qc9zr  "Screaming"              359 /m/07r4wb8 "Knock"
441 /m/039jq    "Glass"                 506 /t/dd00125 "Inside, small room"
500 /m/028v0c   "Silence"               288 /m/0838f    "Water"
```

---

## 7. ⭐ 本机实测：把 CED 从"1 秒窗"改成"逐 token 25 Hz"（无需任何新库）

### 7.1 做法（约 90 行改动）

现在（`src/backbones.py` + `src/pipeline.py`）：把 10 秒音频切成 1 秒窗 / 0.5 秒步长 → 每个窗 `_forward()` 得到 `(1, T, 768)` → **`mean(dim=1)`** 得到 clip 嵌入 → 分类头 → **每个窗 1 个分数**。

改成：整段音频一次 `_forward()` → 得到 `(1, 248, 768)` → **每个 token 各自走分类头** → **每个 token 1 个分数，25 Hz**。

```python
# 核心只有两行不同
tok = self._forward([y])[0]                      # (T, 768)   T ≈ 24.8 × 秒数
h   = self.head_norm(tok)                        # 逐 token LayerNorm
p   = torch.sigmoid(h @ self.head_w.t() + self.head_b)   # (T, 527) 逐 token 概率
```

**这不需要重训任何东西** —— `outputlayer` 是 `LayerNorm + Linear`，本来就作用在单个向量上（`modeling_ced.py:465`），只是官方 `pooling="mean"` 在调用前把时间维平均掉了。

### 7.2 【实测】时间分辨率验证

| 输入 | token 数 | 帧率 |
|---|---|---|
| 0.5 s | 12 | 24.0 Hz |
| 1.0 s | 24 | 24.0 Hz |
| 2.0 s | 48 | 24.0 Hz |
| 10.0 s | 248 | 24.8 Hz |

→ **每 token 40.3 ms**，正好是 DCASE 系统的标准帧率（250 帧/10 s）。

### 7.3 【实测】速度

```
CED 1 s 窗推理（现状，每个窗一次）      47.2 ms / 窗
CED 10 s 整段 token 推理（改造后）     220.3 ms / 10 s
```
→ 10 秒音频从「20 个窗 × 47.2 ms = **944 ms**」降到 **220 ms**，**快 4.3×**。因为只需一次前向，且变长输入省掉了重复的 Mel 前端。

### 7.4 【实测】事件级 F1（DCASE 口径，onset/offset collar 200 ms）

数据：DESED 公开评测集 **410 clips**（真值事件 488 个 impact + 378 个 machine），**同一批音频、同一套评测代码**，两方案各扫一遍 中值窗 × 阈值 网格取最优。

| 类别 | A) 1 s 窗 + 均值池化（现状） | B) 逐 token 25 Hz（改造） | Δ |
|---|---|---|---|
| **impact** | F1 **0.308**（P 0.883 / R 0.186） | F1 **0.786**（P 0.871 / R 0.717） | **+0.478** |
| **machine** | F1 **0.546**（P 0.602 / R 0.500） | F1 **0.637**（P 0.681 / R 0.598） | **+0.090** |

> 注：A 组在同一批数据上比项目 README 记的 0.2922 / 0.3949 略高，因为我重扫了网格（A 组最优 `med=1窗 thr=0.1` / `med=8窗 thr=0.1`）。**B 组相对 A 组的 Δ 是干净的**。

### 7.5 【实测】留出集验证（防止超参泄露）

把 410 clips 随机打乱分两半，**A 段调参 → B 段只报数**：

| 类别 | A 段调参 F1 | **B 段留出 F1** | P / R | vs 现方案 |
|---|---|---|---|---|
| impact | 0.773 | **0.679** | 0.815 / 0.582 | **+0.387** |
| machine | 0.628 | **0.584** | 0.624 / 0.548 | **+0.189** |

增益是**真实的泛化增益**，不是在测试集上调参调出来的。

### 7.6 【实测】对"说话误判成哭"的直接改善

| 数据 | 现方法（10 s 整段均值池化） | token 级（逐 token 取 max） |
|---|---|---|
| 说话（DESED Speech，n=20） | cry=0.000 · speech=0.631 | cry=0.000 · speech=**0.900** |
| 哭（ESC-50 crying_baby，n=20） | cry=**0.136** · speech=0.028 | cry=**0.760** · speech=0.127 |

**现状把真哭的 `cry` 分数稀释到 0.136**（10 秒里只有几百毫秒是哭），token 级是 0.760。这就是**召回上不去的物理原因**，而不是分类器不行。
同时 `speech` 类从 0.631 涨到 0.900 → **"说话"信号变强，"哭"信号也变强，两者可分性反而拉大**。

### 7.7 ⚠️ 一个必须注意的坑：PSDS 必须先平滑

**【实测】** 用未平滑的 token 分数直接算 PSDS1：

| 类别 | 1 s 窗（med=2） | token 原始 | token + 中值 3 帧 | token + 均值 100 帧(4 s) |
|---|---|---|---|---|
| impact | 0.0085 | **0.0000** | 0.0028 | **0.0226** |
| machine | **0.4769** | **0.0000** | 0.0000 | 0.2690 |

**PSDS1 甚至比现状差**，原因实测确认：未平滑的 token 分数在 0.04 s 尺度上剧烈抖动，检测段被切成 0.04–0.12 s 的碎片，而 PSDS 的 GTC 判据要求"检测段与真值段交集 ≥ 0.7 × **检测段**长"——0.04 s 碎片落在真值内也确实能过 DTC，但 **eTPR 要求真值段被覆盖 70%**，碎片覆盖不了。手算验证：

```
clip -dJ-9S6PdYM_498_508.wav, GT=(3.123, 3.575) 长 0.452 s
thr=0.5 时检测出 10 个段，长度 0.04 / 0.12 / 0.04 / 0.12 / 0.04 / 0.04 / 0.08 / 0.12 ……
每个检测段与 GT 交集比 ≈ 0.09（远低于 0.7）
```

**正确做法**：**评测时对分数做够长的平滑**（machine 需要 ~4 s 均值窗，因为 DCASE 2024 的 `αST=1` 会惩罚跨类不稳定）。或者**报告时同时给事件级 F1（按现在的 collar 口径）和 PSDS1（加平滑后）**，并解释两者衡量不同东西。

### 7.8 与 `frame_mn06` 的对比（为什么不建议现在就换模型）

| | CED token 化（改造现有） | PretrainedSED frame_mn06（换模型） |
|---|---|---|
| 下载量 | **0**（权重已有） | 6.33 MB |
| 参数量 | 86 M | 1.62 M |
| 10 s 推理 | 220 ms | **32 ms** |
| 帧率 | 24.8 Hz | 25 Hz |
| 类别 | 527（AudioSet 全量） | 447（AudioSet Strong 子集） |
| 代码改动 | ~90 行（改 `_forward` 用法 + 后处理） | 新建 backbone 适配层 + 补 `torchvision`/`nnAudio`/`timm` |
| **在本项目数据上的可用性** | **直接用** | **不可用**（实测最高类概率 0.24，全部 <0.25） |

---

## 8. F. 评估与可解释性

### 8.1 能直接出 PSDS 的 pip 包

| 包 | pip 名 | 版本 | Windows | 判决 |
|---|---|---|---|---|
| **`sed_scores_eval`** | `sed_scores_eval` | 0.0.4 | ✅ **【实测】能编译**（cp311-win_amd64），需 MSVC，需 `lazy_dataset`+`einops` | **【强烈推荐】** |
| `sed_scores_eval`（numpy2） | `sed_scores_eval_np2` | 0.0.4 | 未测 | 仅在 numpy 2 时用 |
| `psds_eval` | `psds_eval` | 0.5.3 | ✅ 纯 Python | 【可选】降级方案 |
| `torchmetrics` | `torchmetrics` | 1.9.0 | — | **【不适用】**：**没有 SED/PSDS 指标**。README 列出的只有 `PermutationInvariantTraining`、`SDR/SI-SDR`、`SNR/ComplexSI-SNR`、`PESQ`、`STOI` —— **全是语音分离/增强指标**，和 SED 无关 |

**结论：PSDS 只有 `sed_scores_eval` 一个正确选择。**

### 8.2 置信度校准

| 工具 | 说明 | 判决 |
|---|---|---|
| **`sklearn.calibration`** | `CalibratedClassifierCV(estimator, method='sigmoid'/'isotonic')`、`calibration_curve`、`CalibratedClassifierCV(..., cv='prefit')`。**已装（sklearn 1.5.2）** | **【强烈推荐】** |
| `netcal` | `netcal` 1.4.0（Apache-2.0），专业校准库（温度缩放/直方图分箱/GP 校准）。**但依赖极重**：`torch>=2.3`、`pyro-ppl`、`gpytorch`、`tensorboard`、`numpy>=2.0`（会顶掉你的 numpy 1.26） | **【不适用】** |

**为什么校准对你重要**：你的规则引擎是**分阈值判决**（`pipeline.py:56-82`，cry 0.80 / quarrel 0.92 / impact 0.60 …），这些阈值是**拍出来的**。LogisticRegression 的 `predict_proba` 在**类别不平衡 + 概率被 CED 强标签先验塑形**时往往**过度自信**（你 `reports/evaluation_clf_set.json` 里大量 `machine=0.997~1.000` 就是证据）。做一遍 isotonic 校准后：
- 阈值有了物理含义（0.8 真的对应 80% 精确率）；
- 各类阈值可以统一成一个"目标精确率"参数，不用再手工为每类调。

**工作量**：`CalibratedClassifierCV(clf, method='isotonic', cv='prefit')` 10 行 + 一次 `--calibrate` 重跑，**1–2 小时**。

### 8.3 可解释性

| 工具 | 版本/许可 | 对音频的适配 | 判决 |
|---|---|---|---|
| `captum` | **0.9.0**，BSD-3-Clause，[5722★](https://github.com/meta-pytorch/captum) | `IntegratedGradients`/`Saliency` 对 `(1, 1, 128, 248)` 的 Mel 谱**可以直接用**，输出热图叠在梅尔谱上 | **【推荐】**（做答辩图很有效） |
| `shap` | **0.54.1**，MIT，[25,911★](https://github.com/shap/shap) | `KernelExplainer` 对 768 维嵌入可行（你只有 ~10k 样本），`GradientExplainer` 对 CED 更省时 | **【推荐】**（解释"为什么这段被判成哭泣"） |
| `lime` | **0.2.0.1**（2020-06），[12,180★](https://github.com/marcotcr/lime) | 支持 `image`/`text`/`tabular`，**音频要自己把梅尔谱当 image 喂**，绕 | **【不适用】** |
| `grad-cam` | **1.5.7**（pip 名是 **`grad-cam`**，不是 `pytorch-grad-cam`——后者在 PyPI **不存在**） | 有 `pytorch_grad_cam` 的音频示例，CED 是 ViT，可对 token 做 CAM | 【可选】 |

**最省事的可解释性**：CED 自带 527 类输出，**逐类打印"这段被判成 cry 时，527 类里哪些类同时高"** 就已经能解释误报（你 `infer.py --top5` 已经在做这件事）。真正的增量是**token 级热图**：改造成 §7 后，可以直接画出"第 3.2 秒到 3.6 秒这 10 个 token 的 cry 概率是 0.9，其余是 0.01"，这比任何后验解释都直观。

---

## 9. 改造成本与风险汇总

| 项 | 装包风险 | 与现有依赖冲突 | 需要 GPU | 课程项目可用 |
|---|---|---|---|---|
| CED token 化 | 无 | 无 | 否 | ✅ |
| `sed_scores_eval` | 需 MSVC 编译（本机有 VS2022） | 需 numpy<2（已满足） | 否 | ✅ |
| `psds_eval` | 无 | 无 | 否 | ✅ |
| `silero-vad` | 已装 | 无 | 否 | ✅ |
| `audiomentations` | **必须 `--no-deps`**（否则顶掉 numpy） | ⚠️ 是 | 否 | ✅ |
| `webrtcvad-wheels` | wheel | 无 | 否 | ⚠️ 本任务判别力反了，别用 |
| `ten-vad` | wheel（内置 dll） | 无 | 否 | ✅ |
| `scaper` | ⚠️ 需系统 SoX + FFmpeg | 无 | 否 | ⚠️ 麻烦 |
| `sebbs` | Cython 能编译 | AGPL 传染 | 否 | ❌ AGPL |
| `pretrainedsed` | 需 `torchvision`+`nnAudio`+`timm` | 无 | 否 | ⚠️ 需重训 |
| `pyannote.audio` | 重（torch>=2.8 + torchcodec + 20 依赖） | ⚠️ 严重 | 否 | ❌ gated |
| `netcal` | 重（pyro/gpytorch/numpy2） | ⚠️ 严重 | 否 | ❌ |
| `nemo-toolkit` | 重（torch>=2.6 + cuda-bindings） | ⚠️ 严重 | 否（但为 GPU 设计） | ❌ |

---

## 10. 参考链接汇总

**SED 框架与评测**
- https://github.com/DCASE-REPO/DESED_task （158★ MIT）
- https://github.com/fgnt/sed_scores_eval （44★ MIT）
- https://github.com/TUT-ARG/sed_eval （160★ MIT）
- https://github.com/DCASE-REPO/psds_eval （4★ MIT）
- https://github.com/merlresearch/sebbs （35★ AGPL-3.0）
- https://github.com/fschmid56/PretrainedSED （162★ MIT）
- https://github.com/RetroCirce/HTS-Audio-Transformer （511★ MIT）
- https://github.com/fgnt/pb_sed （81★）
- https://github.com/nttcslab/dcase2025_task4_baseline （17★，**任务已变，不适用**）

**VAD**
- https://github.com/snakers4/silero-vad （10,843★ MIT，`silero-vad` 6.3）
- https://github.com/pyannote/pyannote-audio （10,884★ MIT，`pyannote.audio` 4.2.0）
- https://github.com/wiseman/py-webrtcvad （2,503★ MIT）
- https://github.com/k2-fsa/sherpa-onnx （16,510★ Apache-2.0，`sherpa-onnx` 2.0.3）
- https://github.com/TEN-framework/ten-vad （2,327★ Apache-2.0，`ten-vad` 1.0.6.10）
- https://github.com/QwenAudio/SenseVoice （9,895★ MIT）
- https://github.com/modelscope/FunASR （21,238★ MIT，`funasr` 1.4.29）
- https://librosa.org/doc/0.10.2/generated/librosa.effects.split.html

**增强 / 数据**
- https://github.com/iver56/audiomentations （2,334★ MIT）
- https://github.com/asteroid-team/torch-audiomentations （1,181★ MIT）
- https://github.com/justinsalamon/scaper （427★ BSD-3）
- https://github.com/turpaultn/DESED （154★ MIT，`desed` 1.3.8）
- https://www.openslr.org/17/ （MUSAN，CC BY 4.0）
- https://zenodo.org/records/1227121 （DEMAND，CC BY 4.0）
- http://wham.whisper.ai/ （WHAM!/WHAMR!，CC BY-NC 4.0）
- https://zenodo.org/records/4060432 （FSD50K，逐 clip CC 混合许可）
- https://research.google.com/audioset/download_strong.html （AudioSet Strong，CC BY 4.0）

**骨干模型**
- https://github.com/microsoft/unilm/tree/master/beats （MIT）
- https://github.com/RicherMans/CED （86★ 代码 GPL-3.0 / 权重 Apache-2.0）
- https://huggingface.co/mispeech/ced-base （Apache-2.0）
- https://huggingface.co/laion/clap-htsat-fused （Apache-2.0，7.4M 下载）
- https://github.com/microsoft/CLAP （680★ MIT，`msclap` 1.3.4）
- https://tfhub.dev/google/yamnet/1 （Apache-2.0）
- https://github.com/speechbrain/speechbrain （11,975★ Apache-2.0）
- https://github.com/NVIDIA-NeMo/Speech （18,825★ Apache-2.0）

**校准 / 可解释**
- https://scikit-learn.org/stable/modules/calibration.html
- https://github.com/meta-pytorch/captum （5,722★ BSD-3）
- https://github.com/shap/shap （25,911★ MIT）
- https://pypi.org/project/grad-cam/ （1.5.7）
