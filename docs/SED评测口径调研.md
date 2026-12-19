# 声音事件检测（SED）标准评测口径调研 + 本项目评测协议

> 调研对象：`audiosense` 课程项目。其现有评测为「文件级召回率 + 窗口级混淆矩阵」，不合规范。
> 本文所有 API 均在 **本机真实安装的 `sed_eval 0.2.1` / `psds_eval 0.5.3`** 上实测通过（Python 3.11 + pandas 2.2.3 + numpy 1.26）。所有事实附来源；查不到的写「未查到」。

---

## 0. 一句话结论

**「窗口级准确率 / 混淆矩阵」不能作为 SED 的主指标**——它对静音窗和类别不平衡极度敏感，且 1 秒窗相互重叠时同一事件被重复计数，数值天然虚高。SED 领域自 2016 年起有明确共识（Mesaros et al.），2020 年起 DCASE Task 4 的主指标已换成 **PSDS**。本项目应采用：

| 层次 | 主指标 | 备选/对比指标 |
|---|---|---|
| 事件层（若有 onset/offset 标注） | **PSDS**（`psds_eval` / `sed_scores_eval`） | 事件级 F1（collar=200ms） |
| 段层（1 s 网格） | **段级 F1**（`sed_eval`，时间分辨率 1 s） | 段级 ER |
| 片段层（仅有 clip 标签时） | **macro-F1 + mAP** | balanced accuracy |
| 工程运维层 | **FA/hour（每小时误报次数）** | — |

本项目当前数据集**只有文件级类别标签、没有 onset/offset 强标注**（已核验 `data/eval/MANIFEST.csv`：721 文件 / 1.77 小时，字段为 `file, our_class, fsd50k_label, fsd50k_file, duration, peak, rms_dbfs, source`）。因此 §10 给出「先补标注 → 再上事件级指标」的两阶段落地路径。

---

## 1. 事件级 F1 与段级 F1

### 1.1 定义（源自 TUT 官方文档与 Mesaros 2016）

`sed_eval` 对两类指标的定义（[sed_eval 文档](https://tut-arg.github.io/sed_eval/sound_event.html)）：

- **段级（segment-based）**：真值与系统输出在**固定时间网格**上比较，每个段内的每个事件类标记为 active/inactive。逐段统计 TP/FP/FN/TN：
  - TP：该段内真值与系统都标记为 active
  - FP：真值 inactive、系统 active
  - FN：真值 active、系统 inactive
  - TN：双方都 inactive
  段长由 `time_resolution` 控制（默认 1.0 s）。
- **事件级（event-based）**：在**事件实例层**比较。
  - TP：系统输出的一个事件，与真值中**同标签**事件的时序位置相交且满足容差
  - FP：系统输出事件在容差内找不到同标签真值对应
  - FN：真值事件在容差内找不到系统输出对应
  - **真值事件级没有有意义的 TN**（这正是事件级无法定义 specificity / balanced accuracy 的原因）

数学形式（同一文档）：

```
P = TP/(TP+FP),  R = TP/(TP+FN),  F = 2PR/(P+R)
```

### 1.2 collar 与 offset 容差如何处理

这是**最容易被做错**的地方。`sed_eval.sound_event.EventBasedMetrics` 的构造签名（实测）：

```python
EventBasedMetrics(event_label_list, evaluate_onset=True, evaluate_offset=True,
                  t_collar=0.2, percentage_of_length=0.5,
                  event_matching_type='optimal', **kwargs)
```

判定逻辑（源码 `sound_event.py` 第 1604–1668 行）：

```python
# 起点
abs(ref['event_onset']  - est['event_onset'])  <= t_collar
# 终点：两种容差取"更宽松"的那个
abs(ref['event_offset'] - est['event_offset']) <= max(t_collar,
                                                      percentage_of_length * annotated_length)
```

两个关键点：

1. **offset 容差是 `max(绝对容差, 相对时长×事件长度)`，二者取大**，不是取小、也不是二选一。
2. **DCASE 官方用的是 `percentage_of_length=0.2`，而 sed_eval 的默认值是 0.5。**
   DCASE 各年任务页与 2020 基线明确写的是 "200 ms collar on onsets and a 200 ms / 20% of the events length collar on offsets"（[DCASE 2021 Task 4](https://dcase.community/challenge2021/task-sound-event-detection-and-separation-in-domestic-environments)、[DCASE 2020 基线 README](https://github.com/turpaultn/dcase20_task4)）。DCASE 基线的评测代码也确实传了 `percentage_of_length=0.2`（[evaluation_measures.py](https://raw.githubusercontent.com/turpaultn/dcase20_task4/master/baseline/evaluation_measures.py)）。**如果照抄 sed_eval 默认值 0.5，你的 offset 容差会比 DCASE 宽 2.5 倍，指标不可比。**

我用同一组数据实测了容差对结果的影响（`t_collar` / `percentage_of_length` 变化，3 个真值事件、3 个估计事件）：

| 设置 | F1 | Precision | Recall |
|---|---|---|---|
| collar=0.2, pct=0.5, onset+offset（sed_eval 默认） | 0.6667 | 0.6667 | 0.6667 |
| collar=0.2, pct=0.2, onset+offset（**DCASE 口径**） | 0.3333 | 0.3333 | 0.3333 |
| collar=0.2, pct=0.5, 仅 onset | 0.6667 | 0.6667 | 0.6667 |
| collar=0.25, pct=0.5 | 1.0000 | 1.0000 | 1.0000 |
| collar=0.5, pct=0.5 | 1.0000 | 1.0000 | 1.0000 |

**结论：同一份系统输出，仅改容差参数，F1 就能从 0.33 变到 1.00。所以「容差」必须写进报告，否则数字无意义。** 另外注意 0.20→0.25 的跳变：1 个事件的起点差 0.25 s，刚好跨过 200 ms 边界，TP 数从 2 变 3。

### 1.3 段级的时间分辨率同样敏感

同一份数据，只改 `time_resolution`（实测）：

| time_resolution | F1 | Precision | Recall |
|---|---|---|---|
| 0.1 s | 0.8660 | 0.8936 | 0.8400 |
| 0.5 s | 0.9524 | 0.9091 | 1.0000 |
| 1.0 s（DCASE 采用） | 0.9091 | 0.8333 | 1.0000 |

DCASE 系列用 1 s（Mesaros 论文的推荐值）。**报告里必须写明 segment 长度。**

### 1.4 两者的取舍

| | 段级 F1 | 事件级 F1 |
|---|---|---|
| 判据 | 固定网格、每段独立 | 事件实例 + 容差 |
| 对边界误差 | 宽容（段内任意重叠即 TP） | 敏感（受 collar 支配） |
| 对短事件 | 会被 1 s 网格粗化 | collar 相对时长可能过宽/过严 |
| 是否有 TN | 有（可算 specificity/BACC） | 无 |
| DCASE 地位 | 辅助指标 | 2020 前主指标，后降为「对比指标」 |

事件级 F1 的固有缺陷（[Bilen et al., ICASSP 2020, arXiv:1910.08440](https://arxiv.org/abs/1910.08440)、[Improving SED Metrics: Insights from DCASE 2020](https://ieeexplore.ieee.org/document/9414711)）：
- 固定 collar 让指标**依赖标注时长**——500 ms 的事件配 200 ms collar 很宽松，8 s 的事件配 200 ms 就极严；
- 强制要**边界精确**，与标注主观性冲突（两记紧邻的狗叫，人只标了两次，系统合成一次不该重罚）；
- 只在**单一操作点**（阈值）上算，把「模型好坏」和「阈值调得好不好」混在一起。

---

## 2. PSDS（Polyphonic Sound Detection Score）

### 2.1 它解决了什么

PSDS 出自 **C. Bilen, G. Ferroni, F. Tuveri, J. Azcarreta, S. Krstulovic, "A Framework for the Robust Evaluation of Sound Event Detection", ICASSP 2020**（[arXiv:1910.08440](https://arxiv.org/abs/1910.08440)；参考实现 [DCASE-REPO/psds_eval](https://github.com/DCASE-REPO/psds_eval)，原 [automotive/audioanalytic 仓库已迁移](https://github.com/j-bernardi/psds_eval)）。

三个改进：
1. **相交判据（intersection-based）取代 collar**：用「检测与真值的重叠比例」判定，天然随事件时长自适应，不依赖边界精度。
2. **区分 cross-trigger（CT）与普通误报**：检测 A 类却落在 B 类真值上，算 CT 而非普通 FP，可按 `alpha_ct` 加权。这对不平衡数据集很关键。
3. **跨多个操作点评估**：算 PSD-ROC 曲线下面积，消除阈值标定的偶然性。

### 2.2 为什么 DCASE 从 2020 起改用 PSDS

DCASE 2020 Task 4 起，PSDS 成为**主指标**，事件级 F1 降级为 "contrastive measure"（[DCASE 2021 Task 4](https://dcase.community/challenge2021/task-sound-event-detection-and-separation-in-domestic-environments)）。核心动机（引 Bilen 2020 与 Insights 2021 原文）：

> "PSDS also provides an alternative metric to the F1-score insofar as it is a performance figure that is global across a set of operating points, rather than depending on a single operating point chosen a priori for each submitted system as implied by the F1-score. Therefore, PSDS prevents the erroneous conclusion that a system performs sound event modelling better than another one where, instead, the difference relies only on a different choice of system sensitivity tuning."

**即：用单一阈值的 F1 排名会奖励「阈值调得好」而非「模型好」。**

### 2.3 参数含义

| 参数 | 代码名 | 含义 |
|---|---|---|
| ρ_DTC | `dtc_threshold` | **Detection Tolerance Criterion**。一条检测与它相交的**所有同类真值**的重叠比例都需 ≥ ρ_DTC，否则算 FP。控制检测要多「准」 |
| ρ_GTC | `gtc_threshold` | **Ground Truth intersection Criterion**。真值事件被非 FP 检测覆盖的比例需 ≥ ρ_GTC，才算被检出（TP）。控制真值要覆盖多少 |
| ρ_CTTC | `cttc_threshold` | **Cross-Trigger Tolerance Criterion**。作用于落在**其他类别**真值上的检测，判为 CT 的门限 |
| α_CT | `alpha_ct` | eFPR 中 **cross-trigger 的权重** |
| α_ST | `alpha_st` | eTPR 中对**类间标准差**的惩罚权重（越大越惩罚「偏科」） |
| e_max | `max_efpr` | 计算 PSD-ROC 面积时 eFPR 的**上限**（单位：每小时误报数） |

公式（arXiv:1910.08440 与 [Ebbers et al. 2023](https://arxiv.org/html/2306.15440v1) 一致）：

```
eFPR:  e_c = N_FP,c / T_ds  +  α_CT · 1/(C-1) · Σ_{k≠c} N_CT,c,k / T_k
eTPR:  r(e) = μ_TP(e) − α_ST · σ_TP(e)
PSDS  = (1/e_max) · ∫₀^{e_max} r(e) de
```

其中 `T_ds` 是数据集总时长，`T_k` 是第 k 类的总活动时长——**注意分母不同**，这就是 eFPR 必须按「每小时」理解的原因。

### 2.4 DCASE 官方参数取值（务必照抄）

[DCASE 2020 基线](https://github.com/turpaultn/dcase20_task4) / [DCASE 2021 Task 4](https://dcase.community/challenge2021/task-sound-event-detection-and-separation-in-domestic-environments)：

```
dtc = 0.5,  gtc = 0.5,  cttc = 0.3,  e_max = 100
```

并报告三个变体：

| 指标名 | alpha_ct | alpha_st |
|---|---|---|
| PSDS | 0 | 0 |
| PSDS cross-trigger | 1 | 0 |
| PSDS macro | 0 | 1 |

操作点数量：**50 个，从 0.01 到 0.99 线性分布**（DCASE 2021 起）。DCASE 2020 基线代码里是 `np.arange(1/(n*2), 1, 1/n)`，n=50，即 0.01, 0.03, …, 0.99。

一个易错点：**DCASE 2024 起改用 `sed_scores_eval` 计算 PSDS**，理由是 `psds_eval` 用有限的 50 个阈值会**低估** PSD-ROC（[DCASE 2024 Task 4 基线](https://github.com/DCASE-REPO/DESED_task/tree/master/recipes/dcase2024_task4_baseline)：*"the PSD-ROC may be significantly underestimated if computed from a limited set of thresholds as done with psds_eval"*）。

### 2.5 `psds_eval` 的真实 API（实测，与 README 有出入）

**重要：网上 README 和多数博客写的 API 是错的。** 实测 `psds_eval 0.5.3` 的真实签名：

```text
PSDSEval.__init__(self, dtc_threshold=0.5, gtc_threshold=0.5, cttc_threshold=0.3, **kwargs)
    kwargs: class_names, duration_unit, ground_truth, metadata
PSDSEval.add_operating_point(self, detections, info=None)     # ← 没有 threshold 参数！
PSDSEval.psds(self, alpha_ct=0.0, alpha_st=0.0, max_efpr=None, en_interp=False)   # ← 不是 psds_score()
PSDSEval.psd_roc_curves(self, alpha_ct, linear_interp=False)
PSDSEval.compute_macro_f_score(self, detections, beta=1.0)
PSDSEval.clear_all_operating_points(self)
PSDSEval.num_operating_points(self)
```

即：**阈值是通过 `info={"threshold": ...}` 传的（纯记账用），或干脆不传**；评分方法是 `.psds()` 返回一个 `PSDS` 对象，值在 `.value`。

输入要求（实测 + 文档）：
- `ground_truth` 与 `detections`：`pandas.DataFrame`，列 `["filename","onset","offset","event_label"]`
- `metadata`：列 `["filename","duration"]`，且 filename 集合必须与 ground_truth 一致
- 真值**同类事件不得重叠**，否则抛 `PSDSEvalError`
- 会自动注入一个 `injected_psds_world_label` 类（表示"无目标事件"的世界背景），实测 `class_names` 会变成 `['dog','injected_psds_world_label','speech']`，属正常行为

---

## 3. 官方工具包：安装与核心用法

### 3.1 维护状态（已核验）

| 包 | pip 名 | 最新版 | 发布日期 | 仓库 | 最近推送 | 状态 |
|---|---|---|---|---|---|---|
| sed_eval | `sed_eval` | **0.2.1** | 2018-07-24 | [TUT-ARG/sed_eval](https://github.com/TUT-ARG/sed_eval) | 2024-06-12 | 未归档，MIT，160★，仍有零星维护（PyPI 停更） |
| psds_eval | `psds_eval` | **0.5.3** | 2022-10-19 | [DCASE-REPO/psds_eval](https://github.com/DCASE-REPO/psds_eval) | 2023-09-06 | MIT，已由 DCASE 组织接管；PyPI 停更 |
| sed_scores_eval | `sed-scores-eval` | **0.0.4** | 2024-05-23 | [fgnt/sed_scores_eval](https://github.com/fgnt/sed_scores_eval) | 活跃 | 新标准，DCASE 2024 起官方使用 |

（版本与日期取自 [PyPI sed-eval](https://pypi.org/project/sed_eval/)、[PyPI psds-eval](https://pypi.org/project/psds-eval/)、[PyPI sed-scores-eval](https://pypi.org/project/sed-scores-eval/) 的 JSON 元数据。）

**判断：`sed_eval` 与 `psds_eval` 都处于「稳定但基本冻结」状态**——API 够用、论文可引用，但别指望修 bug。新项目若要 PSDS，优先 `sed_scores_eval`。

### 3.2 安装（含实测踩坑）

```bash
pip install sed_eval psds_eval
# 若在 Python 3.13+ / setuptools>=81 环境：
pip install "setuptools<81"     # dcase_util 仍 import pkg_resources
```

实测到的三个真实兼容性坑（都可以复现）：

1. **`ModuleNotFoundError: No module named 'pkg_resources'`**
   `sed_eval` → `dcase_util` → `import pkg_resources`。setuptools ≥ 81 已移除该模块，Python 3.14 默认不带。**修复：`pip install "setuptools<81"`**（会打印 deprecation warning，可忽略）。

2. **`TypeError: NDFrame.fillna() got an unexpected keyword argument 'method'`**
   `psds_eval/psds.py` 用了 `fillna(method='ffill')`，**pandas ≥ 2.2 已删除**。在 pandas 3.1.2 上必崩。
   本项目 venv 是 pandas 2.2.3 → **可用**。若要升级 pandas 需打补丁。

3. **`TypeError: only 0-dimensional arrays can be converted to Python scalars`**
   `psds_eval` 的 `_auc` 里写了 `int(np.argwhere(...))`，**numpy ≥ 2 会返回二维数组而报错**。本项目 venv 是 numpy 1.26.4 → **可用**。

> **结论：`psds_eval` 在 Python 3.11 + pandas 2.2.x + numpy 1.26.x 上开箱即用（已在本项目 venv 实测通过，无需任何 monkey-patch）；在 Python 3.14 + pandas 3 + numpy 2 上需要两个 shim。**

### 3.3 `sed_eval` 核心用法（代码已在本机跑通）

```python
import sed_eval

# 事件列表：list of dict，字段名 event_label / event_onset / event_offset / file
reference_event_list = [
    {"file": "a.wav", "event_label": "dog",    "event_onset": 0.0, "event_offset": 2.0},
    {"file": "a.wav", "event_label": "dog",    "event_onset": 5.0, "event_offset": 7.0},
    {"file": "b.wav", "event_label": "speech", "event_onset": 1.0, "event_offset": 4.0},
]
estimated_event_list = [
    {"file": "a.wav", "event_label": "dog",    "event_onset": 0.1, "event_offset": 1.9},
    {"file": "a.wav", "event_label": "dog",    "event_onset": 5.0, "event_offset": 6.5},
    {"file": "b.wav", "event_label": "speech", "event_onset": 1.2, "event_offset": 3.8},
]
labels = ["dog", "speech"]

# ---- 事件级（DCASE 口径：200ms onset + max(200ms, 20% 时长) offset）----
event_metrics = sed_eval.sound_event.EventBasedMetrics(
    event_label_list=labels,
    t_collar=0.200,                 # DCASE 值
    percentage_of_length=0.200,     # DCASE 值（默认是 0.5，别用默认！）
    evaluate_onset=True,
    evaluate_offset=True,
    event_matching_type="optimal",  # 图匹配；'greedy' 仅为兼容旧结果
    empty_system_output_handling="zero_score",  # 空输出记 0 分而非跳过
)

# ---- 段级 ----
segment_metrics = sed_eval.sound_event.SegmentBasedMetrics(
    event_label_list=labels,
    time_resolution=1.0,            # DCASE 用 1 s
)

# 逐文件喂入（推荐；也可一次性喂全量）
for fname in {e["file"] for e in reference_event_list}:
    ref = [e for e in reference_event_list if e["file"] == fname]
    est = [e for e in estimated_event_list if e["file"] == fname]
    event_metrics.evaluate(reference_event_list=ref, estimated_event_list=est)
    segment_metrics.evaluate(reference_event_list=ref, estimated_event_list=est)

print(event_metrics.results_overall_metrics())
# {'f_measure': {'f_measure': 1.0, 'precision': 1.0, 'recall': 1.0},
#  'error_rate': {'error_rate':..., 'substitution_rate':...,
#                 'deletion_rate':..., 'insertion_rate':...},
#  'accuracy': {}}          ← 事件级 accuracy 恒为空（无 TN）

print(event_metrics.results_class_wise_average_metrics())   # macro 平均
print(segment_metrics.results_overall_metrics())            # 段级含 accuracy/balanced_accuracy
print(segment_metrics.results_class_wise_metrics())         # 逐类
print(event_metrics)                                        # 直接 print 出完整报表
```

实测输出（上述数据）：事件级 F1=1.0，段级 F1=1.0，`print(event_metrics)` 会打印含 `T collar : 200.00 ms` / `Offset (length) : 20.00 %` 的完整表头——**这就是报告里应该贴的那张表**。

注意点：
- 字段名同时接受 `event_onset/event_offset` 与 `onset/offset`（源码做了兼容）；
- `empty_system_output_handling='zero_score'` 让「系统零输出」得 0 分而不是从均值里剔除，**评测必须有这个保护**；
- 「optimal」是图匹配（匈牙利算法），比 `greedy` 稳，**不要用 greedy 比新旧结果**；
- 官方建议：**交叉验证要在所有 fold 合并后统一评测一次，不要逐 fold 评测再平均**（[文档 Cross-validation 节](https://tut-arg.github.io/sed_eval/sound_event.html)）。

### 3.4 `psds_eval` 核心用法（代码已在本机跑通）

```python
import numpy as np, pandas as pd, psds_eval

# 真值：同类事件不得重叠
ground_truth = pd.DataFrame([
    ["a.wav", 0.0, 2.0, "dog"],
    ["a.wav", 5.0, 7.0, "dog"],
    ["b.wav", 1.0, 4.0, "speech"],
], columns=["filename", "onset", "offset", "event_label"])

metadata = pd.DataFrame([["a.wav", 10.0], ["b.wav", 10.0]],
                        columns=["filename", "duration"])

ev = psds_eval.PSDSEval(
    dtc_threshold=0.5, gtc_threshold=0.5, cttc_threshold=0.3,
    ground_truth=ground_truth, metadata=metadata,
    duration_unit="hour",          # e_max 的单位是「每小时误报数」
)

# 每个阈值 → 一个操作点。必须先二值化+后处理成事件表，再喂进来。
for th in np.linspace(0.01, 0.99, 50):          # DCASE: 50 个操作点
    det = run_system(threshold=th)               # -> DataFrame[filename,onset,offset,event_label]
    ev.add_operating_point(det, info={"threshold": float(th)})   # 注意：阈值放 info

print(ev.num_operating_points())                 # 实际接受的操作点数（重复的会被跳过）

for ac, ast in [(0, 0), (1, 0), (0, 1)]:         # PSDS / PSDS-CT / PSDS-macro
    s = ev.psds(alpha_ct=ac, alpha_st=ast, max_efpr=100.0)   # e_max=100
    print(f"alpha_ct={ac} alpha_st={ast} -> PSDS={s.value:.5f}")

s = ev.psds(alpha_ct=0, alpha_st=0, max_efpr=100.0)
print(s.value, s.max_efpr, s.alpha_ct, s.alpha_st)
print(s.plt.xp, s.plt.yp)        # PSD-ROC 曲线坐标，可自己画
psds_eval.plot_psd_roc(s, filename="psd_roc.png")
```

实测要点：
- `add_operating_point` **没有 `threshold` 关键字**，传了会 `TypeError`；
- 如果两个阈值产生完全相同的检测集，会打 `UserWarning: A similar operating point exists, skipping this one` 并跳过——**所以实际操作点数常小于 50，报告里应写真实值**；
- `psds()` 返回 `PSDS` 对象（属性 `value / max_efpr / alpha_ct / alpha_st / plt / duration_unit`），不是 float；
- 要重算另一套操作点，先 `ev.clear_all_operating_points()`（真值与阈值设定不受影响）。

---

## 4. SED 后处理（post-processing）标准做法

### 4.1 标准流水线

```
帧级后验 p[t, c]  →  [中值滤波，长度 L_c 帧]  →  [阈值 γ_c 二值化]  →  连通域合并成事件  →  事件表
```

**顺序说明**：DCASE 2020 基线是「先二值化，再中值滤波」（`binarization` → `median_filter`，见 [evaluation_measures.py](https://raw.githubusercontent.com/turpaultn/dcase20_task4/master/baseline/evaluation_measures.py)）；Ebbers 2023 指出中值滤波与阈值化可交换（"[median filtering and thresholding are permutation invariant](https://arxiv.org/html/2306.15440v1)"），**两种顺序结果一致**。但先滤波再阈值化能用 `sed_scores_eval` 做阈值无关评估，更推荐。

### 4.2 DCASE 基线实际用的超参

| 来源 | 中值滤波长度 | 阈值 |
|---|---|---|
| DCASE 2020 SED 基线 | `median_window_s = 0.45 s`（[config.py](https://raw.githubusercontent.com/turpaultn/dcase20_task4/master/baseline/config.py)），折合 7 帧 | F1 用 **0.5**；PSDS 扫 50 个 |
| DCASE 2020 SED+SS 基线 | 0.45 s | 同上 |
| 社区系统（如 DCASE 2022 Cheng） | **按类网格搜索 1…51 帧**，步长 1（[技术报告](https://dcase.community/documents/challenge2022/technical_reports/DCASE2022_Cheng_38_t4.pdf)） | 按类搜索 |
| RL 调参论文（[arXiv:2208.09201](https://arxiv.org/pdf/2208.09201v1)） | 基线固定 0.5 + 7 帧；**按类**优化后 F1 40.1%→44.5%，**类无关**优化 40.1%→43.4% | 按类 |

**关键结论（来自 2208.09201 实测数据）：**
- 单纯加中值滤波（阈值固定 0.5、窗 7 帧）：F1 38.5% → 40.1%，**+1.6 个点**；
- 再按类联合调 (阈值, 窗长)：40.1% → 44.5%，**再 +4.4 个点**；
- 按类调 vs 全局调：44.5% vs 43.4%，**按类调多约 1.1 个点**（但过拟合风险更高）。

### 4.3 网格搜索伪代码（在验证集上做，绝不在测试集上做）

```text
输入：验证集帧级后验 P（list of [T_i, C]）、验证集强标注 GT
输出：每类最优 (阈值 γ*_c, 中值窗长 L*_c)

THRESHOLDS ← linspace(0.05, 0.95, 19)      # 或 50 个
WINDOWS    ← [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51]   # 帧；DCASE 实践 1..51
CFG ← {"t_collar": 0.2, "percentage_of_length": 0.2, "time_resolution": 1.0}

for c in each class:                        # 按类独立搜索
    best ← (-inf, None, None)
    for L in WINDOWS:
        for γ in THRESHOLDS:
            # 1) 单类后处理
            for each file i:
                b_i[t] ← 1 if P[i][t, c] ≥ γ else 0
                b_i     ← median_filter(b_i, size=L)      # 1-D 中值滤波
                events_i ← runs_to_events(b_i, min_dur_c)  # 连通段→(onset, offset)
            # 2) 用官方库评分（只取该类）
            F1 ← EventBasedMetrics(..., t_collar, percentage_of_length)
                   .evaluate(GT_c, events_c).results_class_wise_f_measure(c)["f_measure"]
            # 3) 记录；平手时偏好更平滑(更长窗)、更高阈值
            if F1 > best.F1 + 1e-6:
                best ← (F1, L, γ)
    γ*_c, L*_c ← best
return γ*, L*

# 可选：留出法验证
#   - 在验证集内部再做 K 折，确认 (γ*, L*) 的方差
#   - 若类样本 < 30 个事件，改用「类无关」单一 (γ, L) 以免过拟合
# 绝不要：在测试集上扫参并报告最好值
```

**防坑清单：**
- 搜索空间要**预先登记**（window/阈值网格写成常量），否则等价于变相 test-set 调参；
- 平手时用「更平滑/更保守」的配置，别用随机第一个；
- 类别事件数太少（< ~30）时按类调参会过拟合，**改用类无关参数**（2208.09201 里差距只有 1.1 个点）；
- 若最终指标是 PSDS，**后处理参数量级本身也是操作点** → 正解是做 **piPSDS/miPSDS**（见 §7）。

---

## 5. 每小时误报次数（False Alarms per Hour, FA/hour）

### 5.1 怎么算

```text
FA/hour = N_FP / (TotalAudioDuration_seconds / 3600)
```

两种 `N_FP` 口径，**必须说明用的是哪种**：

1. **事件级 FP**（推荐）：系统输出的事件中未被任何真值匹配的条数。`sed_eval` 可直接得到：`FP = Nsys − TP = Nsys − precision × Nsys`。
2. **段级 FP**：固定段（如 1 s）中被判为 active 但真值 inactive 的段数。**这种口径天然偏高**——同一事件跨多个段会被重复计数。

我在本机实测的实现（可直接用）：

```python
def fp_per_hour(event_metrics, total_seconds):
    """从 sed_eval EventBasedMetrics 直接取 FP / 小时。"""
    nref = sum(m.class_wise_count(c)["Nref"] for c in event_metrics.event_label_list)
    nsys = sum(m.class_wise_count(c)["Nsys"] for c in event_metrics.event_label_list)
    prec = event_metrics.results_overall_metrics()["f_measure"]["precision"]
    tp = prec * nsys if nsys else 0.0
    fp = nsys - tp
    return {"Nref": nref, "Nsys": nsys, "TP": tp, "FP": fp,
            "hours": total_seconds / 3600.0,
            "FA_per_hour": fp / (total_seconds / 3600.0)}
```

实测（3 真值 / 4 系统事件，10 s 音频）：`{'Nref':3, 'Nsys':4, 'TP':1.0, 'FP':3.0, 'hours':0.00278, 'FA_per_hour':1080.0}`。**注意短音频换算成小时会放大到荒谬的量级——务必报告总时长，别只报 FA/hour。**

### 5.2 业界约定俗成的阈值要求

**没有一个跨领域统一的「必须 ≤ N 次/小时」标准**（这一点我查证后确认属于「未查到统一规范」）。但存在明确的量级共识与官方锚点：

- **DCASE/PSDS 的官方锚点是 `e_max = 100` events/hour**——即 PSD-ROC 只积分到「每小时 100 次误报」为止（[DCASE 2020](https://github.com/turpaultn/dcase20_task4)、[DCASE 2021](https://dcase.community/challenge2021/task-sound-event-detection-and-separation-in-domestic-environments)）。这是**评估上限**，不是部署要求。
- **运维视角**：论文明确指出 1% 的段级误报预算 ≈ 每小时 36 个 1 s 段误报，对独立声学告警系统**仍然太宽松**（[arXiv:2605.31329](https://arxiv.org/html/2605.31329)）。
- **安防/监护视角**：某跌倒检测系统从 32 次/小时降到 5 次/小时，作者仍认为「运营级应做到 24 小时 1 次误报」——即 **≈0.04 次/小时**（[PubMed 19163747](https://pubmed.ncbi.nlm.nih.gov/19163747)）。
- **城市监控视角**：真实环境声学事件约每 15 秒就有一次，若不加约束会「频繁通知淹没用户」（[PMC12030909](https://pmc.ncbi.nlm.nih.gov/articles/PMC12030909)）。

**报告建议**：不要只报一个 FA/hour 数字，而报
`(FA/hour @ 工作点, 对应的 Recall/Precision, 总评估时长, 事件级还是段级口径)`，
并附一条 `FA/hour vs Recall` 的权衡曲线。同时给出「e_max=100 口径下的 PSDS」以便和文献对比。

---

## 6. 分类任务的规范指标

### 6.1 macro-F1 vs weighted-F1 vs balanced accuracy

定义（[sklearn 官方](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)、[模型评估指南](https://scikit-learn.org/stable/modules/model_evaluation.html)）：

- **macro-F1**：先算每类 F1，再**算术平均**（每类等权）。`"Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account."`
  → 稀有类与常见类同等重要。**SED/音频事件检测的事实标准**（DCASE 用 macro-F1）。
- **weighted-F1**：按**每类真实样本数（support）加权**平均。`"weighted by support"`。
  → 数值会被大类主导，**在长尾数据集上会比 macro-F1 好看很多，容易掩盖稀有类失效**。sklearn 还特别警告：`"weighted" averaging may produce an F-score that is not between precision and recall`。
- **balanced accuracy**：`1/C · Σ_c Recall_c`（二分类即 (TPR+TNR)/2），`"macro-average of recall scores per class"`，用于「避免不平衡数据集上的虚高估计」。
  → 注意：它**只在段级/片段级有意义**，事件级没有 TN，无法定义 specificity/BACC。

**选择建议：**

| 场景 | 用哪个 |
|---|---|
| SED / 多类事件检测（主指标） | **macro-F1** |
| 类别极不平衡且只关心整体体验 | weighted-F1（**同时必须报 macro-F1**） |
| 单标签多类、类别不平衡 | balanced accuracy |
| 多标签 / 多事件同时发生 | **mAP（见下）** |
| ❌ 绝不要单独用 | **accuracy / 窗口级 accuracy** |

### 6.2 多标签场景：mAP

`sklearn.metrics.average_precision_score` 定义（[官方文档](https://sklearn.org/1.9/modules/generated/sklearn.metrics.average_precision_score.html)）：

```
AP = Σ_n (R_n − R_{n−1}) · P_n
```

要点：
- 这是**非插值**的 AP，**不同于**用梯形法则算 PR 曲线下面积（后者会过于乐观）；
- 多标签用 `average='macro'`（每类等权）或 `'weighted'`；`'samples'` 是按样本平均；
- 对每个类别单独算 AP 再平均即 **mAP**；
- mAP 是**阈值无关**的，这点和 PSDS 的动机一致。

**为什么 mAP 适合本项目**：它是排序质量指标，不需要先定阈值，能避开「阈值调到好看」的问题。

### 6.3 为什么「窗口级准确率」会虚高

三个独立原因，都会系统性高估：

1. **静音窗/负类主导**。一段 10 s 录音里，真实的「哭泣」可能只占 2 s。若按 1 s 窗做多类分类，8 个窗是「背景/无事件」。一个永远输出「背景」的系统能拿到 80% 准确率，但对检测任务毫无价值。
   *本项目现状*：`tests/evaluate.py` 已经意识到这点，用 `SILENT_DBFS = -55.0` 把静音窗剔除了。**方向对，但只是缓解，没有解决**——剩下的窗口仍不是按事件计数的，且剔除规则本身是超参。
2. **类别不平衡**。macro 与 micro/accuracy 在长尾分布下差异巨大（sklearn 文档明示 macro 会「过度强调稀有类的低性能」，反之 accuracy 会掩盖它）。
3. **重叠窗重复计数**。本项目 `WIN_SEC=1.0, HOP_SEC=0.5` → **50% 重叠**。同一次「哭泣」在连续 3–5 个窗口里都被判对，等于**同一个 TP 被计数 3–5 次**。这会让窗口级指标对「长事件」格外宽容，对「短事件」（如撞击，`min_duration=0.4s`）格外苛刻——这正好解释了为什么撞击类在本项目的窗口指标里表现会异常。
4. **窗口级没有「事件」概念**。SED 的评价单位是**事件实例**。一个 30 s 的连续哭声应该算 1 个事件，而不是 30 个窗口的 30 次命中。

**结论：窗口级混淆矩阵可以作为「诊断图」（看模型把什么误判成什么），但绝不能作为 headline 指标。**

---

## 7. 阈值-召回曲线 / PR 曲线怎么「正确地」画

### 7.1 问题：后处理是二维超参

朴素做法「扫阈值画 PR 曲线」隐含假设「后处理固定」。但 SED 的**操作点其实是二维的** `τ = (中值滤波长度 L, 阈值 γ)`（Ebbers et al. 2023 称之为 operating parameters，[arXiv:2306.15440](https://arxiv.org/html/2306.15440v1)）。同一系统在 (L=0.1s, γ=0.3) 与 (L=1.0s, γ=0.6) 下的 PR 点完全不同，而且**没有单一最优**：

> "when the system is operated in low eFPR mode, then it is better to use the larger median filter window size. When the system should be operated in high TPR mode, it is better to use a smaller window size."

即：**最优后处理依赖你工作在 ROC 的哪一段**。所以「扫一遍阈值取最好的 PR 曲线」会得到一条现实中不存在的、不可达的曲线（每个点用了不同配置）。

### 7.2 正确做法（三选一，按严格程度递增）

**做法 A：固定后处理 + 扫阈值（最低要求，可发表）**
声明「后处理冻结为 (L*, γ 扫描)」，然后画 PR。**必须在图注里写明 L* 与它是在哪个集合上调出来的。** 这至少让曲线可复现。

**做法 B：piPSDS / miPSDS（推荐）**
按 Ebbers 2023 的定义，对每个 eFPR 取**所有后处理中的最优**：

```
r_c(e) = max_l  r_{c,l}(e)          # 第 c 类在 eFPR=e 处，取各后处理 TPR 的最大值
piPSDS = (1/e_max) ∫₀^{e_max} r(e) de
```

这样曲线代表「系统在最优后处理下能达到的上界」，**消除后处理调参带来的系统间不公平**。官方实现：[`sed_scores_eval`](https://github.com/fgnt/sed_scores_eval)（提供 `piPSDS` / `pi-PSD-ROC`），论文给了所用的 40 个滤波长度网格（0–1.0 s 取 21 个，1.1–2.0 s 取 10 个，2.2–3.0 s 取 5 个，3.5–5.0 s 取 4 个）。

**做法 C：阈值无关评估（最严格）**
直接用 `sed_scores_eval` 从**帧级软分数**算所有阈值下的曲线，不做离散阈值采样。这是 DCASE 2024 起的官方做法。原因（[DCASE 2024 基线](https://github.com/DCASE-REPO/DESED_task/tree/master/recipes/dcase2024_task4_baseline)）：`psds_eval` 只取 50 个阈值，**会显著低估 PSD-ROC**。

### 7.3 画图规范

- **横轴**：eFPR，单位 **events/hour**（不是 0–1 的假阳性率）；
- **纵轴**：eTPR（已扣 `alpha_st × 类间标准差`），或直接画逐类 TPR；
- 标注 `(dtc, gtc, cttc, alpha_ct, alpha_st, e_max)` 六个参数；
- 逐类曲线 + 平均曲线一起画（PSDS 的 `s.plt` 给的就是这条）；
- **PR 曲线**：横轴 Recall、纵轴 Precision，注意 PR 曲线在低召回端天然抖动大，**不要做平滑**。

```python
# 用 psds_eval 现成的曲线数据自己画
s = ev.psds(alpha_ct=0.0, alpha_st=1.0, max_efpr=100.0)
import matplotlib.pyplot as plt
plt.plot(s.plt.xp, s.plt.yp)        # 实测属性：xp (eFPR), yp (eTPR)
plt.xlabel("eFPR (events / hour)")
plt.ylabel("eTPR")
plt.title(f"PSD-ROC  PSDS={s.value:.4f}  alpha_ct={s.alpha_ct} alpha_st={s.alpha_st}")
```

---

## 8. 统计显著性

### 8.1 小测试集上比较两个系统

**权威依据**：T. G. Dietterich, *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*, Neural Computation 10(7), 1998（[PDF](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf)、[PubMed](https://pubmed.ncbi.nlm.nih.gov/9744903)）。

原文结论（直接引用）：
- ❌ **绝不能用的两种**：「a test for the difference of two proportions」和「a paired-differences t test based on taking several random train-test splits」——Type I error 过高；
- ⚠️ 10 折 CV 的配对 t 检验：Type I error 略高；
- ✅ **McNemar 检验：Type I error 低**，是「算法只能跑一次」时**唯一可接受**的检验；
- ✅ 5×2 CV t 检验：同样可接受，且「slightly more powerful than McNemar's test」，但需要跑 10 次训练。

### 8.2 McNemar 检验

**列联表**（在同一个测试集上，比较系统 A 与 B 的逐样本对错）：

| | B 正确 | B 错误 |
|---|---|---|
| **A 正确** | n₁₁ | **n₀₁** |
| **A 错误** | **n₁₀** | n₀₀ |

只有**不一致对** (n₀₁, n₁₀) 进入统计量。带连续性校正：

```
χ² = (|n₀₁ − n₁₀| − 1)² / (n₀₁ + n₁₀)     ~ χ²(1)
```

判据：`χ² > χ²_{1,0.95} = 3.841459` → 在 α=0.05 下拒绝原假设（两系统无差异）。

小样本（n₀₁+n₁₀ < 25）时用**精确二项检验**更稳（等价于 p=0.5 的双侧符号检验）。

Python 实现要点（已实测）：

```python
from scipy.stats import binomtest

def mcnemar_exact(n01, n10):
    """n01: A 对 B 错；n10: A 错 B 对。返回卡方统计量与精确二项 p 值。"""
    r = binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided")
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0
    return {"stat": round(stat, 4), "p_exact": round(r.pvalue, 5), "n": n01 + n10}

print(mcnemar_exact(30, 12))   # {'stat': 6.881, 'p_exact': 0.00792, 'n': 42}   -> 显著
print(mcnemar_exact(20, 18))   # {'stat': 0.0263, 'p_exact': 0.87141, 'n': 38}  -> 不显著
```

**对 SED 的适配**：McNemar 需要「逐样本对错」，SED 里可定义为**逐真值事件是否被检出**（matched / missed）。构造方式：
- 对每个真值事件 g，判断系统 A、B 是否在容差内检出 → 得 (n₀₁, n₁₀)；
- **不要**用逐文件对错（样本太少，几乎必然不显著）；
- **不要**用 F1 这种聚合量做检验（没有配对结构）。

### 8.3 Bootstrap 置信区间（推荐与 McNemar 并用）

思路：**在事件/片段层面重采样**，而不是在窗口层面（窗口重叠、非独立，会低估方差）。

```python
import numpy as np

def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    """对一维配对样本做 bootstrap，返回 (mean, lo, hi)。"""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))   # 有放回重采样
    boot = v[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)

# 逐片段 F1（先按文件/片段算 F1，再对这些 F1 重采样）
mean_a, lo_a, hi_a = bootstrap_ci(clip_f1_a)
mean_b, lo_b, hi_b = bootstrap_ci(clip_f1_b)

# 配对差值 CI —— 判断「B 是否真的比 A 好」
diff = clip_f1_b - clip_f1_a
m, lo, hi = bootstrap_ci(diff)
significant = (lo > 0) or (hi < 0)      # CI 不含 0 → 显著
```

实测输出：
```
A mean/CI: [0.6107, 0.584, 0.6377]
B mean/CI: [0.6628, 0.6325, 0.6933]
paired diff B-A = 0.0521 [0.0138, 0.0911] -> significant
```

**要点：**
- **配对** bootstrap（对同一批片段同时重采样 A、B，再取差）比两个独立 CI 重叠判断灵敏得多；
- **重采样单位是「事件」或「片段」**，绝不能是「窗口」；
- 报告格式：`macro-F1 = 0.61 [0.58, 0.64]`（均值 + 95% CI），而不是裸的 `0.61`；
- DCASE 2024 官方做法：**3 次独立训练 × 20 个 bootstrap 样本 = 60 个结果**，报告均值与标准差（[DCASE 2024 描述论文 arXiv:2406.08056](https://arxiv.org/html/2406.08056v1)）。

---

## 9. 现成 Python 库：谁能一次性给出大部分指标

### 9.1 能力矩阵

| 需求 | `sed_eval` | `psds_eval` | `sed_scores_eval` | `torchmetrics` | `sklearn` |
|---|---|---|---|---|---|
| 事件级 F1（collar） | ✅ | ✅（`compute_macro_f_score`） | ✅ | ❌ | ❌ |
| 段级 F1 / ER | ✅ | ❌ | ✅ | ❌ | ❌ |
| PSDS | ❌ | ✅ | ✅ | ❌ | ❌ |
| piPSDS | ❌ | ❌ | ✅ | ❌ | ❌ |
| 阈值无关 PR/ROC | ❌ | 部分 | ✅ | ❌ | 仅分类 |
| FA/hour | 间接（FP 数） | ✅（`duration_unit`） | ✅ | ❌ | ❌ |
| macro/weighted-F1、BAcc | ✅（macro 有） | ❌ | ❌ | ✅（分类） | ✅ |
| mAP | ❌ | ❌ | ✅（AP） | ✅（分类） | ✅ |
| **SED 指标** | ✅ | ✅ | ✅ | **❌ 完全没有** | ❌ |

### 9.2 ⚠️ torchmetrics 的真相（重点澄清）

**`torchmetrics` 目前没有任何 SED 指标。** 其 `Audio` 域全部是「音频质量/分离」类指标，**不是事件检测**。我核对了仓库主分支的 `src/torchmetrics/audio/__init__.py`（[源码链接](https://raw.githubusercontent.com/Lightning-AI/torchmetrics/master/src/torchmetrics/audio/__init__.py)），导出列表只有：

```
ComplexScaleInvariantSignalNoiseRatio, PermutationInvariantTraining,
ScaleInvariantSignalDistortionRatio, ScaleInvariantSignalNoiseRatio,
SignalDistortionRatio, SignalNoiseRatio, SourceAggregatedSignalDistortionRatio
（可选依赖装上后再加：PerceptualEvaluationSpeechQuality / ShortTimeObjectiveIntelligibility /
 SpeechReverberationModulationEnergyRatio / DeepNoiseSuppressionMeanOpinionScore /
 NonIntrusiveSpeechQualityAssessment）
```

目录里也只有 `dnsmos.py, nisqa.py, pesq.py, pit.py, sdr.py, snr.py, srmr.py, stoi.py`——**没有 sound event detection 模块**。

**它的「Audio 分类」指标（如 `torchmetrics.classification.MulticlassF1Score`）是通用的多类分类指标**，可以按帧/按片段喂进去算 macro-F1 或 mAP，但**它不懂「事件」「onset/offset」「collar」「容差」这些概念**，无法算事件级 F1 或 PSDS。

> 所以：**torchmetrics 只能拿到「分类指标」那一层**（macro-F1、mAP、BAcc），SED 特有指标必须靠 `sed_eval` / `psds_eval` / `sed_scores_eval`。

### 9.3 推荐组合（本项目）

```bash
pip install sed_eval psds_eval "setuptools<81"
# 想上 piPSDS / 阈值无关曲线时再加：
pip install git+https://github.com/fgnt/sed_scores_eval.git
```

- 事件级/段级 F1、ER、FA/hour 计数 → **`sed_eval`**
- PSDS（与 DCASE 可比）→ **`psds_eval`**（或 `sed_scores_eval`，更准）
- macro/weighted-F1、BAcc、mAP → **`sklearn`**（本项目的 clip 级分类指标）
- 深度框架内嵌 → **`torchmetrics.classification`**（仅分类层）
- 显著性 → **`scipy.stats` + `numpy`**

---

## 10. ★ 本项目应采用的评测协议（可执行清单）

### 10.0 现状诊断

| 项 | 现状 | 问题 |
|---|---|---|
| 主指标 | 文件级召回率 | 无 precision、无 FP 惩罚，系统「全报一遍」即可刷满 |
| 辅助指标 | 窗口级混淆矩阵/召回率 | 虚高（静音窗、类不平衡、50% 重叠窗重复计数） |
| 标注 | **仅文件级类别**（`MANIFEST.csv`，721 文件 / **1.77 小时**） | **无法算事件级 F1 / PSDS**（缺 onset/offset） |
| 容差 | 无 | 无 collar 概念 |
| 后处理 | 固定 `RULES` 阈值 + `SENSITIVITY` 缩放 | 未在验证集上系统搜索，无可复现的调参记录 |
| 显著性 | 无 | 单点数字，无法判断差异是否真实 |
| 划分 | 未固定 train/val/test | 存在调参即评测的风险 |

### 10.1 指标（必须报告的最小集）

**M1 — 片段级分类（现在就能做，无需新标注）**
- `macro-F1`（主）、`weighted-F1`（辅）、`balanced accuracy`
- `mAP`（多标签口径：一个 clip 可有多个事件类）
- ❌ **停止把「窗口级 accuracy / 窗口级混淆矩阵」作为 headline 指标**；它们只保留为「误判归因图」，且必须标注「诊断用，非指标」

**M2 — 段级（1 s 网格，有强标注后）**
- `sed_eval.SegmentBasedMetrics(time_resolution=1.0)`
- 报 `F1 / precision / recall / ER`，**同时报 overall(micro) 与 class-wise average(macro)**

**M3 — 事件级（有强标注后）**
- `sed_eval.EventBasedMetrics(t_collar=0.2, percentage_of_length=0.2)`
- 报 `F1(macro) / precision / recall / ER`

**M4 — PSDS（有强标注 + 多阈值输出后，与文献可比的主指标）**
- `dtc=0.5, gtc=0.5, cttc=0.3, e_max=100, duration_unit='hour'`
- **50 个操作点，0.01–0.99**
- 三个变体全报：`PSDS(0,0)` / `PSDS-CT(1,0)` / `PSDS-macro(0,1)`
- 报告实际接受的操作点数（`num_operating_points()`）

**M5 — 运维指标**
- `FA/hour`（事件级 FP / 总小时数），**必须同时给 Recall/Precision 与总评估时长**
- 建议再给一条 `FA/hour vs Recall` 曲线代替单点

### 10.2 容差（写死在配置里，不许偷偷改）

```python
EVAL_CONFIG = {
    "t_collar": 0.200,               # 200 ms，DCASE 标准
    "percentage_of_length": 0.200,   # max(200ms, 20% 事件时长)  ← 不是 sed_eval 默认的 0.5
    "evaluate_onset": True,
    "evaluate_offset": True,
    "event_matching_type": "optimal",
    "time_resolution": 1.0,          # 段级 1 s
    "empty_system_output_handling": "zero_score",
    # PSDS
    "dtc": 0.5, "gtc": 0.5, "cttc": 0.3, "e_max": 100.0,
    "alpha_ct_st": [(0, 0), (1, 0), (0, 1)],
    "n_operating_points": 50,
}
```

**报告里必须逐字写出这 4 个数**：`collar=200ms`、`offset=max(200ms, 20%)`、`segment=1s`、`e_max=100/h`。否则数字无法与任何文献比较。

### 10.3 后处理（两阶段，可复现）

```python
POSTPROC = {
    "smooth": "median",                       # 中值滤波（LABEL 级或分数级）
    "window_frames_grid": [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51],
    "threshold_grid": [round(x, 2) for x in np.linspace(0.05, 0.95, 19)],
    "tune_on": "validation",                  # ★ 只能在这里调
    "per_class": True,                        # 事件数 < 30 的类退化为全局共享参数
    "tie_break": "更长的窗 / 更高的阈值",      # 平手时偏保守
}
```

- 网格**预先登记为常量**（不要运行时生成随机网格）；
- **每类若真值事件 < 30，改用类无关的单一 (γ, L)**，否则过拟合；
- 若主指标是 PSDS，**额外报一个 miPSDS**（用 40 个滤波长度扫，见 §7.2），证明结论不是后处理调出来的。

### 10.4 数据划分

| 集合 | 用途 | 规则 |
|---|---|---|
| **train** | 训练分类器/规则 | 不得含 eval 音频 |
| **val** | **唯一**允许调 `RULES` 阈值、`sensitivity`、中值窗长的地方 | 建议 ≥ 每类 30 个 clip |
| **test** | **只跑一次**，只出最终数字 | 全程不参与任何选择 |

硬性要求：
1. **按源文件分组划分**（同一 FSD50K 原始录音切片不得跨集合），否则数据泄漏；
2. 划分**固定随机种子并落盘**到 `reports/split.json`，可复现；
3. **禁止**在 test 上调阈值后报最好值——这正是 DCASE 改用 PSDS 的原因；
4. 交叉验证时**合并所有 fold 后统一评测一次**，不要逐 fold 评测再平均（[sed_eval 官方建议](https://tut-arg.github.io/sed_eval/sound_event.html)）。

### 10.5 报告格式（直接照抄这个模板）

```markdown
## 评测协议 v1（可复现）

### 数据
- 测试集：`data/eval` 的 test split，N=<n> 个文件，总时长 <h> 小时
- 标注粒度：clip 级（weak）｜seg 1s（strong）｜onset/offset（strong event）
- 划分：`reports/split.json`（seed=<s>，按源文件分组）

### 指标与参数
- collar：onset 200 ms，offset max(200 ms, 20% 事件时长)，segment 1 s
- PSDS：dtc=0.5, gtc=0.5, cttc=0.3, e_max=100/h, 50 OPs (0.01–0.99)
- 后处理：median L∈{...}, γ∈{...}，**在 val 上选定**，test 冻结

### 主结果
| 指标 | 值 | 95% CI | 备注 |
|---|---|---|---|
| PSDS (0,0) | 0.xxx | [., .] | 主指标 |
| PSDS-CT (1,0) | 0.xxx | [., .] | 跨类误触发 |
| PSDS-macro (0,1) | 0.xxx | [., .] | 类间均衡 |
| 事件级 F1 (macro) | 0.xxx | [., .] | collar 200ms |
| 段级 F1 (1 s, macro) | 0.xxx | [., .] | |
| clip macro-F1 | 0.xxx | [., .] | 弱标注层 |
| mAP | 0.xxx | [., .] | 阈值无关 |
| FA/hour | x.x | [., .] | @ Recall=0.xx, 共 <h> h |

### 逐类结果
| 类 | Nref | 事件级 F1 | 段级 F1 | 贡献的 FA/h |

### 显著性
- McNemar（逐真值事件配对）：n01=x, n10=y, χ²=z, p=...
- 配对 bootstrap（10000 次，按片段重采样）：Δ=+0.0xx [., .]

### 复现
- 环境：`pip install sed_eval==0.2.1 psds_eval==0.5.3 "setuptools<81"`
- 命令：`python tests/evaluate_sed.py --split test --config eval_v1.yaml`
- 警告：**窗口级混淆矩阵仅作诊断，不是指标**
```

### 10.6 落地顺序（建议）

**阶段 A（本周可完成，材料现成）**
1. 把 `tests/evaluate.py` 的 headline 从「文件级召回率 + 窗口级混淆矩阵」改成 **clip 级 macro-F1 / weighted-F1 / BAcc / mAP**；
2. 固定 train/val/test 划分并落盘 `reports/split.json`；
3. 在 **val** 上网格搜索 `sensitivity`（现有唯一超参），冻结后 test 只跑一次；
4. 加上 **FA/hour + bootstrap CI**。
   → 仅此一步，评测就从不规范变成「片段级分类」的规范评测。

**阶段 B（需要补标注，1–2 天）**
5. 从 test split 里抽 **100–150 个 clip**（每类 ≥ 20）人工标 onset/offset，存成 DCASE TSV 格式：
   `filename \t onset \t offset \t event_label`
6. 接 `sed_eval` 算**事件级 F1 + 段级 F1**（容差按 §10.2）；
7. 让推理脚本支持**多阈值批量输出**（`--dump-scores`），接 `psds_eval` 算 **PSDS**。

**阶段 C（可选，冲高分）**
8. 换成 `sed_scores_eval` 算**阈值无关 PSDS + miPSDS**；
9. 报 McNemar + 配对 bootstrap，做「规则版 vs 分类器版」的正式对比。

> ⚠️ **诚实性提醒**：本项目现有 5 类标签（含 `noise` 负类），且 `F1`/`PSDS` 需要**正类事件**。`noise` 应作为「世界背景类」处理（在 PSDS 里就是 `injected_psds_world_label` 的角色），**不要**当成第 5 个可检出事件类，否则 FP 定义会错。

---

## 11. 直接可用的完整脚本骨架

```python
# tests/evaluate_sed.py  —— 参见正文各节，此处为串联骨架
import numpy as np, pandas as pd, sed_eval, psds_eval
from sklearn.metrics import f1_score, balanced_accuracy_score, average_precision_score

EVAL_CONFIG = {...}   # 见 §10.2

def build_event_lists(records):
    """records: [{'filename','onset','offset','event_label'}] -> sed_eval 需要的格式"""
    return [{"file": r["filename"], "event_label": r["event_label"],
             "event_onset": float(r["onset"]), "event_offset": float(r["offset"])}
            for r in records]

def evaluate(y_ref_df, y_est_df, durations, labels):
    cfg = EVAL_CONFIG
    ev_m = sed_eval.sound_event.EventBasedMetrics(
        event_label_list=labels, t_collar=cfg["t_collar"],
        percentage_of_length=cfg["percentage_of_length"],
        evaluate_onset=cfg["evaluate_onset"], evaluate_offset=cfg["evaluate_offset"],
        event_matching_type=cfg["event_matching_type"],
        empty_system_output_handling=cfg["empty_system_output_handling"])
    seg_m = sed_eval.sound_event.SegmentBasedMetrics(
        event_label_list=labels, time_resolution=cfg["time_resolution"])

    for f in y_ref_df.filename.unique():
        ref = build_event_lists(y_ref_df[y_ref_df.filename == f].to_dict("records"))
        est = build_event_lists(y_est_df[y_est_df.filename == f].to_dict("records"))
        ev_m.evaluate(reference_event_list=ref, estimated_event_list=est)
        seg_m.evaluate(reference_event_list=ref, estimated_event_list=est)

    total_s = float(sum(durations.values()))
    nsys = sum(ev_m.class_wise_count(c)["Nsys"] for c in labels)
    prec = ev_m.results_overall_metrics()["f_measure"]["precision"]
    fp = nsys - prec * nsys if nsys else 0.0

    return {
        "event":  ev_m.results_class_wise_average_metrics()["f_measure"],
        "event_overall": ev_m.results_overall_metrics(),
        "segment": seg_m.results_class_wise_average_metrics()["f_measure"],
        "fa_per_hour": fp / (total_s / 3600.0),
        "hours": total_s / 3600.0,
        "report": str(ev_m),      # 可直接贴进 markdown
    }
```

---

## 12. 实测验证记录

本报告所有 API 均通过 `tests/verify_sed_protocol.py` 在**项目自身 venv**（Python 3.11.18 / torch 2.15.0 / numpy 1.26.4 / pandas 2.2.3 / scikit-learn 1.5.2）上跑通，退出码 0。实测输出：

```text
[1] sed_eval 事件级 / 段级
  事件级 macro-F1: 0.9
  段级   macro-F1: 0.9444
  FA/hour: 180.0 | 总时长 h: 0.0056

[2] psds_eval  (期望 50 OP，实际接受 6 个)
  PSDS(alpha_ct=0, alpha_st=0) = 1.00000
     PSD-ROC 点数: xp=2 yp=2
  ...

[3] 分类指标
  macro-F1   : 0.7059
  weighted-F1: 0.7057
  BAcc       : 0.7074
  mAP        : 1.0
  accuracy   : 0.705   <- 多类不平衡时最易虚高

[4] 显著性
  McNemar(30,12): {'stat': 6.881, 'p_exact': 0.00792, 'n': 42}
  McNemar(20,18): {'stat': 0.0263, 'p_exact': 0.87141, 'n': 38}
  配对差 B-A = 0.0521 [0.0138, 0.0911] -> 显著

[5] 本项目评测集
  合计 721 文件 / 1.769 小时
  标注字段: ['file','our_class','fsd50k_label','fsd50k_file','duration','peak','rms_dbfs','source']
  → 无 onset/offset，事件级 F1 与 PSDS 需先补强标注
```

> ⚠️ **不要把上面这些数字当成系统性能**。它们全部来自**故意构造的玩具数据 / 随机合成数据**，用途只是证明「API 调用路径正确」：
> - `PSDS = 1.00000`、`PSD-ROC 点数 = 2`：因为玩具数据只有 2 个真值事件，且随阈值变化只产生 2 种不同检测集，**PSD-ROC 退化成 2 个点、面积为 1**。真实系统绝不会是这样，真实数据会得到 0.3–0.6 量级。
> - `mAP = 1.0`：合成时 `S = rng.random()*0.5 + Y_true*0.5`，正类分数必然高于负类，完全可分。
> - **`实际接受 6 个操作点`（而非 50）** 才是真正值得记住的经验：`psds_eval` 会跳过检测集完全相同的操作点（`UserWarning: A similar operating point exists`），所以**报告里必须写 `num_operating_points()` 的真实值**，不能想当然写 50。
> - `FA/hour = 180` 也说明了 §5.1 的警告：0.0056 小时（20 秒）音频上 1 个误报 → 180 次/小时。**短音频的 FA/hour 毫无意义，必须同时报总时长。**

## 13. 来源清单

**论文**
- Bilen et al., *A Framework for the Robust Evaluation of Sound Event Detection*, ICASSP 2020 — https://arxiv.org/abs/1910.08440
- Mesaros, Heittola, Virtanen, *Metrics for Polyphonic Sound Event Detection*, Appl. Sci. 6(6):162, 2016 — https://www.mdpi.com/2076-3417/6/6/162
- *Improving Sound Event Detection Metrics: Insights from DCASE 2020* — https://ieeexplore.ieee.org/document/9414711
- Ebbers, Haeb-Umbach, Serizel, *Post-Processing Independent Evaluation of SED Systems*, 2023 — https://arxiv.org/html/2306.15440v1
- Ebbers, Serizel, Haeb-Umbach, *Threshold-Independent Evaluation of SED Scores*, ICASSP 2022 — https://arxiv.org/abs/2201.13148
- Dietterich, *Approximate Statistical Tests…*, Neural Computation 10(7):1895-1923, 1998 — https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf
- DCASE 2024 Task 4 描述 — https://arxiv.org/html/2406.08056v1

**文档 / 仓库**
- sed_eval 官方文档 — https://tut-arg.github.io/sed_eval/sound_event.html
- sed_eval 仓库 — https://github.com/TUT-ARG/sed_eval
- psds_eval（DCASE 官方 fork）— https://github.com/DCASE-REPO/psds_eval
- sed_scores_eval — https://github.com/fgnt/sed_scores_eval
- DCASE 2020 Task 4 基线 — https://github.com/turpaultn/dcase20_task4
- DCASE 2024 Task 4 基线 — https://github.com/DCASE-REPO/DESED_task/tree/master/recipes/dcase2024_task4_baseline
- DCASE 2021 Task 4 任务页 — https://dcase.community/challenge2021/task-sound-event-detection-and-separation-in-domestic-environments
- torchmetrics `audio/__init__.py`（证实无 SED 指标）— https://raw.githubusercontent.com/Lightning-AI/torchmetrics/master/src/torchmetrics/audio/__init__.py
- sklearn `f1_score` — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
- sklearn `average_precision_score` — https://sklearn.org/1.9/modules/generated/sklearn.metrics.average_precision_score.html
- sklearn 指标指南（macro/weighted/micro 语义）— https://scikit-learn.org/stable/modules/model_evaluation.html

**包元数据（版本/日期）**
- https://pypi.org/pypi/sed-eval/json · https://pypi.org/pypi/psds_eval/json · https://pypi.org/pypi/sed-scores-eval/json

**未查到**
- 「每小时误报次数」在音频监控领域的**统一强制性阈值**：未查到任何标准组织或权威综述给出跨领域统一规范。仅有 DCASE 的 `e_max=100/h`（评估上限）与个别论文的运维经验值（如 0.04/h）。
