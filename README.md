# audio-sense · 基于环境音频的智能情绪识别系统

> 给机器装上"耳朵 + 常识"：听出环境里 **有人在哭 / 有人在吵 / 有东西掉了 / 机器不对劲**，并实时报警。
> 不是"语音识别说了什么字"，而是"环境智能感知发生了什么"。

---

## 当前状态（v2，如实说明）

| 模块 | 状态 | 实测依据 |
|---|---|---|
| 阶段 0 录音 | ✅ 可用 | `_tools/record.py` |
| 阶段 1 特征与切片 | ✅ 可用 | `_tools/features.py`、`_tools/slice_windows.py` |
| 阶段 2 事件识别 | ✅ **已换骨干为 CED-Base** | 场景级 mAP **0.937**（原 PANNs 0.828） |
| 阶段 3 时间轴判定 | ✅ 可用 | 事件级 F1 **0.337**（见下方"诚实的局限"） |
| 阶段 3.5 迁移学习探针 | ✅ 已训练 | 留出集准确率 **88.6%**（3 类） |
| 阶段 4 实时 + 网页 | ✅ 可用 | 冒烟测试通过（切换音源/事件推送/片段回放） |
| 阶段 5 评测 | ✅ **已升级到 DCASE 口径** | 事件级 F1 / 段级 F1 / 每小时误报 |

### 诚实的局限（答辩必须主动讲）

1. **事件级 F1 只有 0.337**，不是"效果好"。但我用 oracle 诊断定位了瓶颈：
   给定完美边界时 F1 能到 **0.866**，说明**模型分得清事件，是 1 秒窗的边界误差
   （±500ms）吃掉了分数，而评测容差只有 200ms**。详细分析与下一步方案见
   [改进实验记录](docs/改进实验记录.md) §4。
2. **哭泣与争吵没有可用训练数据**。DCASE 官方的 DESED 只有 10 类，
   **不含婴儿哭声、不含争吵**。目前这两类仍走 v1 的弱路径（AudioSet 标签映射），
   探针只能训练 3 类（撞击 / 机器异响 / 无事件）。详见 §6。
3. **争吵是 proxy 任务**。调研了 AMI、DIHARD、AISHELL-4、AliMeeting、CHiME-6、
   IEMOCAP 等十余个数据集，**没有任何公开数据集把 "quarrel" 作为声学事件标注**。

> 与其报一个"窗口级 90% 准确率"的虚高数字，不如把瓶颈量化清楚。
> 这是本项目 v2 相对 v1 最重要的改进。

### 更多文档

- [自定义新类注册-实验记录](docs/自定义新类注册-实验记录.md) —— 少样本注册方案 A 的原理与实测
- [工作量清单与实验记录](docs/工作量清单与实验记录.md)
- [项目制作全过程](docs/项目制作全过程.md)
- [答辩速成-讲人话版](docs/答辩速成-讲人话版.md)
- `docs/2.详细设计与实现文档_环境音频智能情绪识别系统.docx`

---

## 五分钟跑通（从零到能演示）

```powershell
# 1) 环境（用 uv 最快，会自动装 Python 3.11）
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
#    没有 uv 的话：py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt

# 2) 拉数据与权重（都带断点续传 + 完整性校验，可重复执行）
python _tools\fetch_models.py            # CED-Base（默认骨干，343MB）
python _tools\fetch_desed.py             # DESED 公开评测集（692 clip，含强标签）
#    要做对照实验再补：python _tools\fetch_models.py --panns  # PANNs（原方案，327MB）

# 3) 自检（12 项，应全绿）
python tests\regression.py

# 4) 训练探针（约 8 分钟）
python _tools\train_classifier.py --extract --desed --backbone ced
python _tools\train_classifier.py --train   --desed --backbone ced

# 5) 起服务并演示
python src\server.py                     # 浏览器打开 http://127.0.0.1:8000
python _tools\smoke_server.py --port 8000  # 无浏览器时用它验证
```

**没录素材也能演示**：`/api/sources` 会同时扫描 `data/raw`（自录）与
`data/eval_desed/wav`（692 个公开评测 clip），页面下拉框直接有货。

---

## v2 相对 v1 改了什么

### 1. 骨干：PANNs CNN14 → **CED-Base**

| | PANNs CNN14 | **CED-Base** |
|---|---|---|
| AudioSet mAP | 0.431 | **0.500** |
| 嵌入维度 | 2048 | **768** |
| 场景级 mAP（DESED 10 类） | 0.828 | **0.937** |
| 窗口级 macro-F1 | 0.770 | **0.819** |
| CPU 单窗推理 | ~100ms | **~60ms** |

- 5 次独立分组划分中 **CED 5/5 胜出**，最差一次（0.925）仍高于 PANNs 最好一次（0.844）
- McNemar 检验 **p = 0.0003**
- CED 在**全部 10 个类别**上 AP 都更高（+0.13 ~ +0.28）
- PANNs 保留为 `--backbone panns`，用于对照实验

### 2. 评测：文件级召回 → **DCASE 事件级指标**

v1 用"文件级召回率 + 窗口级混淆矩阵"，后者因为 1s 窗 / 0.5s 步长会把同一事件数 3~5 次，天然虚高。

v2 用 `sed_eval` 算事件级 F1，参数照 DCASE 官方口径（onset 容差 200ms、
offset 容差 max(200ms, 20%×时长)），并新增 **每小时误报次数**。

### 3. 工程可复现性

| v1 问题 | v2 修法 |
|---|---|
| 素材全被 gitignore，克隆后无法演示 | `_tools/fetch_desed.py` 一条命令拉 692 clip |
| 权重靠手工 curl 且**无校验**（实测截断也不报错） | `_tools/fetch_models.py` 断点续传 + 魔数校验 |
| `scikit-learn` 漏在 requirements 外 | 已补 |
| 探针加载失败**静默降级**到规则版，用户不知道 | `info["backend"]` 显式暴露 `clf`/`fusion`/`dsp` |
| 换骨干后 AudioSet 标签名不匹配，整类证据静默消失 | 映射表支持 `"全名|精简名"` 别名 |
| CED 分类头静默丢失，`tag()` 返回嵌入而非概率 | 显式复原 `outputlayer` 并用回归测试守住 |
| `--device` 死参数、`python-multipart` 无用依赖 | 已修 / 已删 |

---

## 目录结构

```
audio-sense/
├─ data/
│  ├─ raw/               # 自录素材（cry_01.wav …，文件名前缀=类别）
│  ├─ eval_desed/        # DESED 公开评测集（fetch_desed.py 生成）
│  └─ processed/         # 滑窗切片 + index.csv
├─ models/
│  ├─ ced-base/          # CED-Base 权重（默认骨干）
│  ├─ Cnn14_mAP=0.431.pth# PANNs 权重（对照用，可选）
│  ├─ probe_ced.pkl      # CED 嵌入上训练的探针
│  └─ probe_panns.pkl    # PANNs 嵌入上训练的探针
├─ src/
│  ├─ config.py          # 全局参数 + 骨干选择 + AudioSet 映射
│  ├─ backbones.py       # 【新】骨干抽象层（CED / PANNs 可切换）
│  ├─ infer.py           # 【阶段2】识别（探针 / 双路融合 / 降级）
│  ├─ pipeline.py        # 【阶段3】时序判定 → events.json
│  ├─ stream.py          # 【阶段4】实时流
│  └─ server.py          # 【阶段4】FastAPI + WebSocket
├─ static/index.html     # 【阶段4】单页网页
├─ tests/
│  ├─ eval_events.py     # 【新】事件级 F1（DCASE 口径）
│  ├─ oracle_ceiling.py  # 【新】瓶颈诊断（oracle 上限）
│  ├─ window_study.py    # 【新】窗长实验
│  ├─ fine_grained.py    # 【新】细粒度实验（失败记录）
│  ├─ two_stage.py       # 【新】两阶段实验
│  ├─ regression.py      # 【新】交付前回归测试（12 项）
│  └─ evaluate.py        # v1 的文件级评测（保留对照）
├─ _tools/
│  ├─ check_env.py       # 环境自检
│  ├─ record.py          # 【阶段0】录音
│  ├─ features.py        # 【阶段1】波形/梅尔谱/统计量
│  ├─ slice_windows.py   # 【阶段1】滑窗切片
│  ├─ frame_detect.py    # 25Hz 帧级检测（实验路径）
│  ├─ fetch.py           # 【新】通用断点续传下载器
│  ├─ fetch_models.py    # 【新】一键下载+校验权重
│  ├─ fetch_desed.py     # 【新】下载+解包 DESED
│  ├─ compare_backbones.py # 【新】骨干对比
│  ├─ eval_clip.py       # 【新】场景级多标签评测（含 bootstrap CI）
│  ├─ robustness.py      # 【新】5 次划分稳健性
│  ├─ train_classifier.py# 【阶段3.5】探针训练
│  ├─ smoke_server.py    # 【新】服务端冒烟测试
│  └─ …                  # 标定/合成音频/评测集构建等工具
├─ docs/
│  ├─ 改进实验记录.md     # 【新】全部实验的实测数据与结论
│  ├─ SED评测口径调研.md  # 【新】评测方法论调研
│  ├─ 模型与数据调研.md   # 【新】SOTA 模型与数据集调研
│  ├─ 素材采集指南.md
│  └─ 项目分步计划.md
└─ requirements.txt
```

---

## 各阶段怎么用

### 阶段 0/1：录音、特征与切片

```powershell
python _tools\record.py list                      # 看麦克风编号
python _tools\record.py run cry 1 8                # 录 8 秒"哭泣"
python _tools\record.py run quarrel 1 12           # 争吵要两个人录
python _tools\features.py data\raw\cry_01.wav      # 出波形+梅尔谱图
python _tools\features.py --grid impact data\raw\impact_*.wav
python _tools\slice_windows.py                     # 切片 + index.csv
```

### 阶段 2：单文件识别

```powershell
python src\infer.py data\eval_desed\wav\1Ro0FgMWTUE_120_130.wav
python src\infer.py data\raw\cry_01.wav --top5          # 附 AudioSet Top-5
python src\infer.py --check-map                          # 检查标签映射
python src\infer.py x.wav --backbone panns               # 用旧骨干对照
python src\infer.py x.wav --fallback-only                # 无模型降级路径
```

输出会标出实际走的是哪条通路：

```
=== x.wav ===  [clf]        ← clf=探针 / fusion=双路融合 / dsp=纯信号处理
```

### 阶段 3：事件时间线

```powershell
python src\pipeline.py data\eval_desed\wav --json reports\events.json
python src\pipeline.py data\raw\cry_01.wav --save-clips
python src\pipeline.py data\raw --sensitivity 1.5
```

### 阶段 4：网页实时监测

```powershell
python src\server.py                              # 麦克风
python src\server.py --replay 1Ro0FgMWTUE_120_130.wav --loop   # 回放
python src\server.py --port 8010 --backbone panns
```

浏览器打开 `http://127.0.0.1:8000`。

**页面设计成一台"纸带记录仪"**，因为监测的本质就是时间轴上的连续记录：

- **主视觉**：一条实时滚动的纸带 —— 上方是声压曲线（量程按当前数据自适应，
  左下角标出实际显示范围；会话刚开始时左侧用淡斜纹表示时间尚未走到），
  下方四条通道是四类事件的触发带，得分越过判决阈值就填成该类颜色
- **事件刻线**：每报一个事件，在带子上打一道竖线加小三角
- **得分表**：竖线是判决阈值，越过即高亮；标题旁实时显示"最活跃：机器异响 0.66"，
  避免看到一排 `0.00` 时误以为程序坏了
- **事件记录**：按时间倒序，含得分 / 持续 / 告警等级，点「回放」听对应片段
- 顶部右侧显示识别通路（`探针` / `融合` / `纯规则`），对应后端 `info["backend"]`，
  杜绝 v1 那种"静默降级"看不见的问题
- 移动端（≤620px）单列重排且不丢字段；尊重 `prefers-reduced-motion`；键盘可达
  （`Tab` 焦点环、按钮用 `aria-pressed` 表达选中态）

界面预览：[桌面](docs/界面预览-桌面.png) · [移动端](docs/界面预览-移动端.png)

| 接口 | 作用 |
|---|---|
| `GET /` | 网页 |
| `GET /api/status` | 当前音源、事件数、判定参数（前端用它画阈值刻度） |
| `GET /api/sources` | 可回放素材（自录 `data/raw` + DESED + ESC-50 + 上传 `data/uploads`） |
| `POST /api/switch` | 切换音源 `{"mode":"mic"}` / `{"mode":"replay","file":"...","loop":true}` |
| `POST /api/upload` | 上传录音（file + 可选 label）→ 保存到 `data/uploads` 并离线识别 |
| `GET /api/uploads` | 最近上传记录 |
| `GET /api/custom` | 自定义新类列表 |
| `POST /api/custom/add` | 上传一段干净录音注册新类（少样本：嵌入质心 + 余弦相似度） |
| `POST /api/custom/remove` | 删除自定义新类 |
| `GET /api/events` | 历史事件 |
| `GET /audio/{id}` | 事件音频片段 |
| `WS /ws` | 实时推送 `frame`（20 帧/秒）与 `event` |

无浏览器环境可用 `python _tools\smoke_server.py --port 8000` 验证 REST 与事件产生。

**上传录音与自定义新类（少样本注册）**：网页底部可上传一段录音直接识别；也可以上传一段 ≥2 秒的干净录音并起名，把它注册为一个新事件类别（`src/custom_classes.py`，嵌入质心 + 相对判断，无需重训模型）。
命令行等价：`python src\custom_classes.py add 敲锣 data\raw\xxx.wav`。
方案原理与实测见 [自定义新类注册-实验记录](docs/自定义新类注册-实验记录.md)。

**告警策略引擎（`src/policy.py` + `config/rules.json`）**：
- 持续型事件走显式状态机 `IDLE → CANDIDATE → ACTIVE → COOLDOWN`
- N-of-M 投票（默认最近 6 窗至少 4 窗命中）+ 最短持续时间才确认，单窗尖峰只进候选
- 滞回阈值（进入 `threshold` / 退出 `exit_threshold`）+ 连续 miss 才结束
- 同组类别（machine/water）互斥仲裁：已确认者占位，挑战者需连续多窗明显更高才切换
- 物理门控：响度、谐波性、谱平坦度、瞬态比、谱通量（阈值全部外置 `config/rules.json`，支持热加载）
- 界面只点亮"已确认"状态，避免底噪尖峰导致得分条横跳

**环境自校准（`src/calibration.py`）**：网页「学习当前环境」录 8 秒底噪（或指定音频文件），提取 16 个对数频带分布与环境电平画像，存到 `data/profiles/`；实时检测时与底噪画像做余弦相似度，像底噪的窗压制 machine/water 得分，并抬高各类 `min_rms_db` 自适应门限。
接口：`GET /api/calibration`、`POST /api/calibrate`、`POST /api/calibration/activate`、`POST /api/calibration/delete`、`GET /api/rules`、`POST /api/rules/reload`。

**SQLite 事件库与告警聚合（`src/storage.py`）**：
- `data/audiosense.db`：`sessions` / `events` / `incidents` 三张表，带类型、时间、会话索引；首次使用自动迁移旧 `events_archive.jsonl`
- **事件聚合**：同类型、同会话、间隔 ≤ 30 秒的事件合并为一次 `incident`（次数、总时长、峰值得分、起止时间），用于折叠告警风暴
- 网页「事件查询与告警聚合」面板支持按类型/等级/时间筛选、分页明细、聚合列表、一键导出 CSV
- 接口：`GET /api/events/query`（分页筛选）、`GET /api/incidents`、`GET /api/export/events.csv`；原有 `/api/stats`、`/api/timeline`、`/api/history` 保持兼容但底层已切到 SQLite

### 阶段 5：评测

```powershell
# 事件级 F1 / 段级 F1 / FA每小时（DCASE 口径，推荐）
python tests\eval_events.py --backbone ced --sweep

# 瓶颈诊断：模型能力 vs 边界误差（答辩用）
python tests\oracle_ceiling.py --backbone ced

# 骨干对比
python _tools\eval_clip.py --repeats 300
python _tools\robustness.py

# 窗长实验
python tests\window_study.py --backbone ced --limit 120

# v1 的文件级评测（保留作对照）
python tests\evaluate.py --dir data\eval_desed
```

---

## 设计上的关键决定（写报告可直接用）

1. **不从零训练**：用 AudioSet 预训练骨干当"耳朵"，只做**事件映射 + 时序判定**。
2. **"情绪"用事件代理**：哭声→痛苦/求助，争吵→冲突升级，撞击→意外，机器异响→设备异常。
   这是本项目对"情绪识别"的工程化定义，报告里要写清这个假设。
3. **统一 16kHz 单声道**：所有骨干兼容，省算力。CED 原生吃 16kHz；
   PANNs 要 32kHz，每次推理多一次重采样（也是它更慢的原因之一）。
4. **双路融合 + 模型"不表态"**：模型概率 < 0.05 视为不表态，直接采信信号处理规则。
   撞击是瞬态，1 秒窗里模型概率常低于 0.01，而帧能量突增极可靠。
5. **撞击必须逐峰检测**，不能按"连续命中"合并 —— 否则拍 18 下手只报 1 个事件。
6. **必须录负样本**（`noise_*`）：键盘、空调、正常说话。不录的话演示时满屏误报。

---

## 常见报错排查

| 现象 | 原因 / 解决 |
|---|---|
| `OSError: [Errno -9996] Invalid input device` | `python _tools\record.py list` 查设备号，加 `--device N` |
| `ModuleNotFoundError: No module named 'librosa'` | 忘了激活虚拟环境 |
| 录音全是静音 | Windows 设置 → 隐私和安全性 → 麦克风 → 允许桌面应用访问 |
| `torch.load` 报 `unexpected EOF` | 权重下载被截断。跑 `python _tools\fetch_models.py` 会自动续传 |
| `ImportError: cannot import name 'MODEL_SR'` | 用了旧的 `config.py`，拉最新代码 |
| `sed_eval` 报 `pkg_resources` 弃用警告 | 正常，`setuptools<81` 已钉住 |
| 图里中文变方块 | 系统缺微软雅黑；改 `_tools/features.py` 里的 `plt.rcParams` |
| 网页下拉框是空的 | 没数据。跑 `python _tools\fetch_desed.py` |
| 探针没生效（输出 `[fusion]` / `[dsp]`） | 先跑 `_tools\train_classifier.py --train --desed --backbone ced` |

---

## 参考

- CED: Consistent Ensemble Distillation for Audio Tagging, ICASSP 2024 — [arXiv:2308.11957](https://arxiv.org/abs/2308.11957)
- PANNs: Large-Scale Pretrained Audio Neural Networks, TASLP 2020 — [arXiv:1912.10211](https://arxiv.org/abs/1912.10211)
- PSDS: A Framework for the Robust Evaluation of Sound Event Detection, ICASSP 2020 — [arXiv:1910.08440](https://arxiv.org/abs/1910.08440)
- DESED — [Inria 项目页](https://project.inria.fr/desed/)
- DCASE 2024 Task 4 baseline — [DESED_task](https://github.com/DCASE-REPO/DESED_task)
- sed_eval — [TUT-ARG/sed_eval](https://github.com/TUT-ARG/sed_eval)
