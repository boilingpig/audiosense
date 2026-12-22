# audio-sense · 基于环境音频的智能情绪识别系统

> 给机器装上"耳朵 + 常识"：听出环境里 **有人在哭 / 有人在吵 / 有东西掉了 / 机器不对劲**，并实时报警。
> 不是"语音识别说了什么字"，而是"环境智能感知发生了什么"。

**当前进度：全部七个阶段完成**（0 采集 / 1 特征 / 2 识别 / 3 判定 / 3.5 迁移学习 / 4 网页实时 / 5 评测）。

| 里程碑 | 状态 | 关键数字 |
|---|---|---|
| 实时网页（可切麦克风/回放） | ✅ | 20 帧/秒推送，事件可点击回放 |
| 迁移学习分类器 | ✅ | 留出集 **77.3%**，文件级召回 53% → **87%** |
| 评测报告 | ✅ | `reports/evaluation_holdout_clf.md`、`reports/classifier.md` |
| 文档1《需求分析与概要设计》 | ⚠️ 待重建 | 模板1 被移走，恢复后可一键重建 |
| 文档2《详细设计与实现》 | ✅ | `docs/2.详细设计与实现文档_….docx`（22 页，513KB） |

## 文档

- `docs/2.详细设计与实现文档_环境音频智能情绪识别系统.docx` —— 22 页，11 章，
  由 `python _tools\build_doc2.py` 从模板2 生成（改 `_tools\doc2_content.py` 后重跑即可）
- 文档1 的正文全文在 `_tools\doc1_content.py`，把模板1 放回桌面后运行
  `python _tools\build_doc1.py` 即可重建


## 模型权重准备（阶段2 必需，约 312MB）

`panns_inference` 官方下载用 `wget`（Windows 没有），且官方 Zenodo 源国内常超时，所以本项目改为**手动下载到项目内**：

```powershell
# 国内镜像（实测 2MB/s，约 2~3 分钟）
Invoke-WebRequest -Uri "https://hf-mirror.com/thelou1s/panns-inference/resolve/main/Cnn14_mAP%3D0.431.pth" `
  -OutFile "models\Cnn14_mAP=0.431.pth"

# 标签表：panns_inference 在 import 时会找 ~/panns_data/class_labels_indices.csv
New-Item -ItemType Directory -Path "$env:USERPROFILE\panns_data" -Force | Out-Null
Invoke-WebRequest -Uri "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv" `
  -OutFile "$env:USERPROFILE\panns_data\class_labels_indices.csv"
```

自检（会打印 AudioSet 527 类里哪些标签名对不上）：

```powershell
python src\infer.py --check-map
```


## 零素材也能先自测（30 秒）

还没录素材？用合成音频验证整条链路：

```powershell
.\.venv\Scripts\Activate.ps1
python _tools\make_test_audio.py                       # 生成 5 类合成音频
python src\pipeline.py data\_selftest --fallback-only   # 跑事件判定
```

预期输出（每类各 1 个事件，噪声 0 个）：

```
=== cry_99.wav ===      [i]   0.00s ~ 3.00s  哭泣（提示，得分 1.0）
=== impact_99.wav ===   [!!!] 0.00s ~ 0.40s  撞击/掉落（紧急，得分 1.0）
=== machine_99.wav ===  [!]   0.00s ~ 3.00s  机器异响（警告，得分 0.969）
=== noise_99.wav ===    检测到 0 个事件
=== quarrel_99.wav ===  [!]   0.00s ~ 3.00s  争吵（警告，得分 0.59）
```


---

## 一、5 分钟跑通（复制粘贴）

```powershell
cd D:\audio-sense

# 0. 注意：本项目已从 C 盘迁到 D 盘（C 盘只剩几 GB），虚拟环境是一起搬过来的，
#    如果你删了 .venv 需要重建，就执行下面 1、2 两步。
# 1. 建虚拟环境（Python 3.10~3.12，3.13 有库装不上）
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 装依赖（版本已固定；国内加镜像，否则 pip 依赖回溯会非常慢）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 自检：缺什么它会告诉你
python src/check_env.py

# 4. 看麦克风编号
python src/record.py list

# 5. 开录（类别 序号 秒数）
python src/record.py run cry 1 8
python src/record.py run impact 1 6

# 6. 出图 + 出数据清单
python src/features.py data/raw/cry_01.wav
python src/features.py --grid impact data/raw/impact_*.wav
python src/slice_windows.py
```

出图在 `reports/figs/`，切片和数据清单在 `data/processed/`。

> 如果 PowerShell 提示"禁止运行脚本"，执行一次：
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

---

## 二、目录结构

```
audio-sense/
├─ data/
│  ├─ raw/            # 原始录音：cry_01.wav、impact_02.wav …（文件名前缀=类别）
│  └─ processed/      # 切片结果 + index.csv 清单
├─ models/            # 阶段2 预训练权重、阶段3 异常检测模型
├─ notebooks/         # 探索性分析（随意）
├─ reports/figs/      # 报告用的图片都在这
├─ src/
│  ├─ config.py         # 全局参数：采样率、窗口、类别、AudioSet 映射表
│  ├─ check_env.py      # 环境自检
│  ├─ record.py         # 【阶段0】录音（带实时电平条）
│  ├─ features.py       # 【阶段1】波形/梅尔谱/统计量出图
│  ├─ slice_windows.py  # 【阶段1】滑窗切片 + index.csv
│  ├─ infer.py          # 【阶段2】事件识别：预训练模型 + 信号处理降级双路
│  ├─ pipeline.py       # 【阶段3】滑窗推理 + 时序判定 + 互斥抑制 → events.json
│  ├─ stream.py         # 【阶段4】实时音频流（麦克风/文件回放）+ 在线检测
│  └─ server.py         # 【阶段4】FastAPI + WebSocket 服务
├─ static/index.html    # 【阶段4】网页：电平条 + 四类得分 + 事件时间线 + 回放
└─ tests/               # 评测脚本（evaluate.py：混淆矩阵/召回率/误报）
```

---

## 阶段 2 / 3 怎么用

```powershell
# 阶段2：单个文件识别，打印四类得分与判定来源
python src\infer.py data\raw\cry_01.wav
python src\infer.py data\raw\cry_01.wav --top5     # 附带模型 AudioSet Top-5 原始标签

# 阶段3：整段音频 → 事件时间线
python src\pipeline.py data\raw\cry_01.wav
python src\pipeline.py data\raw --save-clips       # 同时切出事件音频片段
python src\pipeline.py data\raw --sensitivity 1.5  # 灵敏度实验（阈值放宽）

# 没网/没装模型时的降级路径（纯信号处理规则）
python src\pipeline.py data\raw\cry_01.wav --fallback-only
```

**双路融合设计**（本项目的一个技术点）：

| 事件 | 主判定 | 原因 |
|---|---|---|
| 哭泣 | 预训练模型为主（信号处理 ×0.7 保底） | 语义特征强，但需真实录音才能发挥 |
| 争吵 | 预训练模型为主（信号处理 ×0.7 保底） | 需结合响度、谱通量、过零率综合判 |
| 撞击/掉落 | **信号处理为主（逐峰检测）** | 瞬态事件在 1 秒窗里模型概率常低于 0.01，帧能量突增反而极可靠；且必须逐峰检测，不能按"持续时间"判定 |
| 机器异响 | 两者相当（信号处理 ×0.9 保底） | 谐波性 + 低频占比可解释性强 |

规则：模型概率 < 0.05 视为"模型不表态"，直接采用信号处理判定；否则取两者加权最大。

**撞击/掉落的三个实测判据**（阈值不是拍的，是 `python _tools\calibrate_impact.py <音频>` 标定出来的）：

| 判据 | 含义 | 实测分界 |
|---|---|---|
| 瞬态比 | 最响帧 / 中位帧 | 真实拍手 71~471，持续哭喊 1.6~44.8 → 以 **40** 为界 |
| 峰后衰减 | 峰值后 100~200ms 能量 / 峰值能量 | 拍手 0.002~0.019，人声起音 0.28~0.70 → 以 **0.15** 为界 |
| 峰值绝对响度 | 最响帧的 dBFS | 低于 **-50 dBFS** 不算撞击（否则安静房间里的呼吸声会误报） |

为什么需要前两条：房间安静时中位数响度接近 0，任何声音的"瞬态比"都会爆表——
实测一段真实哭声在没有这两条时，被额外误报出 **7 次撞击**。

⚠️ **重要限制**：合成音频（`data/_selftest`）只能验证代码链路，**不能验证模型效果**——
我合成的"哭声"在模型眼里是 `Music 0.79 / Theremin`，因为合成音本质是乐音。
模型效果必须用**真人真物录音**验证，这正是下一步要做的事。

## 评测（阶段 5 核心）

```powershell
python tests\evaluate.py                      # 评测 data/raw 全部素材
python tests\evaluate.py --sensitivity 1.3    # 灵敏度实验（做阈值-召回率曲线用）
python tests\evaluate.py --fallback-only      # 只评测信号处理降级路径（对比用）
```

输出：终端评测表 + `reports/evaluation.md`（报告直接引用）+ `reports/evaluation.json`（详细数据）。

**当前成绩（143 个留出文件，从未参与训练）—— 规则版 vs 训练版对照**：

| 类别 | 规则版（文件级 / 窗口级） | **训练版（文件级 / 窗口级）** |
|---|---|---|
| 哭泣 | 74% / 51% | **89% / 70%** |
| 争吵 | 43% / 53% | **86% / 73%** |
| 撞击/掉落 | 74% / 67% | **97% / 92%** |
| 机器异响 | 34% / 44% | **76% / 87%** |
| 噪声误报 | 6 条 | 8 条 |
| **四类合计（文件级）** | **53%** | **87%** |

复现命令（同一批文件、同一份数据）：

```powershell
python tests\evaluate.py --dir data\eval_holdout --out holdout_rules --no-clf   # 规则版
python tests\evaluate.py --dir data\eval_holdout --out holdout_clf              # 训练版
```

**训练版**（阶段 3.5，迁移学习）：
- 特征：PANNs CNN14 的 2048 维嵌入（按 1 秒窗提取，与推理粒度一致）
- 分类器：标准化 + 多项逻辑回归（`class_weight=balanced`），5 类含 `none`
- 训练：11,649 个窗口（来自 721 段公开音频的 80%）
- **留出集准确率 77.3%**（143 个文件从未参与训练）；分组 5 折交叉验证 76.7%
- 训练脚本：`python _tools\train_classifier.py --extract` → `python _tools\train_classifier.py`
- 结果报告：`reports/classifier.md`、`reports/evaluation_holdout_clf.md`

⚠️ **方法和坑（答辩很可能问）**：
1. 如果用训练过的数据评测，会得到接近 **100%** 的假象——这是数据泄漏，本项目所有成绩均来自留出集。
2. 交叉验证必须**按文件分组**，否则同一段音频的相邻窗口同时进训练和验证，指标会虚高。
3. 分类器只在 80% 数据上训练，**留出集永久隔离**，这样"公开数据训练 / 自录数据测试"的划分才立得住。

已知不足：
- `quarrel` 的训练数据仍是 FSD50K 的 `Shout`/`Screaming`（单人喊叫），不是真实两人争吵；
  真实场景请两位成员对录（`python src\record.py run quarrel 1 12`）。
- `none` 类召回 73%、精确率 55%：正常说话与争吵的边界仍然模糊，这是下一轮要补的数据。
- 哭泣 F1 65%：哭声在婴儿哭与成人喊之间有重叠，容易与争吵混。

**素材来源**：
- ESC-50（Piczak 2015, CC BY-NC 3.0）→ `python _tools\fetch_esc50.py`
- FSD50K（Fonseca et al. 2022, CC-BY）→ `python _tools\fetch_fsd50k.py` / `python _tools\build_eval_set.py`
- 两段喊叫叠加的合成样本（数据增强，SOURCES.csv 中标为 `SYNTHETIC-mix`）
- 项目成员自录

逐条登记在 `data/raw/SOURCES.csv` 与 `data/eval/MANIFEST.csv`，报告里照抄即可。
（FSD50K 是 CC-BY，报告必须写明出处。）

## 阶段 4：网页实时监测

```powershell
python src\server.py                                         # 麦克风实时监听
python src\server.py --replay data\raw\impact_02.wav --loop   # 回放循环（没麦克风也能演示）
python src\server.py --port 8010 --speed 2                    # 换端口 / 倍速回放
```
浏览器打开 `http://127.0.0.1:8000`。

**页面顶部可直接切换音源**（不用重启服务）：

- 点「麦克风」→ 监听真实环境（页面会提示"麦克风 5 秒没有信号"，帮你排查静音问题）
- 点「回放文件」→ 从下拉框选 `data/raw` 里任意素材（51 个），可勾选循环
- 切换时会重建检测会话：清空事件、重置时序状态，旧线程 1.5 秒内退出

页面内容：实时电平条、四类事件实时得分、最近 60 秒事件时间线、告警卡片
（按等级配色，点击可回放对应音频片段）。

**页面底部「自定义新类别」**：上传一段干净录音 + 填一个名字，系统会把它注册为一个新事件类型
（少样本注册，方案 A）。之后听到类似声音就会报这个新类。原理与实测见
`docs\自定义新类注册-实验记录.md`。

- 注册接口：`POST /api/custom/add`（file + name + 可选 threshold）
- 列表/删除：`GET /api/custom`、`POST /api/custom/remove`
- 命令行等价：`python src\custom_classes.py add 门铃 data\raw\doorbell_01.wav`
- 实现：`src/custom_classes.py`（嵌入质心 + 余弦相似度 + 相对判断）

**当前方案 A 的实测结论（要如实说）**：
- 对声学上比较一致的新类（笑声）效果较好：注册 1 段 1.4 秒的笑声，另一段没见过的笑声被正确报出（1.5~5.0s，得分 0.94）
- 对声学差异大的类（门铃）不稳定：注册 1 段，段内相似度 0.9，别的门铃只有 0.6
- 原因是 PANNs 原始嵌入的"谁更像"区分度有限，需要更多注册样本或换用增量重训（方案 B）

服务端接口：

| 接口 | 作用 |
|---|---|
| `GET /` | 网页 |
| `GET /api/status` | 当前音源、事件数、判定参数 |
| `GET /api/sources` | 可回放的素材列表（含时长、类别） |
| `POST /api/switch` | 切换音源：`{"mode":"mic"}` / `{"mode":"replay","file":"impact_02.wav","loop":true}` |
| `GET /api/events` | 历史事件列表 |
| `GET /audio/{id}` | 事件音频片段（wav） |
| `WS /ws` | 实时推送：`frame`（电平+得分，20 帧/秒）与 `event`（告警） |

**实测**：浏览器等价客户端 3 秒收到 60 帧；页面加载 8,354 字节；`/audio/1` 返回 12,844 字节 wav；
回放 `impact_02.wav` 循环 5 秒时，服务端稳定输出撞击事件（得分 0.64~0.96）。

无浏览器环境可用 `python _tools\ws_probe.py 8000 60` 验证推送是否正常。

## 三、阶段 1 的验收标准（做完这几条才算过）

| # | 验收项 | 怎么验证 |
|---|---|---|
| 1 | 每类素材 ≥ 3 段，负样本 ≥ 3 段 | `python src/check_env.py` 全显示 `[OK]` |
| 2 | 能看懂波形图 | 一眼指出"掉落声是尖峰 + 快速衰减" |
| 3 | 能看懂梅尔谱 | 说出哭声（连续谐波条纹）和键盘声（宽而散）的区别 |
| 4 | 4 张对比图 | `reports/figs/grid_{cry,quarrel,impact,machine}.png` |
| 5 | 数据清单 | `data/processed/index.csv` 有每个窗口的行号、类别、时间、响度 |
| 6 | 写出特征指纹表 | 把 `features.py` 打印的 6 个统计量抄进报告 |

**特别提醒**：`grid_*.png` 和 `index.csv` 这两个文件，是课程项目里最容易被忽略、但老师最认的"工作量证据"。哪怕最后模型效果一般，有这些也能拿不错的分数。

---

## 四、两人分工（课程项目版）

| | 甲（音频/数据线） | 乙（模型/系统线） |
|---|---|---|
| 阶段 0 | 拉上乙一起录素材（**必须两人一起**，争吵要两个人才能录） | 一起录 |
| 阶段 1 | `features.py` 出图、写特征指纹表 | `slice_windows.py`、`index.csv`、数据统计 |
| 阶段 2 | 收集/整理测试集，读 AudioSet 标签 | 跑预训练模型 `infer.py`、写映射表 |
| 阶段 3 | 瞬态检测（掉落）、阈值调参 | 滑窗推理、自编码器异常检测 |
| 阶段 4 | 前端页面 | FastAPI + WebSocket + 实时采集 |
| 阶段 5 | 混淆矩阵、报告、PPT | 演示脚本、录屏 |

---

## 五、常见报错排查

| 现象 | 原因 / 解决 |
|---|---|
| `OSError: [Errno -9996] Invalid input device` | 设备号不对：`python src/record.py list`，然后加 `--device N` |
| `ModuleNotFoundError: No module named 'librosa'` | 忘了激活虚拟环境：`.\.venv\Scripts\Activate.ps1` |
| 录音全是静音 | Windows 设置 → 隐私和安全性 → 麦克风 → 允许桌面应用访问 |
| `soundfile` 报找不到 libsndfile | 用 `pip install soundfile` 重装；或先试 `pip install soundfile --upgrade` |
| 图里中文变方块 | 系统缺微软雅黑；改 `features.py` 里的 `plt.rcParams["font.sans-serif"]` 为 `SimHei` |
| `pip` 装 torch 很慢 | 用 CPU 源：`pip install torch --index-url https://download.pytorch.org/whl/cpu` |

---

## 六、设计上的几个关键决定（写报告时可以直接用）

1. **不从零训练模型**：用 AudioSet 预训练的 PANNs CNN14 当"耳朵"，我们只做**事件映射 + 时序判定**。省掉几周训练时间，效果反而更好。
2. **"情绪"用事件代理**：哭声 → 痛苦/求助；争吵 → 冲突升级；撞击 → 意外；机器异响 → 设备异常。这是本项目对"情绪识别"的工程化定义，报告里要写清楚这个假设。
3. **统一 16kHz 单声道**：所有预训练模型都兼容，且省算力。
4. **"争吵"必须组合判定**：单靠 `Shouting` 标签会把电视剧、球赛一起报进来。阶段 3 会加：喊叫概率 + 音量突增 + 人声密度 + 交替轮次。
5. **机器异常用无监督**：只拿"正常机器声"训一个 30 行的自编码器，重建误差超阈值就报警。零标注成本，是性价比最高的创新点。
6. **必须录负样本**（`noise_*`）：键盘、空调、正常说话。不录的话演示时满屏误报。

---

## 七、阶段 0/1 之后的路线（已确认）

- 阶段 2：`infer.py` 用 PANNs CNN14 输出 Top-5 标签 → 映射成 4 类事件
- 阶段 3：滑窗推理 + 时序平滑 + 组合规则 + 自编码器异常检测 → `events.json`
- 阶段 4：`sounddevice` 实时流 + FastAPI WebSocket + 单页网页实时弹事件卡片
- 阶段 5：混淆矩阵 / 召回率 / 每小时误报次数 + 演示脚本 + PPT
