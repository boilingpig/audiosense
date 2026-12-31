# audio-sense · 基于环境音频的智能事件监测系统

> 给机器装上"耳朵 + 常识"：听出环境里 **哭泣 / 争吵 / 撞击掉落 / 机器异响 / 玻璃破碎 / 警报 / 敲门 / 水声**，在网页上实时告警并留痕。

不是"语音识别说了什么字"，而是"环境里发生了什么"。

系统以 **CED-Base** 预训练音频模型为骨干，结合 8 类迁移学习探针、双路融合、可热加载的告警策略引擎、环境自校准、自定义新类注册与 SQLite 事件库，形成"采集 → 识别 → 时序判定 → 实时推送 → 归档查询"的完整闭环，纯 CPU 可运行。

---

## 提交说明

- **提交内容**：项目源代码（`src/`、`static/`、`config/`、`tests/`、`_tools/`）、训练好的小模型、依赖清单和本 README。
- **运行环境**：Windows 11 x64（Linux / macOS 亦可），Python 3.12（3.11 亦可），纯 CPU 即可（无需 GPU）；本交付包在 **Windows 11 + Python 3.12.14 + 16GB 内存 + CPU** 上实测通过。
- **依赖安装**：`requirements.txt`（见下方「快速开始」）。
- **预训练权重**：CED-Base（约 343MB）未放入压缩包，首次运行前执行 `python _tools\fetch_models.py` 下载；9 类分类器（`models/probe_ced.pkl`）已随包提供。若暂不下载权重，系统会降级到信号处理规则（`dsp`），但识别效果明显下降。
- **数据**：`data/` 下的训练/评测数据、事件库、上传录音等未随包提供，运行时自动创建；下载/重建命令见 README 与 `docs/项目制作全过程.md`。

---

## 功能一览

| 模块 | 说明 |
|---|---|
| 8 类环境事件识别 | 哭泣、争吵、撞击/掉落、机器异响、玻璃破碎、警报声、敲门、水声/漏水 |
| 预训练骨干 | 默认 CED-Base（768 维，16kHz 原生）；PANNs CNN14（2048 维）保留作对照 |
| 迁移学习探针 | 8 事件类 + none 共 9 类逻辑回归探针，留出集准确率 **83.6%**，macro-F1 **0.802** |
| 双路融合 | 骨干 AudioSet 527 类标签映射 + 信号处理规则加权，模型"不表态"时采信物理判据 |
| 告警策略引擎 | 事件状态机 + N-of-M 投票 + 滞回阈值 + 跨类互斥仲裁 + 物理门控，规则外置可热加载 |
| 环境自校准 | 一键学习当前房间底噪画像，自适应抬高门限并压制底噪相似窗，专治宿舍风扇/空调误报 |
| 自定义新类 | 少样本注册（嵌入质心 + 样本原型 + 余弦相似度 + 相对判断）：新类别需录 3 段，之后可继续追加样本 |
| 实时网页 | 麦克风 / 文件回放热切换，WebSocket 20 帧/秒推送，事件回放、得分表、历史统计 |
| 上传识别 | 网页直接上传 wav/mp3/m4a 等录音，保存到 `data/uploads` 并离线识别返回事件 |
| SQLite 事件库 | `sessions / events / incidents` 三表，30 秒内同类事件自动聚合为一次告警，支持筛选分页与 CSV 导出 |
| VAD 语音过滤 | Silero-VAD 压制"正常说话被误判成哭泣/机器异响"（不可用时自动跳过） |
| 评测体系 | DCASE 口径事件级 F1 / 段级 F1 / 每小时误报，含 oracle 上限诊断与失败实验记录 |
| 回归测试 | 15 项交付前自检（配置、骨干、探针、策略引擎、校准、SQLite、评测、CLI、服务导入等） |

---

## 系统架构

```
┌─────────────┐   16kHz 单声道   ┌──────────────────┐
│ 麦克风/回放  │ ───────────────▶ │ 1 秒滑窗 0.5 秒步长 │
│ 上传文件    │                  └────────┬─────────┘
└─────────────┘                           ▼
                        ┌─────────────────────────────────┐
                        │ CED-Base 骨干（一次前向两用）     │
                        │  ├─ 527 类 AudioSet 概率 → 融合  │
                        │  └─ 768 维嵌入 → 9 类探针        │
                        └────────────────┬────────────────┘
                                         ▼
              ┌──────────────────────────────────────────────┐
              │ 信号处理特征 / DSP 规则 / VAD / 环境校准画像   │
              └──────────────────────┬───────────────────────┘
                                     ▼
              ┌──────────────────────────────────────────────┐
              │ PolicyEngine 告警策略引擎（config/rules.json） │
              │  持续类：状态机 + N-of-M + 滞回 + 跨类仲裁      │
              │  瞬态类：逐峰检测（撞击/玻璃/敲门）             │
              └──────────────────────┬───────────────────────┘
                                     ▼
        ┌───────────────────────┬───────────────────────────┐
        ▼                       ▼                           ▼
┌───────────────┐      ┌─────────────────┐        ┌─────────────────┐
│ FastAPI + WS  │      │ SQLite 事件库    │        │ 前端单页界面     │
│ 实时推送/回放  │      │ events/incidents │        │ 纸带式声压 + 得分 │
└───────────────┘      └─────────────────┘        └─────────────────┘
```

---

## 快速开始

环境要求：Windows 11 x64（Linux / macOS 亦可），Python 3.12（3.11 亦可），纯 CPU 即可（无需 GPU）；本交付包在 Windows 11 + Python 3.12.14 + 16GB 内存 + CPU 上实测通过。

```powershell
# 1) 创建虚拟环境并安装依赖（uv 最快，也可用 python -m venv）
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
# 没有 uv 的话用标准库 venv + pip：
#   python -m venv .venv
#   .venv\Scripts\python.exe -m pip install -r requirements.txt

# 2) 下载模型权重（带断点续传 + 完整性校验）
python _tools\fetch_models.py --all      # CED-Base（默认骨干，约 343MB）+ PANNs（对照/自检用，约 320MB）
# 只做识别/演示、不做对照和完整自检时，可以只下 CED：
#   python _tools\fetch_models.py

# 3) 下载公开评测集（演示、评测与完整自检需要；约 692 个 clip）
python _tools\fetch_desed.py

# 4) 交付前自检（15 项应全绿；未下 PANNs 时可用 --fast 跳过加载权重项）
python tests\regression.py

# 5) 启动服务（默认空闲，不占用麦克风/摄像头）
python src\server.py                     # 或直接双击 start.bat
python src\server.py --mic               # 如希望启动即打开麦克风
```

浏览器打开 `http://127.0.0.1:8000`，在页面顶部点击「麦克风」或「回放文件」才开始检测。停止服务：`Ctrl+C` 或双击 `stop.bat`。

> 自动选择麦克风时会跳过摄像头/虚拟回环/混音设备（USB 摄像头自带麦克风被打开可能点亮摄像头指示灯）；如仍有设备需要排除，可设置环境变量 `AUDIOSENSE_MIC_EXCLUDE="关键词1,关键词2"`，或用 `--device N` 指定设备。

> 没下载 DESED 也能演示：页面素材下拉框同时扫描 `data/raw`（自录）和 `data/esc50`；也可以直接在页面底部上传一段录音识别。

### 可选：重新训练 8 类探针

```powershell
python _tools\fetch_esc50.py             # ESC-50（补哭泣/玻璃/敲门）
python _tools\build_dataset.py           # 合并 DESED + ESC-50 + RAVDESS + ScreamDB
python _tools\train_8cls.py --extract --backbone ced
python _tools\train_8cls.py --train   --backbone ced
```

---

## 使用指南

### 网页功能

- **音源切换**：顶部选择「麦克风 / 回放文件」，支持循环播放与热切换，无需重启服务；回放文件时默认同步外放声音到电脑默认扬声器（可用「播放声音」勾选框关闭）
- **当前得分**：8 类事件实时得分条；只有"已确认"的事件才会点亮，避免底噪尖峰导致横跳
- **事件记录**：按时间倒序，含得分、持续时间、告警等级，点「回放」听对应音频片段
- **上传录音**：上传一段录音（或点「录音」现场录一段，自动转 WAV 并上传）→ 保存到 `data/uploads` → 离线识别并返回事件
- **自定义新类**：录满 **3 段**（或一次选 3 个以上文件）≥2 秒的干净录音并起名 → 注册为新事件类别；
  之后在「追加样本」下拉框选已有类别，再录 1 段即可继续追加，样本越多类质心与样本原型越稳（少样本原型法）
- **环境自校准**：点「学习当前环境」录 8 秒安静底噪 → 生成环境画像并自动启用；页脚显示当前校准名
- **事件查询与告警聚合**：按类型/等级/时间筛选事件明细（分页）、查看 30 秒聚合后的告警列表、导出 CSV
- **历史统计**：最近 24 小时按小时分布与按类型累计（来自 SQLite）

### 方案 0：采集测试样本 + 漏报/误判归因

不确定"识别不准"是模型分数低，还是被阈值/门控/校准挡住时，先采一小批带标签样本做归因：

```powershell
# 1) 查看非摄像头输入设备
python _tools\collect_samples.py --list

# 2) 采集带标签样本（存到 data/feedback/<标签>/）
python _tools\collect_samples.py --label 哭泣 --seconds 3 --count 5 --device 2
python _tools\collect_samples.py --label 交谈 --seconds 4 --count 5 --device 2
python _tools\collect_samples.py --label 安静 --seconds 8 --count 3 --device 2
# 标签支持中文别名：哭泣/交谈/撞击/拍桌/机器/玻璃/警报/敲门/水声/安静/说话/背景…

# 3) 归因分析（逐窗分数、物理门控、环境校准、投票/最短持续、类别混淆）
python _tools\diagnose_samples.py
python _tools\diagnose_samples.py --include-uploads   # 连同上传过的录音一起诊断
python _tools\diagnose_samples.py --no-calibration    # 排除环境校准影响做对照
```

输出每个文件的判定（命中/漏报/误判/误报）、Top-3 类别得分、未命中原因与每个标签的汇总表，并给出归因建议（分数不够 / 门控挡住 / 投票太严 / 类别混淆），同时写入 `reports/diagnose_feedback.json`。

上传过的录音可以按备注类别整理成规范文件名（并同步更新 `data/uploads/index.csv`）：

```powershell
python _tools\organize_uploads.py            # 预览
python _tools\organize_uploads.py --apply    # 执行：up_xxx.wav -> 敲门_01.wav / 交谈_01.wav ...
```

### 命令行示例

```powershell
# 单文件识别（标出实际通路 clf / fusion / dsp）
python src\infer.py data\eval_desed\wav\1Ro0FgMWTUE_120_130.wav

# 离线事件时间线
python src\pipeline.py data\raw\cry_01.wav --save-clips

# 终端实时流（不开网页）；--play 同时外放声音到电脑默认扬声器
python src\stream.py --replay data\raw\cry_02.wav --play

# 自定义新类管理（新类至少 3 段；已有类别可继续追加）
python src\custom_classes.py add 敲锣 data\raw\knock_01.wav data\raw\knock_02.wav data\raw\knock_03.wav
python src\custom_classes.py add 敲锣 data\raw\knock_04.wav        # 追加一段
python src\custom_classes.py list
python src\custom_classes.py remove 敲锣

# 事件级评测（DCASE 口径，可加 --sweep）
python tests\eval_events.py --backbone ced --sweep
```

### 环境自校准怎么用

1. 让宿舍保持日常状态（风扇/空调/电脑照常开着），点击「学习当前环境」录 8 秒；
2. 系统提取 16 个对数频带能量分布、底噪电平中位数/p90 等，保存为 `data/profiles/<name>.json`；
3. 实时检测时：与底噪画像余弦相似度 ≥ 0.97 且电平接近底噪的窗，判定为环境底噪，压制 `machine/water` 得分；同时把内置持续类的 `min_rms_db` 下限约束为「不低于底噪中位 − 6 dB」（避免把比底噪稍轻的真实事件全部挡掉，自定义类不套用此门限）；
4. 需要恢复默认时点「关闭校准」。

---

## 告警策略引擎

旧逻辑只按"单窗阈值 + 中值滤波"判定，宿舍底噪中零星出现的单窗 0.99 尖峰会让界面在机器异响和水声之间横跳。新引擎（`src/policy.py`）把持续型事件变成显式状态机：

```
IDLE ──命中──▶ CANDIDATE ──N-of-M 投票 + 最短持续──▶ ACTIVE ──连续 miss──▶ COOLDOWN ──冷却结束──▶ IDLE
                   │                                    │
                   └──连续 miss──▶ IDLE                 └──同组更高分挑战持续多窗──▶ 切换
```

- **N-of-M 投票**：最近 6 窗至少 4 窗命中（自定义类 5 窗至少 3 窗）才确认，单窗尖峰只进候选
- **滞回阈值**：进入 `threshold`、退出 `exit_threshold`，连续 `exit_misses` 窗才结束
- **跨类仲裁**：`machine` 与 `water` 同组互斥；已确认者占位，挑战者需连续 4 窗高出 0.12 才切换，避免来回跳
- **物理门控**：响度、谐波性、谱平坦度、瞬态比、谱通量、低频占比等，不满足直接否决
- **规则外置**：全部阈值/冷却/投票/分组/校准参数在 `config/rules.json`，文件修改后自动热加载并校验

---

## 主要接口

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/` | 单页网页 |
| GET | `/api/status` | 当前音源、事件数、判定参数、VAD、麦克风、校准画像 |
| GET | `/api/sources` | 可回放素材（自录 / DESED / ESC-50 / 上传） |
| POST | `/api/switch` | 切换音源 `{"mode":"mic"}` / `{"mode":"replay","file":"...","loop":true,"sound":true}` / `{"mode":"stop"}`（`sound` 默认 `true`，回放时外放声音） |
| WS | `/ws` | 实时推送 `frame`（20 帧/秒）与 `event` |
| GET | `/api/events` | 当前会话内存事件 |
| GET | `/audio/{id}` | 事件音频片段回放 |
| POST | `/api/upload` | 上传录音（file + 可选 label）→ 保存并离线识别 |
| GET | `/api/uploads` | 最近上传记录 |
| GET | `/api/custom` | 自定义新类列表 |
| POST | `/api/custom/add` | 上传录音注册新类（file + name + 可选 threshold） |
| POST | `/api/custom/remove` | 删除自定义新类 |
| GET | `/api/calibration` | 当前校准画像、历史画像列表、校准参数 |
| POST | `/api/calibrate` | 学习当前环境（`{"name":"宿舍","seconds":8}` 或 `{"file":"..."}`） |
| POST | `/api/calibration/activate` | 启用/关闭校准（`{"name":"宿舍"}` / `{"name":null}`） |
| POST | `/api/calibration/delete` | 删除环境画像 |
| GET | `/api/rules` | 查看外置规则配置 `config/rules.json` |
| POST | `/api/rules/reload` | 强制重载规则 |
| GET | `/api/events/query` | 事件明细查询（`type/level/since/until/page/page_size/order`） |
| GET | `/api/incidents` | 告警聚合列表（同类型 30 秒内合并） |
| GET | `/api/export/events.csv` | 按筛选条件导出 CSV（带 BOM） |
| GET | `/api/stats` | 最近 N 小时统计（按类型/级别/小时） |
| GET | `/api/timeline` | 最近 N 分钟分钟级分布 |
| GET | `/api/history` | 历史事件（兼容接口） |
| POST | `/api/history/clear` | 清空事件库 |

---

## 目录结构

```
audiosense/
├─ config/
│  └─ rules.json              # 告警策略规则（阈值/投票/仲裁/门控/校准参数，热加载）
├─ src/
│  ├─ config.py               # 全局路径、类别、AudioSet 标签映射
│  ├─ backbones.py            # 骨干抽象：CED-Base / PANNs CNN14
│  ├─ infer.py                # 单窗识别：探针 / 融合 / DSP 降级 + 特征提取
│  ├─ policy.py               # 告警策略引擎：状态机 + N-of-M + 滞回 + 仲裁 + 门控
│  ├─ calibration.py          # 环境自校准：底噪画像、相似度抑制、自适应阈值
│  ├─ pipeline.py             # 离线时间轴判定（策略引擎 + 瞬态逐峰检测）
│  ├─ stream.py               # 实时流检测器（麦克风探测/重采样/文件回放）
│  ├─ server.py               # FastAPI + WebSocket 服务与全部 REST 接口
│  ├─ storage.py              # SQLite 事件库：sessions/events/incidents、查询/导出
│  ├─ archive.py              # 归档兼容层（旧 JSONL 自动迁移 SQLite）
│  ├─ custom_classes.py       # 少样本自定义新类（嵌入质心 + 相对判断）
│  └─ vad.py                  # Silero-VAD 语音过滤
├─ static/
│  └─ index.html              # 单页前端（得分/事件/上传/校准/查询聚合）
├─ tests/
│  ├─ regression.py           # 交付前回归测试（15 项）
│  ├─ eval_events.py          # DCASE 口径事件级/段级评测
│  ├─ oracle_ceiling.py       # 瓶颈诊断（oracle 上限）
│  ├─ window_study.py         # 窗长实验
│  ├─ fine_grained.py / two_stage.py / evaluate.py / verify_sed_protocol.py
├─ _tools/                    # 数据下载、训练、标定、诊断、录制、冒烟测试等脚本
├─ docs/                      # 实验记录、调研、答辩材料
├─ reports/                   # 评测报告与图表
├─ models/                    # 权重与探针（大权重靠 fetch_models.py 下载）
└─ data/                      # 素材、缓存、上传、校准画像、audiosense.db（均不入库）
```

---

## 评测结果（如实说明）

### 1. 8 类探针（`reports/probe_ced_8cls.md`）

- 数据：DESED + ESC-50 + RAVDESS + ScreamDB，**10,101 个音频 / 55,426 个 1 秒窗**
- 留出集：957 个文件整组隔离（同一文件不跨训练/测试）
- 结果：**准确率 83.6%**，macro-F1 **0.802**；分组 5 折交叉验证 84.5%
- 逐类 F1：哭泣 0.85 / 争吵（原激烈人声）0.88 / 撞击 0.78 / 机器 0.88 / 玻璃 0.72 / 警报 0.87 / 敲门 0.65 / 水声 0.78

### 2. 骨干对比（`reports/clip_eval.md`、`reports/backbone_compare.md`）

| | PANNs CNN14 | **CED-Base** |
|---|---|---|
| AudioSet mAP | 0.431 | **0.500** |
| 嵌入维度 | 2048 | **768** |
| DESED 场景级 mAP | 0.828 | **0.937** |
| 窗口级 macro-F1 | 0.770 | **0.819** |
| CPU 单窗推理 | ~100ms | **~60ms** |

5 次独立分组划分中 CED 5/5 胜出，McNemar 检验 p=0.0003。

### 3. 事件级评测（`reports/eval_events_ced.md`）

- 数据：DESED public eval，374 个 clip / 776 条真值事件（仅覆盖 impact / machine）
- DCASE 口径：onset 容差 200ms，offset 容差 max(200ms, 20%×时长)
- 事件级 F1 ≈ **0.32**（旧规则 0.337，接入策略引擎后离线复测 0.323，略降换来宿舍误报显著下降）
- 段级 F1 ≈ **0.85**；瓶颈已用 oracle 诊断：给定完美边界事件级 F1 可达 **0.866**，说明模型分得清事件，主要是 1 秒窗 ±500ms 边界误差（容差仅 200ms）
- 帧级 token 探针实验（`reports/frame_probe_ced.md`）：留出集 token 准确率 85.6%，macro-F1 0.811；目前作为实验路径保留（`_tools/frame_detect.py`），未替换主链路

### 4. 真实宿舍场景验证

- 用 `noise_ambient_01.wav` 学习环境画像后回放宿舍底噪 25 秒：**0 事件**，machine/water 显示分归零
- 同一校准下回放机器异响样本：仍正常报出 `机器异响 6.0–9.0s 得分 1.0`
- 策略引擎单测：单窗 0.99 尖峰不确认；连续 6 窗命中才确认

---

## 诚实的局限

1. **事件级 F1 不高（≈0.32）**：主要受 1 秒窗边界误差限制；模型本身在 oracle 边界下可达 0.866，下一步是细粒度/帧级边界定位。
2. **公开数据与真实房间存在域偏移**：模型没见过你的宿舍风扇、空调、键盘，嘈杂环境会误报/漏报。环境自校准与自定义新类就是为此设计的缓解手段，但不能根治。
3. **哭泣与争吵没有强标注公开数据**：哭泣来自 ESC-50/FSD50K 等；争吵类（key 仍为 `quarrel`）用 RAVDESS angry 语音 + ScreamDB 做代理，模型对平静说话得分很低，当前阈值主要拦截高声/激烈人声。
4. **自定义新类为方案 A**：对声学一致的类（如笑声）有效，对差异大的类（如不同门铃）不稳定，需要更多注册样本或增量重训。
5. **定位是辅助监测原型**，不是安防级产品；真实部署需要更多场景数据、阈值标定与人工复核。
6. 帧级方案在公开集上更强，但在真实宿舍录音上仍不稳定（见 `docs/帧级改造与实测结论.md`），所以主链路保持 1 秒窗 + 策略引擎。

---

## 文档与实验记录

- [答辩速成-讲人话版](docs/答辩速成-讲人话版.md)
- [工作量清单与实验记录](docs/工作量清单与实验记录.md)
- [项目制作全过程](docs/项目制作全过程.md)
- [改进实验记录](docs/改进实验记录.md)
- [自定义新类注册-实验记录](docs/自定义新类注册-实验记录.md)
- [帧级改造与实测结论](docs/帧级改造与实测结论.md)
- [真实场景测试结论](docs/真实场景测试结论.md)
- [宿舍实测四问题修复](docs/宿舍实测四问题修复.md)
- [识别优化记录](docs/识别优化记录.md)
- [SED 评测口径调研](docs/SED评测口径调研.md)
- `docs/2.详细设计与实现文档_环境音频智能情绪识别系统.docx`

---

## 常见问题排查

| 现象 | 原因 / 解决 |
|---|---|
| `ModuleNotFoundError: No module named 'librosa'` | 没激活虚拟环境，用 `.venv\Scripts\python.exe` 运行 |
| `torch.load` 报 `unexpected EOF` | 权重下载截断，重跑 `python _tools\fetch_models.py` 自动续传 |
| `Form data requires "python-multipart"` | 执行 `pip install python-multipart`（上传/自定义类接口依赖） |
| 探针没生效（输出 `[fusion]` / `[dsp]`） | 确认 `models/probe_ced.pkl` 存在；缺失则重训 8 类探针 |
| 宿舍里一直报机器异响/水声 | 先点「学习当前环境」做底噪校准；仍误报可在 `config/rules.json` 调高阈值/门控或调大 `vote.k` |
| 正常说话被报成哭泣/机器异响 | 离线路径启用 Silero-VAD；检查 `python src\vad.py` 是否可用 |
| 麦克风无信号 | 系统隐私设置允许桌面应用访问麦克风；查看页面页脚麦克风设备与电平 |
| 端口被占用 | `python src\server.py --port 8010` 或 `start.bat 8010` |
| 页面没变化 | 服务端已禁缓存，强制刷新；确认 `static/index.html` 已更新 |

---

## 参考

- CED: Consistent Ensemble Distillation for Audio Tagging, ICASSP 2024 — arXiv:2308.11957
- PANNs: Large-Scale Pretrained Audio Neural Networks, TASLP 2020 — arXiv:1912.10211
- PSDS: A Framework for the Robust Evaluation of Sound Event Detection, ICASSP 2020 — arXiv:1910.08440
- DESED — https://project.inria.fr/desed/
- DCASE 2024 Task 4 baseline — https://github.com/DCASE-REPO/DESED_task
- sed_eval — https://github.com/TUT-ARG/sed_eval
- Silero-VAD — https://github.com/snakers4/silero-vad
