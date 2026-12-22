# 撷声（Xiesheng）

> 撷声，意为「采撷声音里的精华」——**0 元免费本地转写（零 PyTorch 纯 ONNX + Qwen3-ASR 0.6B）+ 出版级确定性精校（v1→v30 规则单一源与质量闸门）+ LongCut 风格同屏点句跳播（`--view`）**。

面向小宇宙播客、B 站单 P 视频、X（Twitter）视频推文、YouTube 视频与本地音视频文件的低成本结构化文稿生成工具。计算量最大的说话人分离与语音识别全部在本地纯 CPU 完成（零订阅、零 PyTorch），只把语义校订和内容提炼交给大模型，并配套可验证的确定性质量闸门与本地同屏阅读播放器。

## 核心亮点

- **0 元本地转写 · 零 PyTorch 纯 ONNX 统一底座**：基于 `sherpa-onnx` 统一驱动 Silero VAD、3D-Speaker ERes2Net 声纹分离与 **Qwen3-ASR 0.6B INT8** 解码，告别数 GB PyTorch / FunASR 依赖。
- **先分离、再按说话人边界切段解码**：先完成声学轮廓系数预检（`probe`）与纯内存滑窗声纹聚类（单人直接跳过全量分离），再严格按说话人边界切片送入 Qwen3-ASR（超 12 秒单人段仅内部 VAD 细切，绝不跨换人点），并自动从 Show Notes 提取 ≤12 个核心专名作热词。
- **4 平台 + 本地文件全接入**：
  - 小宇宙播客单集（音频直链）
  - B 站单 P 视频（`?p=N`，playurl 音频直取，可选 `yt-dlp` 兜底）
  - X（Twitter）视频推文（FxTwitter + `yt-dlp`，默认保留 ≤720p MP4 供本地 `<video>` 播放）
  - YouTube 视频（**严格分级「字幕优先」快车道**：人工字幕中/英直用；英文自动字幕仅非多人访谈且过覆盖率/词数/断层质检放行；中文自动字幕与多人访谈自动回退本地 Qwen3-ASR；`--force-asr` 强跳）
  - 本地音视频文件一等入口 `--file <path>`（覆盖录音、课程、付费音频，合规 16k 单声道 PCM WAV 直接复用）
- **出版级确定性精校体系（`rules.py` v30 单一权威源）**：
  - `session`（会话内）与 `api`（OpenAI 兼容接口）两条链路共用同一份 `EDIT_*` / `STRUCT_*` 规则常量；
  - `normalize.py`：纯机械确定性规范化（外文后半角标点转全角、≥3 连同字合并、中文读数日期与数量转阿拉伯数字、话轮末逗号转句号、句末引语补标点、ASR 标点缺陷清理、转录区口语噪音清洗 `speech_noise.py`）；
  - `speech_audit.py` + `chinese_homophone.py`：不设密度的逐处审计与闸门（语气词、口头禅、复读、需语义重组话轮、以 Show Notes 为读音准绳的同音近形候选）；
  - `info_fidelity.py`：按话轮对账**数字 / 专名 / 实体 / 否定 / 情态**的信息点守恒校验（判据从「字数守恒」升级为「信息点守恒」）；
  - `glossary_inline.py` + `bold_anchors.py`：术语表三态判据确定性内联/归位，以及原文转录区回标加粗。
- **LongCut 风格免费本地同屏阅读器（`xiesheng --view`）**：不污染 `.md` 排版，通过独立 `_timeline.json` 驱动左播右读、HTTP `Range` 206 流式拖动、点任意句子或核心观点金句时间戳秒跳并高亮跟随（支持 YouTube IFrame、B 站本地/iframe 切换、X 本地 `<video>`、小宇宙与本地 `<audio>`）。

## 实测选型数据（63.36 分钟真实长播客对账）

机器：i5-12500H / 16 GB 内存 / 纯 CPU，对照 20,082 字官方人工精编文字版金标准：

| 环节 | 旧 PyTorch 栈 | 新纯 ONNX 统一底座 | 实测变化 |
|---|---:|---:|---|
| 声学预检 `probe` 耗时 | 141.28 秒 | **56.33 秒** | **快 2.51×** |
| 全量说话人分离耗时 | 8 分 53 秒 | **5 分 24 秒** | **快 1.64×** |
| 分离阶段峰值内存 | 4.93 GB | **1.01 GB** | **省 79.0%** |
| 说话人边界一致性（0.5s 网格） | 基准（WeSpeaker） | **97.63%**（7,001/7,171） | 高度一致 |
| ASR 英文专名精确大小写召回（69 词） | 1.4%（SenseVoice） | **33.3%**（裸跑）/ **38.5%+**（加热词） | **显著跃升** |
| ASR 峰值内存 | 5.10 GB（SenseVoice） | **3.60 GB**（Qwen3-ASR 0.6B INT8） | **省 1.50 GB** |
| 模型冷启动加载 | ~75 秒 | **6.4 秒** | **快 11.7×** |

## 完整链路

```text
输入：小宇宙 / B 站 / X / YouTube 链接 或 --file 本地音视频
  ├─ [YouTube 且非 --force-asr] 严格分级字幕快车道 → 命中即跳过下载/分离/ASR
  └─ 主路：
       ① 获取元信息并转为 16kHz 单声道 WAV
       ② 先分离：纯 ONNX 声学人数预检（probe）→ 单人直通 / 多人特征复用谱聚类
       ③ 再解码：严格按说话人边界切片 → Qwen3-ASR 0.6B INT8（自动提取 Show Notes 热词）
       ④ 落盘 _raw.txt、_segments.json、_diarized.txt、_handoff.json、_timeline.json
       ⑤ 精校交付：session 会话内校订 或 api 自动化校订 → 确定性规范化与质量闸门 → .md
       ⑥ 阅读回放：xiesheng --view [prefix_or_md]（左播右读、点句/金句秒跳）
```

## 快速开始

### 1. 前置依赖与安装

- Python 3.10+
- `ffmpeg` / `ffprobe`（音视频转码与时长读取）
- （可选）`yt-dlp`（B 站兜底、X / YouTube 下载所需）

```bash
pip install -e .
# 如需启用中文同音近形审计（chinese_homophone.py）：
pip install -e ".[audit]"
```

### 2. 准备本地 ONNX 模型（默认放项目 `models/`，或用 `XIESHENG_MODELS_DIR` 指定）

- `models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/`（约 0.94 GB）
- `models/silero_vad.onnx`（约 0.6 MB）
- `models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`（约 37.7 MB）

`sherpa-onnx` 可直接 `pip install sherpa-onnx`，也可隔离放置在 `tools/pydeps/`（程序会自动加载）。

### 3. 常用命令

```bash
# 1) 小宇宙 / B 站 / X / YouTube 转写（默认走 session 会话内精校链路，无需 API Key）
xiesheng "https://www.xiaoyuzhoufm.com/episode/xxxxx"
xiesheng "https://www.youtube.com/watch?v=xxxxx"              # 字幕优先快车道
xiesheng "https://www.youtube.com/watch?v=xxxxx" --force-asr  # 强跳字幕，走本地 Qwen3

# 2) 本地音视频一等入口
xiesheng --file "path/to/recording.mp3" --title "课程录音" --source-name "内部培训"

# 3) LongCut 风格免费本地同屏点句阅读器（默认 http://127.0.0.1:8766）
xiesheng --view
xiesheng --view "output/某个节目.md"

# 4) 批量多集（逐集独立进程 + 集前可用内存检查 + 缓存断点续跑）
bash scripts/batch_transcribe.sh "<url1>" "<url2>"
bash scripts/batch_transcribe.sh -f urls.txt

# 5) 自动化 API 校订（同时设置 LLM_API_KEY 与 LLM_BASE_URL 时自动启用）
xiesheng "<url>" --llm-mode api --llm-provider qwen --llm-model qwen3.7-plus,deepseek-v4-flash

# 6) Phase B 确定性工具链
python -m src.processor.rebuild_transcript "output/<prefix>_diarized.txt" \
    --speaker-map "SPEAKER_00:主播A,SPEAKER_01:嘉宾B" -o "output/<prefix>.md" --replace-transcript
python -m src.processor.normalize "output/<prefix>.md" --apply
python -m src.processor.bold_anchors "output/<prefix>.md" --apply
python -m src.processor.info_fidelity "output/<prefix>_diarized.txt" "output/<prefix>.md"
python -m src.processor.session_edit --check "output/<prefix>.md"
python -m src.processor.finish_phase_b --all
```

## 命令行参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `urls` | 可选 | 小宇宙 / B 站 / X / YouTube 链接（`--file` 或 `--view` 模式可省略） |
| `--file` | 无 | 本地音视频文件路径（支持 `.mp3/.m4a/.wav/.mp4/.mkv` 等，可重复指定） |
| `--title` / `--source-name` | 文件名 / `本地文件` | 覆盖单个本地文件的标题与来源名 |
| `-o`, `--output` | `output/` | 输出目录 |
| `--model` | `qwen3-asr` | 本地 ASR 模型（唯一现役引擎：Qwen3-ASR 0.6B INT8 via `sherpa-onnx`） |
| `--diarization {auto,onnx}` | `auto` | 纯 ONNX 说话人分离模式：`auto`=先声学预检（单人直通，多人复用特征）；`onnx`=跳过预检直接分离 |
| `--no-diarization` | 否 | 跳过说话人分离 |
| `--no-probe` | 否 | 跳过前置声学人数预检 |
| `--probe-sample-ratio` | `0.25` | 预检 VAD 段抽样比例（封顶 120 段） |
| `--speakers` | 自动 | 显式指定说话人数 |
| `--refresh-diarization` | 否 | 仅重跑纯 ONNX 分离，复用已有 `_segments.json` 与 WAV |
| `--force-asr` | 否 | YouTube 跳过字幕快车道，强制本地 Qwen3-ASR |
| `--audio` | 无 | 复用已有 16k mono WAV（仅单输入有效） |
| `--llm-mode {api,session}` | 自动 | 校订链路（同时存在 `LLM_API_KEY` 与 `LLM_BASE_URL` 默认 `api`，否则 `session`） |
| `--llm-provider` | `qwen` | API 提供方（`qwen` / `deepseek`） |
| `--llm-model` | 提供方默认 | 覆盖模型名，支持逗号分隔多候选回退 |
| `--refresh` | 否 | 忽略结果缓存，强制重跑 |
| `--no-normalize` | 否 | 跳过写盘前的确定性规范化 |
| `--view [TARGET]` | 无 | 启动本地同屏点句阅读器（可选传入前缀或 `.md` 路径） |
| `--view-port` | `8766` | 同屏阅读器端口 |
| `--no-browser` | 否 | 启动 `--view` 时不自动打开浏览器 |

## 输出结构

```markdown
# 节目标题
> 来源：播客名称 | 节目标题 | 播出日期

## Show Notes
## 摘要
## 核心观点
- **观点句。**展开论述句。「逐字引用原话」
  - **观点内特有术语**：就近解释。
## 术语表（可选，仅放无法就近挂到核心观点下的残留硬术语）
## 问题与思考
1. **核心问题？**
   直接回答（1–3 句）。
## 人物简介
## 原文转录
【身份姓名】……**回标加粗锚点**……
```

## 项目结构

```text
src/
├── main.py                  # CLI 入口（URL / --file / --view）
├── config.py                # LLM 配置加载
├── audio.py                 # 音频下载与 ffmpeg 转码
├── utils.py                 # 计时、计费、标题常量与同人合段
├── result_cache.py          # 幂等结果缓存
├── models/
│   ├── schemas.py           # 数据模型（EpisodeInfo / TranscriptResult / OutputDoc）
│   └── llm_struct.py        # LLM 结构化输出 Pydantic 模型
├── scraper/
│   ├── __init__.py          # 音源路由（xiaoyuzhou / bilibili / x / youtube）
│   ├── xiaoyuzhou.py        # 小宇宙播客抓取
│   ├── bilibili.py          # B 站抓取与 playurl 直取（yt-dlp 兜底）
│   ├── x.py                 # X（Twitter）视频推文抓取与下载（保留 MP4）
│   ├── youtube.py           # YouTube 抓取 + 严格分级字幕优先快车道
│   └── local_file.py        # 本地音视频一等入口（--file）
├── diarization/             # 纯 ONNX 说话人分离（零 PyTorch）
│   ├── onnx_diarizer.py     # Silero VAD + 3D-Speaker 滑窗声纹 + 谱聚类
│   ├── probe.py             # 声学人数预检（多 K 轮廓系数扫描）
│   ├── speaker_diarization.py # 分离调度与特征复用
│   ├── speaker_resolver.py  # 簇 → 【身份姓名】映射、花名册解析
│   └── collapse_check.py    # 塌缩检测
├── transcriber/
│   ├── base.py              # 转写器抽象接口
│   └── qwen3_transcriber.py # Qwen3-ASR 0.6B INT8（按说话人边界解码 + 热词 + 断点续跑）
├── viewer/                  # LongCut 风格免费本地同屏阅读器（--view）
│   ├── timeline.py          # _timeline.json 句级对齐索引与金句锚点
│   ├── server.py            # 纯标准库 HTTP Range 206 流式服务
│   └── template.html        # 原生左右分栏单页播放器
├── processor/               # 精校与质量闸门（rules.py v30 单一权威源）
│   ├── rules.py             # 编辑口径单一源（RULES_SPEC_VERSION = 30）
│   ├── prompt.py            # API 链路提示词组装
│   ├── session_edit.py      # 会话内规范提示词 + 结构校验器
│   ├── normalize.py         # 成稿级确定性规范化（标点/日期/数量/重复字/噪音）
│   ├── speech_noise.py      # 转录区口语噪音确定性清洗
│   ├── speech_audit.py      # 逐处审计与闸门（不设密度阈值）
│   ├── chinese_homophone.py # 中文专名同音近形候选
│   ├── info_fidelity.py     # 信息点守恒校验（数字/专名/否定/情态）
│   ├── glossary_inline.py   # 术语表三态判据与确定性内联/归位
│   ├── bold_anchors.py      # 转录区确定性回标加粗
│   ├── rebuild_transcript.py # 保真重建原文转录
│   ├── finish_phase_b.py    # Phase B 幂等续跑与说话人画像
│   ├── llm_processor.py     # API 分块校订与回退
│   └── output_quality.py    # API 成品闸门
└── renderer/markdown.py     # Markdown 渲染真值
```

## 成本口径

- **转写与说话人分离**：本地纯 CPU ONNX 运行，**0 元免费**。
- **校订与提炼**：调用大模型产生费用（`api` 按 token 计费，`session` 消耗所在 AI 会话积分）。

## 作者

连漪（Lianyi）

## 许可证

MIT
