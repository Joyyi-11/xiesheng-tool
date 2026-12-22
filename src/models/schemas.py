from dataclasses import dataclass, field


@dataclass
class EpisodeInfo:
    """Episode metadata scraped from the source page (小宇宙 / B 站 / X / YouTube)."""
    url: str
    title: str
    podcast_name: str
    pub_date: str
    show_notes: str
    audio_url: str
    cover_url: str | None = None
    # 音源标识：xiaoyuzhou 的 audio_url 是可直取直链；bilibili / x / youtube 没有稳定直链，
    # 下载由各自 scraper 模块完成（见 main._fetch_audio）；local 表示本地音视频文件。
    source: str = "xiaoyuzhou"
    # 可选扩展元数据（如 YouTube 字幕轨清单、时长、本地媒体路径等），默认空字典保持兼容。
    metadata: dict = field(default_factory=dict)


@dataclass
class TranscriptResult:
    """Result from ASR transcription."""
    raw_text: str
    segments: list[dict]  # [{"text": ..., "start_time": ..., "end_time": ...}]
    duration_sec: float
    cost_yuan: float = 0.0


@dataclass
class TermDef:
    """A term/concept definition attached to a key point (rendered as an indented sub-item)."""
    term: str
    desc: str = ""


@dataclass
class KeyPoint:
    """A single core viewpoint with supporting evidence and an optional verbatim quote."""
    point: str
    evidence: str
    quote: str = ""  # optional verbatim quote from the transcript (忠实原文，渲染为行内直角引号)
    terms: list[TermDef] = field(default_factory=list)  # 观点内特有术语的就近解释
    anchor: str = ""  # 回标锚点：该观点在原文转录区逐字出现的支撑句/短语（L3 提炼时给出）


@dataclass
class Keyword:
    """A single keyword with a short explanation."""
    key: str
    desc: str = ""


@dataclass
class QuestionItem:
    """A curated question + direct-answer for the 问题与思考 section.

    The answer must directly resolve the question (no trailing new question
    thrown back at the reader) and state any referenced speaker's name + role
    on first mention.
    """
    question: str
    answer: str = ""
    anchor: str = ""  # 回标锚点：该问题在原文转录区逐字出现的支撑句/短语（L3 提炼时给出）


@dataclass
class OutputDoc:
    """Final structured output document."""
    title: str
    podcast_name: str
    pub_date: str
    show_notes: str
    key_points: list[KeyPoint]
    full_text: str = ""  # cleaned and formatted full transcript (Markdown)
    speaker_intro: str = ""  # speaker introduction from Show Notes (Markdown)
    keywords: list[Keyword] = field(default_factory=list)
    summary: str = ""  # 2-3 sentence episode summary
    questions: list[QuestionItem] = field(default_factory=list)  # curated Q&A for reflection
    costs: dict = field(default_factory=dict)  # {"transcription": 0.0, "llm": 0.0}
    timings: dict = field(default_factory=dict)  # {"scrape": 0, "transcribe": 0, "process": 0}
    warnings: list[str] = field(default_factory=list)  # non-fatal quality degradation markers
