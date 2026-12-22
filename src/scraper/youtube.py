"""YouTube 视频音源（含严格分级「字幕优先」快车道）。

元信息与音频/字幕下载均复用 ``yt-dlp``（通过 ``src.scraper.bilibili._ytdlp`` 探测可执行文件）：
- Level 1（人工字幕直用）：存在中文或英文人工字幕轨 → 直接使用，跳过下载/ASR；
- Level 2（英文自动字幕严格放行）：仅当无人工字幕、非多人访谈且通过覆盖率/词数/断层质检时放行；
- Level 3（中文自动字幕 & 多人访谈）：一律回退本地 Qwen3-ASR。
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from src.diarization.speaker_resolver import parse_roster_with_roles
from src.models.schemas import EpisodeInfo, TranscriptResult
from src.scraper.bilibili import _ytdlp

logger = logging.getLogger(__name__)

YOUTUBE_HOST_PATTERN = re.compile(
    r"https?://(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be)/",
    re.I,
)
_VIDEO_ID_RE = re.compile(r"^[0-9A-Za-z_-]{11}$")
_PATH_ID_RE = re.compile(r"^/(?:shorts|live|embed)/([0-9A-Za-z_-]{11})(?:[/?#]|$)")

# 下载产物的合法后缀（不含 .wav：那是 convert_to_wav 的产物，拿它当输入会自己覆盖自己）
_AUDIO_SUFFIXES = (".m4a", ".webm", ".opus", ".mp3", ".aac", ".flac", ".mp4", ".m4s")

# 字幕语言优先级
_MANUAL_ZH_LANGS = ("zh-Hans", "zh-CN", "zh", "zh-Hant", "zh-TW")
_MANUAL_EN_LANGS = ("en-orig", "en", "en-US", "en-GB")
_AUTO_EN_LANGS = ("en-orig", "en")

_MULTI_SPEAKER_RE = re.compile(
    r"(?:\b(?:interview|podcast|conversation\s+with|chat\s+with|talk\s+with|ft\.|feat\.|q&a|vs\.?|panel|roundtable)\b"
    r"|对话|对谈|访谈|圆桌|专访|主持人|嘉宾|主播)",
    re.I,
)
_VTT_TIME_RE = re.compile(
    r"(?P<sh>\d{2}):(?P<sm>\d{2}):(?P<ss>\d{2}\.\d{3})\s*-->\s*(?P<eh>\d{2}):(?P<em>\d{2}):(?P<es>\d{2}\.\d{3})"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")


def is_youtube_url(url: str) -> bool:
    """链接是否指向 YouTube / youtu.be。"""
    return bool(YOUTUBE_HOST_PATTERN.match((url or "").strip()))


def parse_video_id(url: str) -> str | None:
    """从 YouTube 各类链接中提取 11 位视频 ID（watch / youtu.be / shorts / live / embed）。"""
    text = (url or "").strip()
    if not is_youtube_url(text):
        return None
    parts = urlsplit(text)
    host = (parts.netloc or "").lower()
    path = parts.path or ""

    if host.endswith("youtu.be"):
        seg = path.lstrip("/").split("/", 1)[0]
        return seg if _VIDEO_ID_RE.match(seg) else None

    if path == "/watch":
        v = (parse_qs(parts.query).get("v") or [""])[0].strip()
        return v if _VIDEO_ID_RE.match(v) else None

    m = _PATH_ID_RE.match(path)
    if m:
        return m.group(1)
    return None


def canonical_url(video_id: str) -> str:
    """统一归一为 ``https://www.youtube.com/watch?v=<id>``，供缓存键使用。"""
    return f"https://www.youtube.com/watch?v={video_id}"


def scrape_episode(url: str) -> EpisodeInfo:
    """解析 YouTube 视频链接，返回与小宇宙/B 站/X 同构的 EpisodeInfo。"""
    video_id = parse_video_id(url)
    if not video_id:
        raise ValueError(f"无法从链接解析 YouTube 视频 ID：{url}")

    canonical = canonical_url(video_id)
    cmd = _ytdlp() + ["--dump-single-json", "--no-warnings", "--no-playlist", canonical]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"yt-dlp 获取 YouTube 元信息超时：{canonical}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError("yt-dlp 获取 YouTube 元信息失败：\n" + "\n".join(tail))

    try:
        info = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"yt-dlp 返回的元信息 JSON 无法解析：{exc}") from exc

    if not isinstance(info, dict):
        raise RuntimeError("yt-dlp 返回的 YouTube 元信息格式异常")

    title = (info.get("title") or "").strip() or f"YouTube_{video_id}"
    podcast_name = (
        info.get("channel") or info.get("uploader") or info.get("uploader_id") or "YouTube"
    ).strip()
    show_notes = (info.get("description") or "").strip()
    pub_date = _format_upload_date(info.get("upload_date")) or _format_pubdate(info.get("timestamp"))

    raw_subs = info.get("subtitles") if isinstance(info.get("subtitles"), dict) else {}
    raw_auto = info.get("automatic_captions") if isinstance(info.get("automatic_captions"), dict) else {}
    duration_sec = float(info.get("duration") or 0.0)
    metadata = {
        "video_id": video_id,
        "duration": duration_sec,
        "subtitles": sorted(str(k) for k in raw_subs.keys()),
        "automatic_captions": sorted(str(k) for k in raw_auto.keys()),
    }

    episode = EpisodeInfo(
        url=canonical,
        title=title,
        podcast_name=podcast_name,
        pub_date=pub_date,
        show_notes=show_notes,
        audio_url="",  # YouTube 音频下载走 download_audio()（yt-dlp bestaudio）
        source="youtube",
        metadata=metadata,
    )
    logger.info("YouTube 视频：%s（频道 %s）", episode.title, episode.podcast_name)
    return episode


def is_likely_multi_speaker(
    title: str,
    show_notes: str = "",
    *,
    expected_speakers: int | None = None,
) -> bool:
    """根据标题、简介与花名册保守判断是否为多人访谈/对谈。"""
    if expected_speakers is not None and expected_speakers >= 2:
        return True
    combined = f"{title or ''}\n{show_notes or ''}"
    if _MULTI_SPEAKER_RE.search(combined):
        return True
    if show_notes:
        roster = parse_roster_with_roles(show_notes)
        if len(roster) >= 2:
            return True
    return False


def _pick_lang(available: list[str] | set[str] | dict, preferred: tuple[str, ...]) -> str | None:
    keys = list(available.keys()) if isinstance(available, dict) else list(available)
    key_set = set(keys)
    for lang in preferred:
        if lang in key_set:
            return lang
    lower_map = {k.lower(): k for k in keys}
    for lang in preferred:
        if lang.lower() in lower_map:
            return lower_map[lang.lower()]
    return None


def select_subtitle_track(
    metadata: dict,
    *,
    title: str = "",
    show_notes: str = "",
    expected_speakers: int | None = None,
) -> dict | None:
    """按严格分级策略挑选字幕轨。

    - Level 1：人工字幕（中/英优先）直用；
    - Level 2：无人工字幕时，英文自动字幕仅限单人视频；
    - Level 3：中文自动字幕及多人访谈一律返回 ``None``（回退本地 Qwen3 ASR）。
    """
    manual = metadata.get("subtitles") or []
    auto = metadata.get("automatic_captions") or []

    lang = _pick_lang(manual, _MANUAL_ZH_LANGS) or _pick_lang(manual, _MANUAL_EN_LANGS)
    if lang:
        return {"kind": "manual", "lang": lang}

    auto_en = _pick_lang(auto, _AUTO_EN_LANGS)
    if auto_en and not is_likely_multi_speaker(title, show_notes, expected_speakers=expected_speakers):
        return {"kind": "auto", "lang": auto_en}

    return None


def _clean_caption_text(text: str) -> str:
    t = _VTT_TAG_RE.sub("", text or "")
    t = t.replace("\u200b", "").replace("\n", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_json3_subtitles(raw_json: str) -> list[dict]:
    """解析 YouTube ``json3`` 字幕为自然段 ``[{start_time, end_time, text}]``。"""
    data = json.loads(raw_json)
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list):
        return []

    raw_items: list[dict] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        segs = ev.get("segs")
        if not isinstance(segs, list):
            continue
        text = _clean_caption_text("".join(str(s.get("utf8", "")) for s in segs if isinstance(s, dict)))
        if not text:
            continue
        start_ms = float(ev.get("tStartMs", 0.0))
        dur_ms = float(ev.get("dDurationMs", 0.0))
        start_s = start_ms / 1000.0
        end_s = (start_ms + max(dur_ms, 500.0)) / 1000.0
        if raw_items and raw_items[-1]["text"] == text:
            raw_items[-1]["end_time"] = max(raw_items[-1]["end_time"], round(end_s, 3))
            continue
        raw_items.append({"start_time": round(start_s, 3), "end_time": round(end_s, 3), "text": text})
    return _merge_caption_segments(raw_items)


def _to_sec(h: str, m: str, s: str) -> float:
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_vtt_subtitles(raw_vtt: str) -> list[dict]:
    """解析 WebVTT 字幕为自然段（去滚屏重复行与内联时间标签）。"""
    blocks = re.split(r"\r?\n\r?\n", raw_vtt or "")
    raw_items: list[dict] = []
    prev_text = ""
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE", "Kind:", "Language:")):
            continue
        time_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if time_idx is None:
            continue
        m = _VTT_TIME_RE.search(lines[time_idx])
        if not m:
            continue
        st = _to_sec(m.group("sh"), m.group("sm"), m.group("ss"))
        ed = _to_sec(m.group("eh"), m.group("em"), m.group("es"))
        body_lines = [_clean_caption_text(ln) for ln in lines[time_idx + 1 :]]
        body_lines = [ln for ln in body_lines if ln]
        if not body_lines:
            continue
        # YouTube 自动 VTT 常在下一条重复上一行，仅保留新增行
        if len(body_lines) >= 2 and prev_text and body_lines[0] == prev_text:
            text = " ".join(body_lines[1:]).strip()
        else:
            text = " ".join(body_lines).strip()
        if not text or text == prev_text:
            continue
        prev_text = body_lines[-1]
        raw_items.append({"start_time": round(st, 3), "end_time": round(max(ed, st + 0.3), 3), "text": text})
    return _merge_caption_segments(raw_items)


def _merge_caption_segments(items: list[dict], *, max_chars: int = 160, max_gap: float = 1.5) -> list[dict]:
    """把碎字幕条适度合并成便于阅读和句级对齐的句段。"""
    if not items:
        return []
    merged: list[dict] = []
    for item in items:
        text = item["text"].strip()
        if not text:
            continue
        st, ed = float(item["start_time"]), float(item["end_time"])
        if (
            merged
            and st - merged[-1]["end_time"] <= max_gap
            and len(merged[-1]["text"]) + len(text) + 1 <= max_chars
            and not merged[-1]["text"].endswith(("。", "！", "？", ".", "!", "?"))
        ):
            sep = "" if _is_cjk(merged[-1]["text"][-1]) and _is_cjk(text[0]) else " "
            merged[-1]["text"] += sep + text
            merged[-1]["end_time"] = max(merged[-1]["end_time"], ed)
        else:
            merged.append({"start_time": round(st, 3), "end_time": round(ed, 3), "text": text})
    return merged


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def check_auto_subtitle_quality(segments: list[dict], duration_sec: float) -> tuple[bool, str]:
    """英文自动字幕放行质检：覆盖率、词数密度、最大连续断层。"""
    if not segments:
        return False, "字幕为空"
    full_text = " ".join(s.get("text", "") for s in segments).strip()
    words = re.findall(r"[A-Za-z0-9']+", full_text)

    if duration_sec and duration_sec > 0:
        min_words = max(15, int((duration_sec / 60.0) * 35))
        if len(words) < min_words:
            return False, f"英文词数偏少（{len(words)} < {min_words}）"

        intervals = sorted((float(s["start_time"]), float(s["end_time"])) for s in segments)
        merged_iv: list[tuple[float, float]] = []
        for st, ed in intervals:
            if ed <= st:
                continue
            if merged_iv and st <= merged_iv[-1][1]:
                merged_iv[-1] = (merged_iv[-1][0], max(merged_iv[-1][1], ed))
            else:
                merged_iv.append((st, ed))
        covered = sum(ed - st for st, ed in merged_iv)
        cov_ratio = covered / duration_sec
        span_ratio = (merged_iv[-1][1] - merged_iv[0][0]) / duration_sec if merged_iv else 0.0
        if cov_ratio < 0.70 and span_ratio < 0.75:
            return False, f"字幕覆盖率不足（active={cov_ratio:.0%}, span={span_ratio:.0%}）"

        max_gap = max(
            (merged_iv[i][0] - merged_iv[i - 1][1] for i in range(1, len(merged_iv))),
            default=0.0,
        )
        gap_limit = max(90.0, duration_sec * 0.25)
        if max_gap > gap_limit:
            return False, f"字幕存在过长空白断层（{max_gap:.0f}s > {gap_limit:.0f}s）"
    elif len(words) < 15:
        return False, f"英文词数偏少（{len(words)} < 15）"

    return True, "ok"


def fetch_youtube_subtitles(
    episode: EpisodeInfo,
    output_dir: Path,
    safe_name: str,
    *,
    force_asr: bool = False,
    expected_speakers: int | None = None,
) -> tuple[TranscriptResult | None, str]:
    """尝试走 YouTube 严格分级字幕快车道；不命中或未过质检则返回 ``(None, reason)``。"""
    if force_asr:
        return None, "force-asr"
    metadata = episode.metadata or {}
    track = select_subtitle_track(
        metadata,
        title=episode.title,
        show_notes=episode.show_notes,
        expected_speakers=expected_speakers,
    )
    if track is None:
        return None, "无符合分级标准的字幕轨（回退本地 Qwen3-ASR）"

    sub_dir = output_dir / ".work" / safe_name / "subs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    kind = track["kind"]
    lang = track["lang"]
    sub_flag = "--write-subs" if kind == "manual" else "--write-auto-subs"
    out_tpl = str(sub_dir / "cap.%(ext)s")
    cmd = _ytdlp() + [
        "--skip-download",
        sub_flag,
        "--sub-langs",
        lang,
        "--sub-format",
        "json3/vtt/best",
        "--no-warnings",
        "--no-playlist",
        "-o",
        out_tpl,
        episode.url,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=90,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return None, "下载字幕超时（回退本地 Qwen3-ASR）"
    if proc.returncode != 0:
        return None, f"下载字幕失败（{lang}，回退本地 Qwen3-ASR）"

    json3_files = sorted(sub_dir.glob("cap*.json3"))
    vtt_files = sorted(sub_dir.glob("cap*.vtt"))
    segments: list[dict] = []
    if json3_files:
        segments = parse_json3_subtitles(json3_files[0].read_text(encoding="utf-8", errors="replace"))
    elif vtt_files:
        segments = parse_vtt_subtitles(vtt_files[0].read_text(encoding="utf-8", errors="replace"))
    else:
        return None, "yt-dlp 未落盘可用字幕文件（回退本地 Qwen3-ASR）"

    if not segments:
        return None, "字幕解析结果为空（回退本地 Qwen3-ASR）"

    duration_sec = float(metadata.get("duration") or 0.0)
    if duration_sec <= 0:
        duration_sec = float(segments[-1]["end_time"])

    if kind == "auto":
        ok, reason = check_auto_subtitle_quality(segments, duration_sec)
        if not ok:
            return None, f"英文自动字幕未过质检：{reason}（回退本地 Qwen3-ASR）"

    for seg in segments:
        seg.setdefault("speaker", "SPEAKER_00")

    raw_text = "\n".join(s["text"] for s in segments if s.get("text"))
    result = TranscriptResult(
        raw_text=raw_text,
        segments=segments,
        duration_sec=duration_sec,
        cost_yuan=0.0,
    )
    label = f"人工字幕/{lang}" if kind == "manual" else f"英文自动字幕(过质检)/{lang}"
    return result, label


def download_audio(url: str, output_dir: Path, stem: str) -> Path:
    """下载 YouTube 视频最佳音轨（已有同名非空音轨直接复用）。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = _find_downloaded(output_dir, stem)
    if existing is not None:
        logger.info("复用已存在的 YouTube 音频：%s", existing)
        return existing

    video_id = parse_video_id(url)
    target = canonical_url(video_id) if video_id else (url or "").strip()
    cmd = _ytdlp() + [
        "-f",
        "bestaudio/best",
        "--no-warnings",
        "--no-playlist",
        "--newline",
        "-o",
        str(output_dir / f"{stem}.%(ext)s"),
        target,
    ]
    logger.info("YouTube 音频下载中（yt-dlp）：%s", target)
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"yt-dlp 下载 YouTube 音频超时（30 分钟）：{target}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError("yt-dlp 下载 YouTube 音频失败：\n" + "\n".join(tail))

    downloaded = _find_downloaded(output_dir, stem)
    if downloaded is None:
        raise RuntimeError(f"yt-dlp 报成功但没找到音频文件：{output_dir / stem}.*")
    logger.info("YouTube 音频已下载：%s（%.1f MB）", downloaded, downloaded.stat().st_size / 1e6)
    return downloaded


def _format_pubdate(value) -> str:
    """unix 时间戳 → 中国时区的 YYYY-MM-DD。"""
    try:
        ts = int(value)
    except (TypeError, ValueError):
        return ""
    if ts <= 0:
        return ""
    china_tz = timezone(timedelta(hours=8))
    return datetime.fromtimestamp(ts, tz=china_tz).strftime("%Y-%m-%d")


def _format_upload_date(value) -> str:
    """yt-dlp ``YYYYMMDD`` → ``YYYY-MM-DD``。"""
    text = str(value or "").strip()
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return ""


def _find_downloaded(output_dir: Path, stem: str) -> Path | None:
    """找已下载的音频/视频文件（排除未完成的 .part 与 convert_to_wav 产出的 .wav）。"""
    for path in output_dir.glob(f"{stem}.*"):
        if path.suffix.lower() in _AUDIO_SUFFIXES and path.stat().st_size > 0:
            return path
    return None
