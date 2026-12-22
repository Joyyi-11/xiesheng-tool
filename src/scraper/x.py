"""X（Twitter）视频推文音源。

元信息主路走公开的 FxTwitter API（``api.fxtwitter.com``，无需登录态即可拿到
Note Tweet 完整正文、作者信息与精确时间戳），音频下载主路走 ``yt-dlp``
（直接复用 ``bilibili._ytdlp()`` 的探测与坏壳过滤逻辑，优先取音频流）。
任意一侧不可用时互为兜底：FxTwitter 失败时用 ``yt-dlp -J`` 补元信息，
``yt-dlp`` 下载失败时从 FxTwitter 取 MP4 直链下载。

产出的 ``EpisodeInfo`` 与小宇宙、B 站同构（``podcast_name`` = X 作者展示名，
``show_notes`` = 推文完整正文，``source`` = ``x``），后续转录、说话人分离与
校订链路完全复用。
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from src.audio import download_audio as http_download
from src.models.schemas import EpisodeInfo
from src.scraper.bilibili import _ytdlp

logger = logging.getLogger(__name__)

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _UA}

FXTWITTER_API = "https://api.fxtwitter.com"

X_HOST_PATTERN = re.compile(
    r"https?://(?:www\.|mobile\.|m\.)?(?:x\.com|twitter\.com)/",
    re.I,
)
_STATUS_PATTERN = re.compile(
    r"https?://(?:www\.|mobile\.|m\.)?(?:x\.com|twitter\.com)/"
    r"(?P<user>[^/?#]+)/status(?:es)?/(?P<id>\d+)(?:/video/(?P<vidx>\d+))?",
    re.I,
)
_TCO_URL_RE = re.compile(r"https?://t\.co/\S+")

# 下载产物的合法后缀（不含 .wav：那是 convert_to_wav 的产物，拿它当输入会自己覆盖自己）
_AUDIO_SUFFIXES = (".m4a", ".m4s", ".mp4", ".mp3", ".aac", ".opus", ".webm", ".flac")


def is_x_url(url: str) -> bool:
    """链接是否指向 X / Twitter。"""
    return bool(X_HOST_PATTERN.match((url or "").strip()))


def parse_status_url(url: str) -> tuple[str | None, str, int | None] | None:
    """从 X / Twitter 状态链接解析 ``(screen_name, tweet_id, video_index)``。

    ``/i/status/<id>`` 里的占位用户名 ``i`` 会归一为 ``None``。
    匹配不到有效 status ID 时返回 ``None``。
    """
    m = _STATUS_PATTERN.search((url or "").strip())
    if not m:
        return None
    user = (m.group("user") or "").strip()
    screen_name = None if not user or user.lower() == "i" else user
    tweet_id = m.group("id")
    raw_vidx = m.group("vidx")
    video_index: int | None = None
    if raw_vidx is not None:
        try:
            parsed = int(raw_vidx)
        except ValueError:
            parsed = 0
        video_index = parsed if parsed > 0 else None
    return screen_name, tweet_id, video_index


def scrape_episode(url: str) -> EpisodeInfo:
    """解析 X 视频推文链接，返回与小宇宙/B 站同构的 EpisodeInfo。"""
    parsed = parse_status_url(url)
    if parsed is None:
        raise ValueError(
            f"无法从链接解析出 X 推文 ID：{url}"
            "（目前支持 x.com / twitter.com 的 /status/<id> 链接）"
        )

    screen_name, tweet_id, video_index = parsed
    try:
        tweet = _fetch_fxtwitter_tweet(screen_name, tweet_id)
    except Exception as exc:
        logger.warning("FxTwitter 元信息获取失败（%s），回退 yt-dlp", exc)
        canonical_in = _canonical_url(screen_name, tweet_id, video_index, total_videos=1)
        return _scrape_with_ytdlp(canonical_in, tweet_id, video_index)

    videos = _extract_tweet_videos(tweet)
    if not videos:
        raise ValueError("该推文不包含可转录的视频或音频")

    total_videos = len(videos)
    effective_idx = video_index or 1
    if effective_idx > total_videos:
        raise ValueError(
            f"链接里的 /video/{effective_idx} 超出该推文的视频数（共 {total_videos} 个）"
        )

    author = tweet.get("author") or {}
    actual_screen_name = (author.get("screen_name") or screen_name or "").strip()
    podcast_name = (author.get("name") or actual_screen_name or "X").strip()
    full_text = (tweet.get("text") or "").strip()
    title = _extract_title(full_text, tweet_id, effective_idx, total_videos)
    pub_date = _format_pubdate(tweet.get("created_timestamp"))
    canonical = _canonical_url(actual_screen_name, tweet_id, effective_idx, total_videos)

    episode = EpisodeInfo(
        url=canonical,
        title=title,
        podcast_name=podcast_name,
        pub_date=pub_date,
        show_notes=full_text,
        audio_url="",  # X 音频下载走 download_audio()（yt-dlp 主路，MP4 直链兜底）
        source="x",
    )
    logger.info("X 视频：%s（作者 %s，共 %d 个视频）", episode.title, episode.podcast_name, total_videos)
    return episode


def download_audio(url: str, output_dir: Path, stem: str) -> Path:
    """获取 X 视频音频，返回下载到的文件（未转码）。

    主路走 ``yt-dlp``（优先抓纯音频流），失败时回退 FxTwitter MP4 直链下载。
    已存在非空音频文件则直接跳过下载。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = _find_downloaded(output_dir, stem)
    if existing is not None:
        logger.info("X 音频已存在，跳过下载：%s", existing)
        return existing

    try:
        return _download_with_ytdlp(url, output_dir, stem)
    except Exception as exc:
        logger.warning("yt-dlp 下载 X 音频失败（%s），尝试 FxTwitter MP4 直链兜底", exc)

    mp4_url = _resolve_fallback_mp4_url(url)
    logger.info("X 视频 MP4 直链兜底下载：%s", mp4_url)
    return http_download(mp4_url, output_dir, stem=stem, headers=_HEADERS)


def _fetch_fxtwitter_tweet(screen_name: str | None, tweet_id: str) -> dict:
    """调用 FxTwitter 公开接口取推文元信息。"""
    user_seg = screen_name or "i"
    api_url = f"{FXTWITTER_API}/{user_seg}/status/{tweet_id}"
    resp = requests.get(api_url, headers=_HEADERS, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 200 or not isinstance(payload.get("tweet"), dict):
        raise RuntimeError(
            f"FxTwitter 接口返回 {payload.get('code')}：{payload.get('message')}"
        )
    return payload["tweet"]


def _extract_tweet_videos(tweet: dict) -> list[dict]:
    """从推文（及其引用推文）提取视频/GIF 媒体列表。"""
    videos = _collect_videos_from_media(tweet.get("media"))
    if videos:
        return videos
    quote = tweet.get("quote")
    if isinstance(quote, dict):
        return _collect_videos_from_media(quote.get("media"))
    return []


def _collect_videos_from_media(media: object) -> list[dict]:
    if not isinstance(media, dict):
        return []
    all_items = media.get("all")
    if isinstance(all_items, list) and all_items:
        found = [
            item
            for item in all_items
            if isinstance(item, dict) and item.get("type") in ("video", "gif")
        ]
        if found:
            return found
    video_items = media.get("videos")
    if isinstance(video_items, list):
        return [item for item in video_items if isinstance(item, dict)]
    return []


def _extract_title(
    full_text: str,
    tweet_id: str,
    video_index: int | None,
    total_videos: int,
) -> str:
    """从推文正文首行提取标题，清理 t.co 短链与多余空白。"""
    cleaned = _TCO_URL_RE.sub("", full_text or "")
    first_line = ""
    for line in cleaned.splitlines():
        normalized = " ".join(line.split())
        if normalized:
            first_line = normalized
            break
    base = first_line or f"X 视频 {tweet_id}"
    if total_videos > 1 and video_index:
        return f"{base} V{video_index}"
    return base


def _canonical_url(
    screen_name: str | None,
    tweet_id: str,
    video_index: int | None,
    total_videos: int,
) -> str:
    """统一缓存键：去除跟踪 query，单视频归一到 ``/status/<id>``。"""
    user_seg = screen_name or "i"
    base = f"https://x.com/{user_seg}/status/{tweet_id}"
    if total_videos > 1 and video_index:
        return f"{base}/video/{video_index}"
    return base


def _scrape_with_ytdlp(url: str, tweet_id: str, video_index: int | None) -> EpisodeInfo:
    """FxTwitter 不可用时的元信息兜底：调用 ``yt-dlp --dump-single-json``。"""
    cmd = _ytdlp() + ["--dump-single-json", "--no-warnings", "--no-playlist", url]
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
        raise RuntimeError(f"yt-dlp 获取 X 元信息超时：{url}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError("yt-dlp 获取 X 元信息失败：\n" + "\n".join(tail))

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"yt-dlp 返回的元信息 JSON 无法解析：{exc}") from exc

    info = data
    total_videos = 1
    entries = data.get("entries")
    if isinstance(entries, list) and entries:
        valid_entries = [e for e in entries if isinstance(e, dict)]
        total_videos = len(valid_entries)
        effective_idx = video_index or 1
        if effective_idx > total_videos:
            raise ValueError(
                f"链接里的 /video/{effective_idx} 超出该推文的视频数（共 {total_videos} 个）"
            )
        info = valid_entries[effective_idx - 1]

    uploader = (info.get("uploader") or info.get("uploader_id") or "X").strip()
    screen_name = (info.get("uploader_id") or "").strip() or None
    description = (info.get("description") or "").strip()
    raw_title = (info.get("title") or "").strip()
    if raw_title and uploader and raw_title.startswith(f"{uploader} - "):
        raw_title = raw_title[len(uploader) + 3 :].strip()

    show_notes = description or raw_title
    title = _extract_title(
        description or raw_title,
        tweet_id,
        video_index or 1,
        total_videos,
    )
    pub_date = _format_pubdate(info.get("timestamp")) or _format_upload_date(
        info.get("upload_date")
    )
    canonical = _canonical_url(screen_name, tweet_id, video_index or 1, total_videos)

    return EpisodeInfo(
        url=canonical,
        title=title,
        podcast_name=uploader,
        pub_date=pub_date,
        show_notes=show_notes,
        audio_url="",
        source="x",
    )


def _download_with_ytdlp(url: str, output_dir: Path, stem: str) -> Path:
    """主路：交给 yt-dlp 下载最佳音轨。"""
    parsed = parse_status_url(url)
    part = parsed[2] if parsed else None
    cmd = _ytdlp() + [
        "-f",
        "best[ext=mp4][height<=720]/best[ext=mp4]/bestaudio/best",
        "--no-warnings",
        "--newline",
        "-o",
        str(output_dir / f"{stem}.%(ext)s"),
    ]
    cmd += ["--playlist-items", str(part)] if part and part > 1 else ["--no-playlist"]
    cmd.append(url)

    logger.info("X 音频下载中（yt-dlp）：%s", url)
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
        raise RuntimeError(f"yt-dlp 下载超时（30 分钟）：{url}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError("yt-dlp 下载失败：\n" + "\n".join(tail))

    downloaded = _find_downloaded(output_dir, stem)
    if downloaded is None:
        raise RuntimeError(f"yt-dlp 报成功但没找到音频文件：{output_dir / stem}.*")
    logger.info("X 音频已下载：%s（%.1f MB）", downloaded, downloaded.stat().st_size / 1e6)
    return downloaded


def _resolve_fallback_mp4_url(url: str) -> str:
    """从 FxTwitter 挑一个 MP4 直链作音频下载兜底（优先低码率以减少体积）。"""
    parsed = parse_status_url(url)
    if parsed is None:
        raise RuntimeError(f"无法解析 X 链接以提取兜底 MP4：{url}")
    screen_name, tweet_id, video_index = parsed
    tweet = _fetch_fxtwitter_tweet(screen_name, tweet_id)
    videos = _extract_tweet_videos(tweet)
    if not videos:
        raise RuntimeError(f"FxTwitter 未返回视频媒体：{url}")
    idx = min((video_index or 1) - 1, len(videos) - 1)
    item = videos[idx]

    mp4_candidates: list[tuple[int, str]] = []
    for fmt in item.get("formats") or []:
        if not isinstance(fmt, dict):
            continue
        fmt_url = (fmt.get("url") or "").strip()
        container = (fmt.get("container") or "").lower()
        content_type = (fmt.get("content_type") or "").lower()
        if fmt_url and (
            container == "mp4"
            or content_type == "video/mp4"
            or ".mp4" in fmt_url.split("?", 1)[0].lower()
        ):
            bitrate = fmt.get("bitrate")
            score = int(bitrate) if isinstance(bitrate, (int, float)) and bitrate > 0 else 10**9
            mp4_candidates.append((score, fmt_url))

    if mp4_candidates:
        mp4_candidates.sort(key=lambda pair: pair[0])
        return mp4_candidates[0][1]

    direct = (item.get("url") or "").strip()
    if direct:
        return direct
    raise RuntimeError(f"FxTwitter 视频项缺少可下载的 MP4 直链：{url}")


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
