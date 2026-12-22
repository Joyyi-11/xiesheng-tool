"""B 站（哔哩哔哩）视频音源。

音频获取的主路是 B 站公开接口直取，不用外部工具：

    view 接口（拿 cid 与元信息）→ playurl 接口（fnval=16 取 dash 音频流直链）
    → 带 Referer 直接 GET

实测（2026-11-04）：playurl 返回 30216/30232/30280 三档音频流，最高 157 kbps，
带 Referer GET 得 200 与完整文件。直链约两小时有效，但我们拿到就立即下载转码，
不存在过期问题。yt-dlp 只在直取失败时兜底（番剧、课程、互动视频等结构不同的页面，
或 B 站给接口加了签名）——它是可选依赖，缺了不影响主路。

元信息也走 view 接口而非 yt-dlp：``yt-dlp -J`` 会把分 P 名拼进标题
（``总标题 p01 分P名``），不适合直接当产物名。

产出的与小宇宙完全一致：返回 ``EpisodeInfo``（``podcast_name`` = UP 主，
``show_notes`` = 视频简介，``source`` = ``bilibili``），``main.py`` 拿到后走的是
同一条转录 + 说话人分离 + 校订链。

只支持单 P：多 P / 合集的「一次转完」需要把一份链接展开成多期，属于批处理层的改动，
当前用 ``?p=N`` 指定第几个 P。
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from src.audio import download_audio as http_download
from src.models.schemas import EpisodeInfo

logger = logging.getLogger(__name__)

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _UA, "Referer": "https://www.bilibili.com/"}

VIEW_API = "https://api.bilibili.com/x/web-interface/view"
PLAYURL_API = "https://api.bilibili.com/x/player/playurl"

# 域名层面先粗判，具体能不能转由 scrape_episode 解析视频 ID 后再决定（解析不出会给明确报错）。
BILIBILI_HOST_PATTERN = re.compile(r"https?://(?:www\.|m\.)?(?:bilibili\.com|b23\.tv)/", re.I)
_BVID_PATTERN = re.compile(r"(BV[0-9A-Za-z]{10})")
_AID_PATTERN = re.compile(r"/video/av(\d+)", re.I)
_P_PATTERN = re.compile(r"[?&]p=(\d+)", re.I)

# 下载产物的合法后缀（不含 .wav：那是 convert_to_wav 的产物，拿它当输入会自己覆盖自己）
_AUDIO_SUFFIXES = (".m4s", ".m4a", ".mp3", ".aac", ".opus", ".webm", ".flac", ".mp4")

_YTDLP_CACHE: list[str] | None = None


def is_bilibili_url(url: str) -> bool:
    """链接是否指向 B 站（含 b23.tv 短链）。"""
    return bool(BILIBILI_HOST_PATTERN.match((url or "").strip()))


def parse_part_number(url: str) -> int | None:
    """取链接里的 ``?p=N``（分 P 序号），没有则返回 None。"""
    m = _P_PATTERN.search(url or "")
    if not m:
        return None
    try:
        value = int(m.group(1))
    except ValueError:
        return None
    return value if value > 0 else None


def scrape_episode(url: str) -> EpisodeInfo:
    """解析 B 站视频链接，返回与小宇宙同构的 EpisodeInfo。"""
    resolved = _resolve_short_link(url)
    bvid = _find_bvid(resolved)
    aid = None if bvid else _find_aid(resolved)
    if not bvid and aid is None:
        raise ValueError(
            f"无法从链接解析出 B 站视频 ID：{url}"
            "（目前支持 /video/BV… 与 b23.tv 短链；番剧、课程、合集链接尚未支持）"
        )

    data = _fetch_view(bvid=bvid, aid=aid)
    pages = data.get("pages") or []
    total_pages = max(len(pages), 1)
    part = parse_part_number(resolved) or 1
    if part > total_pages:
        raise ValueError(f"链接里的 p={part} 超出该视频的分 P 数（共 {total_pages} P）")

    title = (data.get("title") or "").strip()
    if len(pages) > 1:
        part_name = (pages[part - 1].get("part") or "").strip()
        # 多 P 必须把分 P 名带进标题，否则同一 UP 主的各 P 会撞成同一个产物名。
        title = f"{title} P{part} {part_name}".strip()

    canonical = _canonical_url(data.get("bvid") or bvid, part, total_pages)
    episode = EpisodeInfo(
        url=canonical,
        title=title,
        podcast_name=((data.get("owner") or {}).get("name") or "").strip(),
        pub_date=_format_pubdate(data.get("pubdate")),
        show_notes=(data.get("desc") or "").strip(),
        audio_url="",  # B 站没有稳定可直取的音频直链，下载走 download_audio()
        source="bilibili",
    )
    logger.info(
        "B 站视频：%s（UP 主 %s，共 %d P，本次第 %d P）",
        episode.title, episode.podcast_name, total_pages, part,
    )
    return episode


def download_audio(url: str, output_dir: Path, stem: str) -> Path:
    """取 B 站音频，返回下载到的音频文件（未转码）。

    先按 ``playurl`` 直链下载（主路，无外部依赖），全部直链都失败才回退 yt-dlp。
    ``stem`` 与小宇宙一致（``episode_stem`` 产物名），已存在则跳过下载。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = _find_downloaded(output_dir, stem)
    if existing is not None:
        logger.info("B 站音频已存在，跳过下载：%s", existing)
        return existing

    try:
        stream_urls, quality = _resolve_audio_stream(url)
    except Exception as exc:
        logger.warning("playurl 直取不可用（%s），回退 yt-dlp", exc)
        return _download_with_ytdlp(url, output_dir, stem)

    logger.info("B 站音频直取（playurl %s）", quality)
    last_exc: Exception | None = None
    for stream_url in stream_urls:
        try:
            return http_download(stream_url, output_dir, stem=stem, headers=_HEADERS)
        except Exception as exc:  # 单个 CDN 节点偶发 403/断连，换备用节点
            last_exc = exc
            logger.warning("直链节点下载失败（%s），尝试备用节点", exc)
    logger.warning("全部直链节点均失败（%s），回退 yt-dlp", last_exc)
    return _download_with_ytdlp(url, output_dir, stem)


def _resolve_audio_stream(url: str) -> tuple[list[str], str]:
    """view → cid → playurl，返回（候选直链列表, 音质说明）。"""
    resolved = _resolve_short_link(url)
    bvid = _find_bvid(resolved)
    aid = None if bvid else _find_aid(resolved)
    data = _fetch_view(bvid=bvid, aid=aid)
    pages = data.get("pages") or []
    part = parse_part_number(resolved) or 1
    if not pages or part > len(pages):
        raise RuntimeError(f"取不到第 {part} P 的 cid（共 {len(pages)} P）")

    params = {"cid": pages[part - 1]["cid"], "fnval": 16, "fourk": 0}
    params.update({"bvid": bvid} if bvid else {"aid": aid})
    resp = requests.get(PLAYURL_API, headers=_HEADERS, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"playurl 返回 {payload.get('code')}：{payload.get('message')}")

    streams = ((payload.get("data") or {}).get("dash") or {}).get("audio") or []
    if not streams:
        raise RuntimeError("playurl 未返回 dash 音频流（番剧/课程/互动视频，或需登录态）")
    # 取带宽最高的那档：ASR 对 64k/192k 不敏感，但没有理由主动降质。
    best = max(streams, key=lambda a: a.get("bandwidth") or 0)
    candidates = [best.get("baseUrl") or ""] + list(best.get("backupUrl") or [])
    candidates = [u for u in candidates if u]
    if not candidates:
        raise RuntimeError("dash 音频流缺 baseUrl 与 backupUrl")
    quality = f"id={best.get('id')} {(best.get('bandwidth') or 0) // 1000}kbps"
    return candidates, quality


def _download_with_ytdlp(url: str, output_dir: Path, stem: str) -> Path:
    """兜底路径：交给 yt-dlp 下载（它自己处理签名、分段与续传）。"""
    part = parse_part_number(url)
    cmd = _ytdlp() + [
        "-f", "bestaudio/best",
        "--no-warnings", "--newline",
        "-o", str(output_dir / f"{stem}.%(ext)s"),
    ]
    # 多 P 必须用 --playlist-items 明确挑 P：B 站多 P 链接上 --no-playlist 会固定取 P1。
    cmd += ["--playlist-items", str(part)] if part and part > 1 else ["--no-playlist"]
    cmd.append(url)

    logger.info("B 站音频下载中（yt-dlp 兜底）：%s", url)
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=1800,
            encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"yt-dlp 下载超时（30 分钟）：{url}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError("yt-dlp 下载失败：\n" + "\n".join(tail))

    downloaded = _find_downloaded(output_dir, stem)
    if downloaded is None:
        raise RuntimeError(f"yt-dlp 报成功但没找到音频文件：{output_dir / stem}.*")
    logger.info("B 站音频已下载：%s（%.1f MB）", downloaded, downloaded.stat().st_size / 1e6)
    return downloaded


def _ytdlp() -> list[str]:
    """定位真正能跑起来的 yt-dlp，返回调用前缀（可执行文件或 ``python -m yt_dlp``）。

    逐个试跑 ``--version`` 而不是「找到就用」：本机 WinGet 装的那个是坏壳
    （``Could not load PyInstaller's embedded PKG archive``），直接调用会让人误以为
    是 B 站解析失败。优先级：环境变量 ``XIESHENG_YTDLP`` > 项目内 ``tools/bin/yt-dlp.exe``
    > PATH > 当前解释器的 ``yt_dlp`` 模块。仅在直取失败时才会被调用。
    """
    global _YTDLP_CACHE
    if _YTDLP_CACHE is not None:
        return _YTDLP_CACHE

    local = Path(__file__).resolve().parents[2] / "tools" / "bin" / "yt-dlp.exe"
    candidates: list[list[str]] = []
    env = os.environ.get("XIESHENG_YTDLP")
    if env:
        candidates.append([env])
    if local.exists():
        candidates.append([str(local)])
    found = shutil.which("yt-dlp")
    if found:
        candidates.append([found])
    candidates.append([sys.executable, "-m", "yt_dlp"])

    problems: list[str] = []
    for cmd in candidates:
        try:
            probe = subprocess.run(
                cmd + ["--version"], capture_output=True, text=True, timeout=120,
                encoding="utf-8", errors="replace",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            problems.append(f"{' '.join(cmd)}（{exc}）")
            continue
        if probe.returncode == 0 and probe.stdout.strip():
            logger.info("使用 yt-dlp：%s（%s）", " ".join(cmd), probe.stdout.strip())
            _YTDLP_CACHE = cmd
            return cmd
        problems.append(f"{' '.join(cmd)}（退出码 {probe.returncode}）")

    raise RuntimeError(
        "playurl 直取失败，且找不到可用的 yt-dlp 兜底。把官方单文件 exe 放到 "
        f"{local}，或 pip install yt-dlp，或用环境变量 XIESHENG_YTDLP 指定路径。"
        + ("已尝试：" + "；".join(problems) if problems else "")
    )


def _resolve_short_link(url: str) -> str:
    """b23.tv 短链展开成真实地址（跟随跳转，不读正文）。"""
    if "b23.tv" not in (url or ""):
        return url
    try:
        resp = requests.head(url, headers=_HEADERS, allow_redirects=True, timeout=15)
        if resp.url and "bilibili.com" in resp.url:
            return resp.url
        # 个别短链只对 GET 跳转
        resp = requests.get(url, headers=_HEADERS, allow_redirects=True, timeout=15)
        if resp.url:
            return resp.url
    except requests.RequestException as exc:
        raise RuntimeError(f"展开 B 站短链失败：{url}（{exc}）") from exc
    return url


def _fetch_view(bvid: str | None = None, aid: int | None = None) -> dict:
    """调公开 view 接口取元信息（无需登录态；失效/私密视频返回非 0 code）。"""
    params = {"bvid": bvid} if bvid else {"aid": aid}
    resp = requests.get(VIEW_API, headers=_HEADERS, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(
            f"B 站 view 接口返回 {payload.get('code')}：{payload.get('message')}"
            "（视频可能已删除、仅限会员/私密，或需要登录态）"
        )
    return payload["data"]


def _find_bvid(url: str) -> str | None:
    m = _BVID_PATTERN.search(url or "")
    return m.group(1) if m else None


def _find_aid(url: str) -> int | None:
    m = _AID_PATTERN.search(url or "")
    return int(m.group(1)) if m else None


def _canonical_url(bvid: str, part: int, total_pages: int) -> str:
    """统一缓存键：短链与不同形式的链接都要落到同一个地址上。"""
    base = f"https://www.bilibili.com/video/{bvid}"
    return f"{base}?p={part}" if total_pages > 1 else base


def _format_pubdate(value) -> str:
    """unix 时间戳 → 中国时区的 YYYY-MM-DD（B 站 pubdate 无时区，按东八区解读）。"""
    try:
        ts = int(value)
    except (TypeError, ValueError):
        return ""
    if ts <= 0:
        return ""
    china_tz = timezone(timedelta(hours=8))
    return datetime.fromtimestamp(ts, tz=china_tz).strftime("%Y-%m-%d")


def _find_downloaded(output_dir: Path, stem: str) -> Path | None:
    """找已下载的音频文件（排除未完成的 .part 与 convert_to_wav 产出的 .wav）。"""
    for path in output_dir.glob(f"{stem}.*"):
        if path.suffix.lower() in _AUDIO_SUFFIXES and path.stat().st_size > 0:
            return path
    return None
