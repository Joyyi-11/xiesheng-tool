"""本地音视频文件一等入口（``xiesheng --file <path>``）。

覆盖本地录音、课程、付费音频等长尾来源，与小宇宙 / B 站 / X / YouTube
产出同构的 ``EpisodeInfo``，直接复用 Phase A → Phase B → ``--view`` 完整链路。
"""

from __future__ import annotations

import logging
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.audio import convert_to_wav
from src.models.schemas import EpisodeInfo

logger = logging.getLogger(__name__)

SUPPORTED_LOCAL_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".aac",
        ".opus",
        ".mp4",
        ".mkv",
        ".mov",
        ".webm",
        ".flv",
    }
)


def build_local_episode(
    file_path: str | Path,
    *,
    title: str | None = None,
    source_name: str | None = None,
) -> EpisodeInfo:
    """校验本地音视频文件并构造 ``EpisodeInfo``。"""
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"找不到本地音视频文件：{path}")
    if not path.is_file():
        raise ValueError(f"--file 路径不是普通文件：{path}")
    if path.stat().st_size <= 0:
        raise ValueError(f"本地音视频文件为空：{path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_LOCAL_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_LOCAL_EXTENSIONS))
        raise ValueError(f"不支持的本地文件格式 {ext!r}（支持：{supported}）")

    resolved = path.resolve()
    china_tz = timezone(timedelta(hours=8))
    pub_date = datetime.fromtimestamp(resolved.stat().st_mtime, tz=china_tz).strftime("%Y-%m-%d")

    return EpisodeInfo(
        url=f"file://{resolved.as_posix()}",
        title=(title or "").strip() or resolved.stem,
        podcast_name=(source_name or "").strip() or "本地文件",
        pub_date=pub_date,
        show_notes="",
        audio_url=str(resolved),
        source="local",
        metadata={"local_media_path": str(resolved)},
    )


def is_pcm16_16k_mono_wav(path: Path) -> bool:
    """判断文件是否已经是 16kHz / 单声道 / 16-bit PCM WAV。"""
    if path.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == 16000
                and wf.getcomptype() == "NONE"
            )
    except Exception:
        return False


def prepare_local_wav(local_path: str | Path, output_dir: Path, stem: str) -> Path:
    """准备 16kHz 单声道 WAV；已是合规 WAV 时直接复用原文件，不改动原文件。"""
    src = Path(local_path).resolve()
    if is_pcm16_16k_mono_wav(src):
        logger.info("本地文件已是 16kHz 单声道 PCM WAV，直接复用：%s", src)
        return src
    return convert_to_wav(src, output_dir, stem=stem)
