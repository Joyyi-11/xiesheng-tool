"""LongCut 风格免费本地同屏阅读播放器（``xiesheng --view``）。"""

from src.viewer.server import start_viewer
from src.viewer.timeline import (
    align_markdown_to_timeline,
    build_initial_timeline,
    detect_media_and_embed,
    ensure_timeline_for_md,
)

__all__ = [
    "align_markdown_to_timeline",
    "build_initial_timeline",
    "detect_media_and_embed",
    "ensure_timeline_for_md",
    "start_viewer",
]
