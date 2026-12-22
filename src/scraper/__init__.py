"""音源路由：按链接决定用哪个 scraper（小宇宙 / B 站 / X / YouTube）。

``main.py`` 只 import 这里的 ``scrape_episode``；新增音源改这一个文件，调用方不动。
各 scraper 的返回类型一致（``EpisodeInfo``），差别只在 ``source`` 字段——
它决定 ``main.py`` 的音频取法（小宇宙给直链，B 站/X/YouTube 由各自下载模块处理）。
"""

from src.models.schemas import EpisodeInfo
from src.scraper import bilibili, x, xiaoyuzhou, youtube

SUPPORTED_SOURCES = ("xiaoyuzhou", "bilibili", "x", "youtube")


def is_supported(url: str) -> bool:
    """链接是否属于已接入的音源（只判域名，能否转由各自 scrape_episode 决定）。"""
    text = (url or "").strip()
    return (
        bilibili.is_bilibili_url(text)
        or x.is_x_url(text)
        or youtube.is_youtube_url(text)
        or bool(xiaoyuzhou.EPISODE_URL_PATTERN.search(text))
    )


def scrape_episode(url: str) -> EpisodeInfo:
    """按链接域名分流到对应音源，统一返回 EpisodeInfo。"""
    text = (url or "").strip()
    if bilibili.is_bilibili_url(text):
        return bilibili.scrape_episode(text)
    if x.is_x_url(text):
        return x.scrape_episode(text)
    if youtube.is_youtube_url(text):
        return youtube.scrape_episode(text)
    if xiaoyuzhou.EPISODE_URL_PATTERN.search(text):
        return xiaoyuzhou.scrape_episode(text)
    raise ValueError(
        f"不支持的链接：{url}（目前支持小宇宙单集、B 站单 P 视频、X 视频推文与 YouTube 视频链接）"
    )
