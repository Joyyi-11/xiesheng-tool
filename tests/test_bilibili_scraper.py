"""B 站音源：元信息解析、分 P 处理、下载路由与音源分流。

全部离线：网络调用一律 monkeypatch 成假响应，断言的是解析与分流逻辑。
"""

import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from src import scraper
from src.scraper import bilibili


class _Resp:
    """假的 requests 响应：只实现被用到的两个方法。"""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _view_payload(**overrides):
    data = {
        "bvid": "BV1i24P6rEmt",
        "title": "大家好，这里是 DeepSeek Harness，正式入驻 B 站！",
        "pubdate": 1793606400,
        "desc": "认识一下 DeepSeek Harness 创造模式。",
        "owner": {"name": "DeepSeekHarness"},
        "pages": [
            {"page": 1, "cid": 43268835828, "part": "创造模式-中文版", "duration": 100},
            {"page": 2, "cid": 43268835829, "part": "Creator Mode-EN Version", "duration": 100},
        ],
    }
    data.update(overrides)
    return {"code": 0, "message": "OK", "data": data}


def _patch_view(monkeypatch, payload):
    def fake_get(url, **kwargs):
        assert url == bilibili.VIEW_API
        return _Resp(payload)

    monkeypatch.setattr(bilibili.requests, "get", fake_get)


class TestUrlDetection:
    def test_bilibili_urls(self):
        for url in (
            "https://www.bilibili.com/video/BV1i24P6rEmt",
            "https://m.bilibili.com/video/BV1i24P6rEmt",
            "https://b23.tv/abcdefg",
        ):
            assert bilibili.is_bilibili_url(url), url

    def test_other_urls_rejected(self):
        for url in (
            "https://www.xiaoyuzhoufm.com/episode/abc123",
            "https://example.com/video/BV1i24P6rEmt",
            "",
        ):
            assert not bilibili.is_bilibili_url(url), url

    def test_parse_part_number(self):
        assert bilibili.parse_part_number("https://www.bilibili.com/video/BV1x?p=2") == 2
        assert bilibili.parse_part_number("https://www.bilibili.com/video/BV1x?from=x&p=3") == 3
        assert bilibili.parse_part_number("https://www.bilibili.com/video/BV1x") is None
        assert bilibili.parse_part_number("https://www.bilibili.com/video/BV1x?p=0") is None


class TestScrapeEpisode:
    def test_single_part_metadata(self, monkeypatch):
        payload = _view_payload(
            pages=[{"page": 1, "cid": 1, "part": "", "duration": 200}]
        )
        _patch_view(monkeypatch, payload)
        ep = bilibili.scrape_episode("https://www.bilibili.com/video/BV1i24P6rEmt")

        assert ep.title == "大家好，这里是 DeepSeek Harness，正式入驻 B 站！"
        assert ep.podcast_name == "DeepSeekHarness"
        assert ep.pub_date == "2026-11-02"
        assert ep.show_notes == "认识一下 DeepSeek Harness 创造模式。"
        assert ep.source == "bilibili"
        assert ep.audio_url == ""  # B 站不给直链，改由 download_audio 负责
        assert ep.url == "https://www.bilibili.com/video/BV1i24P6rEmt"

    def test_multi_part_defaults_to_p1(self, monkeypatch):
        _patch_view(monkeypatch, _view_payload())
        ep = bilibili.scrape_episode("https://www.bilibili.com/video/BV1i24P6rEmt")
        # 多 P 必须把分 P 名带进标题，否则同一 UP 主的各 P 会撞成同一个产物名
        assert ep.title.endswith("P1 创造模式-中文版")
        assert ep.url.endswith("?p=1")

    def test_multi_part_explicit_p(self, monkeypatch):
        _patch_view(monkeypatch, _view_payload())
        ep = bilibili.scrape_episode("https://www.bilibili.com/video/BV1i24P6rEmt?p=2")
        assert ep.title.endswith("P2 Creator Mode-EN Version")
        assert ep.url.endswith("?p=2")

    def test_part_out_of_range(self, monkeypatch):
        _patch_view(monkeypatch, _view_payload())
        with pytest.raises(ValueError, match="超出该视频的分 P 数"):
            bilibili.scrape_episode("https://www.bilibili.com/video/BV1i24P6rEmt?p=9")

    def test_api_error_is_loud(self, monkeypatch):
        _patch_view(monkeypatch, {"code": -404, "message": "啥都木有"})
        with pytest.raises(RuntimeError, match="-404"):
            bilibili.scrape_episode("https://www.bilibili.com/video/BV1i24P6rEmt")

    def test_unparsable_url(self, monkeypatch):
        with pytest.raises(ValueError, match="无法从链接解析出 B 站视频 ID"):
            bilibili.scrape_episode("https://www.bilibili.com/read/cv123456")

    def test_search_video_uses_canonical_url(self, monkeypatch):
        """含多余 query 的链接要落到同一个缓存键上。"""
        _patch_view(monkeypatch, _view_payload(pages=[{"page": 1, "cid": 1, "part": ""}]))
        ep = bilibili.scrape_episode(
            "https://www.bilibili.com/video/BV1i24P6rEmt?spm_id_from=333.999&vd_source=abc"
        )
        assert ep.url == "https://www.bilibili.com/video/BV1i24P6rEmt"


class TestPubDate:
    def test_unix_to_china_date(self):
        ts = int(datetime(2026, 11, 2, 12, 0, tzinfo=timezone(timedelta(hours=8))).timestamp())
        assert bilibili._format_pubdate(ts) == "2026-11-02"

    def test_missing_or_bad_value(self):
        assert bilibili._format_pubdate(None) == ""
        assert bilibili._format_pubdate(0) == ""
        assert bilibili._format_pubdate("oops") == ""


class TestDownloadRouting:
    def test_playurl_first(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bilibili, "_find_downloaded", lambda d, s: None)
        monkeypatch.setattr(
            bilibili, "_resolve_audio_stream",
            lambda url: (["https://cdn/a.m4s", "https://cdn/b.m4s"], "id=30280 157kbps"),
        )
        calls = []

        def fake_http(url, output_dir, stem=None, headers=None):
            calls.append((url, stem, headers))
            path = output_dir / f"{stem}.m4s"
            path.write_bytes(b"x")
            return path

        monkeypatch.setattr(bilibili, "http_download", fake_http)
        path = bilibili.download_audio(
            "https://www.bilibili.com/video/BV1i24P6rEmt", tmp_path, "stem"
        )

        assert path.name == "stem.m4s"
        assert calls[0][0] == "https://cdn/a.m4s"
        assert calls[0][2]["Referer"] == "https://www.bilibili.com/"

    def test_backup_node_used_when_first_fails(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bilibili, "_find_downloaded", lambda d, s: None)
        monkeypatch.setattr(
            bilibili, "_resolve_audio_stream",
            lambda url: (["https://cdn/a.m4s", "https://cdn/b.m4s"], "id=30280"),
        )
        seen = []

        def flaky_http(url, output_dir, stem=None, headers=None):
            seen.append(url)
            if url.endswith("a.m4s"):
                raise RuntimeError("403")
            path = output_dir / f"{stem}.m4s"
            path.write_bytes(b"x")
            return path

        monkeypatch.setattr(bilibili, "http_download", flaky_http)
        path = bilibili.download_audio(
            "https://www.bilibili.com/video/BV1i24P6rEmt", tmp_path, "stem"
        )
        assert seen == ["https://cdn/a.m4s", "https://cdn/b.m4s"]
        assert path.exists()

    def test_falls_back_to_ytdlp(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bilibili, "_find_downloaded", lambda d, s: None)

        def boom(url):
            raise RuntimeError("playurl 返回 -404")

        monkeypatch.setattr(bilibili, "_resolve_audio_stream", boom)
        called = {}

        def fake_ytdlp(url, output_dir, stem):
            called["url"] = url
            return output_dir / f"{stem}.m4a"

        monkeypatch.setattr(bilibili, "_download_with_ytdlp", fake_ytdlp)
        path = bilibili.download_audio(
            "https://www.bilibili.com/video/BV1i24P6rEmt", tmp_path, "stem"
        )
        assert path.name == "stem.m4a"
        assert called["url"].endswith("BV1i24P6rEmt")

    def test_existing_audio_skips_download(self, monkeypatch, tmp_path):
        existing = tmp_path / "stem.m4s"
        existing.write_bytes(b"x")
        monkeypatch.setattr(
            bilibili, "_resolve_audio_stream",
            lambda url: pytest.fail("已存在音频时不应再取直链"),
        )
        assert bilibili.download_audio("https://www.bilibili.com/video/BV1x", tmp_path, "stem") == existing


class TestYtdlpProbe:
    def test_skips_broken_candidate(self, monkeypatch, tmp_path):
        """本机 WinGet 装的那个是坏壳，必须跳过而不是直接用它。"""
        broken = tmp_path / "broken.exe"
        broken.write_bytes(b"MZ")
        monkeypatch.setenv("XIESHENG_YTDLP", str(broken))
        monkeypatch.setattr(bilibili, "_YTDLP_CACHE", None)

        def fake_run(cmd, **kwargs):
            if cmd[0] == str(broken):
                return subprocess.CompletedProcess(
                    cmd, 1, "", "Could not load PyInstaller's embedded PKG archive"
                )
            return subprocess.CompletedProcess(cmd, 0, "2026.10.26\n", "")

        monkeypatch.setattr(bilibili.subprocess, "run", fake_run)
        assert bilibili._ytdlp()[0] != str(broken)


class TestSourceDispatch:
    def test_routes_by_host(self, monkeypatch):
        hits = []
        monkeypatch.setattr(scraper.bilibili, "scrape_episode", lambda u: hits.append("bili") or "B")
        monkeypatch.setattr(scraper.xiaoyuzhou, "scrape_episode", lambda u: hits.append("xyz") or "X")

        assert scraper.scrape_episode("https://www.bilibili.com/video/BV1i24P6rEmt") == "B"
        assert scraper.scrape_episode("https://www.xiaoyuzhoufm.com/episode/abc") == "X"
        assert hits == ["bili", "xyz"]

    def test_unsupported_url_raises(self):
        with pytest.raises(ValueError, match="不支持的链接"):
            scraper.scrape_episode("https://example.com/video/1")

    def test_is_supported(self):
        assert scraper.is_supported("https://b23.tv/abc")
        assert scraper.is_supported("https://www.xiaoyuzhoufm.com/episode/abc")
        assert not scraper.is_supported("https://example.com/x")
