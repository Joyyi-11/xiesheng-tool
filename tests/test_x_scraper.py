"""X（Twitter）音源：链接解析、FxTwitter 元信息提取、yt-dlp 兜底与下载路由。

全部离线：网络与子进程调用一律 monkeypatch 成假响应，断言的是解析与分流逻辑。
"""

import json
import subprocess

import pytest

from src import main as cli_main
from src import scraper
from src.scraper import x


class _Resp:
    """假的 requests 响应：只实现被用到的两个方法。"""

    def __init__(self, payload, status_error=None):
        self._payload = payload
        self._status_error = status_error

    def raise_for_status(self):
        if self._status_error is not None:
            raise self._status_error

    def json(self):
        return self._payload


def _fx_payload(**tweet_overrides):
    tweet = {
        "url": "https://x.com/jmnzdev/status/2127865665017295044",
        "id": "2127865665017295044",
        "text": (
            "El tipo que creó Claude Code acaba de subir un video de 28 minutos\n\n"
            "Habla de archivos CLAUDE.md https://t.co/mNYBTdPymF"
        ),
        "author": {"screen_name": "jmnzdev", "name": "daniel"},
        "created_timestamp": 1796157683,
        "media": {
            "all": [
                {
                    "id": "2127864762436313088",
                    "type": "video",
                    "url": "https://video.twimg.com/amplify_video/1/vid/avc1/1920x1080/high.mp4",
                    "formats": [
                        {
                            "url": "https://video.twimg.com/amplify_video/1/pl/master.m3u8",
                            "container": "m3u8",
                        },
                        {
                            "url": "https://video.twimg.com/amplify_video/1/vid/avc1/1280x720/mid.mp4",
                            "container": "mp4",
                            "bitrate": 832000,
                        },
                        {
                            "url": "https://video.twimg.com/amplify_video/1/vid/avc1/480x270/low.mp4",
                            "container": "mp4",
                            "bitrate": 256000,
                        },
                    ],
                }
            ]
        },
    }
    tweet.update(tweet_overrides)
    return {"code": 200, "message": "OK", "tweet": tweet}


def _patch_fx(monkeypatch, payload):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _Resp(payload)

    monkeypatch.setattr(x.requests, "get", fake_get)
    return calls


class TestUrlDetection:
    def test_x_urls(self):
        for url in (
            "https://x.com/jmnzdev/status/2127865665017295044/video/1?a=zQPbXtnQagFMyk4Cyfs&s=19",
            "https://www.x.com/user/status/123456",
            "https://mobile.x.com/user/status/123456",
            "https://twitter.com/user/status/123456",
            "https://x.com/i/status/123456",
        ):
            assert x.is_x_url(url), url

    def test_other_urls_rejected(self):
        for url in (
            "https://www.xiaoyuzhoufm.com/episode/abc123",
            "https://www.bilibili.com/video/BV1i24P6rEmt",
            "https://example.com/user/status/123",
            "",
        ):
            assert not x.is_x_url(url), url

    def test_parse_status_url(self):
        assert x.parse_status_url(
            "https://x.com/jmnzdev/status/2127865665017295044/video/1?a=1&s=19"
        ) == ("jmnzdev", "2127865665017295044", 1)
        assert x.parse_status_url("https://twitter.com/i/status/998877") == (
            None,
            "998877",
            None,
        )
        assert x.parse_status_url("https://x.com/jmnzdev") is None


class TestScrapeEpisode:
    def test_fxtwitter_single_video_metadata(self, monkeypatch):
        calls = _patch_fx(monkeypatch, _fx_payload())
        ep = x.scrape_episode(
            "https://x.com/jmnzdev/status/2127865665017295044/video/1?a=zQPbXtnQagFMyk4Cyfs&s=19"
        )

        assert calls == ["https://api.fxtwitter.com/jmnzdev/status/2127865665017295044"]
        assert ep.title == "El tipo que creó Claude Code acaba de subir un video de 28 minutos"
        assert ep.podcast_name == "daniel"
        assert ep.pub_date == "2026-12-02"
        assert "Habla de archivos CLAUDE.md" in ep.show_notes
        assert ep.source == "x"
        assert ep.audio_url == ""
        assert ep.url == "https://x.com/jmnzdev/status/2127865665017295044"

    def test_empty_text_falls_back_to_tweet_id_title(self, monkeypatch):
        _patch_fx(monkeypatch, _fx_payload(text="https://t.co/onlylink"))
        ep = x.scrape_episode("https://x.com/jmnzdev/status/2127865665017295044")
        assert ep.title == "X 视频 2127865665017295044"

    def test_multi_video_appends_index_and_checks_range(self, monkeypatch):
        videos = [
            {"id": "1", "type": "video", "url": "https://cdn/1.mp4"},
            {"id": "2", "type": "video", "url": "https://cdn/2.mp4"},
        ]
        _patch_fx(monkeypatch, _fx_payload(media={"all": videos}))
        ep = x.scrape_episode("https://x.com/jmnzdev/status/2127865665017295044/video/2")
        assert ep.title.endswith(" V2")
        assert ep.url == "https://x.com/jmnzdev/status/2127865665017295044/video/2"

        with pytest.raises(ValueError, match="超出该推文的视频数"):
            x.scrape_episode("https://x.com/jmnzdev/status/2127865665017295044/video/5")

    def test_tweet_without_video_raises_without_ytdlp_fallback(self, monkeypatch):
        _patch_fx(monkeypatch, _fx_payload(media={"all": [{"type": "photo", "url": "x"}]}))
        monkeypatch.setattr(
            x,
            "_scrape_with_ytdlp",
            lambda *a, **kw: pytest.fail("确定无视频时不应回退 yt-dlp"),
        )
        with pytest.raises(ValueError, match="不包含可转录的视频或音频"):
            x.scrape_episode("https://x.com/jmnzdev/status/2127865665017295044")

    def test_fxtwitter_failure_falls_back_to_ytdlp(self, monkeypatch):
        def boom(url, **kwargs):
            raise RuntimeError("502 Bad Gateway")

        monkeypatch.setattr(x.requests, "get", boom)
        monkeypatch.setattr(x, "_ytdlp", lambda: ["yt-dlp"])
        ytdlp_json = {
            "uploader": "daniel",
            "uploader_id": "jmnzdev",
            "title": "daniel - 第一行标题\n第二行详情",
            "description": "",
            "timestamp": 1796157683,
        }
        monkeypatch.setattr(
            x.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, json.dumps(ytdlp_json), ""),
        )

        ep = x.scrape_episode("https://x.com/jmnzdev/status/2127865665017295044/video/1")
        assert ep.podcast_name == "daniel"
        assert ep.title == "第一行标题"
        assert ep.pub_date == "2026-12-02"
        assert ep.source == "x"
        assert ep.url == "https://x.com/jmnzdev/status/2127865665017295044"

    def test_unparsable_url_raises(self):
        with pytest.raises(ValueError, match="无法从链接解析出 X 推文 ID"):
            x.scrape_episode("https://x.com/jmnzdev/likes")


class TestDownloadRouting:
    def test_existing_audio_skips_download(self, monkeypatch, tmp_path):
        existing = tmp_path / "stem.m4a"
        existing.write_bytes(b"x")
        monkeypatch.setattr(
            x,
            "_download_with_ytdlp",
            lambda *a, **kw: pytest.fail("已存在音频时不应再调用 yt-dlp"),
        )
        assert x.download_audio("https://x.com/u/status/1", tmp_path, "stem") == existing

    def test_ytdlp_primary_single_and_multi_video_args(self, monkeypatch, tmp_path):
        monkeypatch.setattr(x, "_ytdlp", lambda: ["yt-dlp"])
        seen_cmds = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(cmd)
            (tmp_path / "stem.m4a").write_bytes(b"audio")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(x.subprocess, "run", fake_run)
        out1 = x.download_audio("https://x.com/u/status/1", tmp_path, "stem")
        assert out1.name == "stem.m4a"
        assert "-f" in seen_cmds[0] and "best[ext=mp4][height<=720]/best[ext=mp4]/bestaudio/best" in seen_cmds[0]
        assert "--no-playlist" in seen_cmds[0]

        (tmp_path / "stem.m4a").unlink()
        out2 = x.download_audio("https://x.com/u/status/1/video/2", tmp_path, "stem")
        assert out2.name == "stem.m4a"
        assert "--playlist-items" in seen_cmds[1]
        idx = seen_cmds[1].index("--playlist-items")
        assert seen_cmds[1][idx + 1] == "2"

    def test_falls_back_to_lowest_bitrate_fxtwitter_mp4(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            x,
            "_download_with_ytdlp",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("yt-dlp failed")),
        )
        _patch_fx(monkeypatch, _fx_payload())
        calls = []

        def fake_http(url, output_dir, stem=None, headers=None):
            calls.append((url, stem))
            path = output_dir / f"{stem}.mp4"
            path.write_bytes(b"mp4")
            return path

        monkeypatch.setattr(x, "http_download", fake_http)
        out = x.download_audio(
            "https://x.com/jmnzdev/status/2127865665017295044", tmp_path, "stem"
        )
        assert out.name == "stem.mp4"
        assert calls == [
            ("https://video.twimg.com/amplify_video/1/vid/avc1/480x270/low.mp4", "stem")
        ]


class TestSourceDispatch:
    def test_routes_by_host(self, monkeypatch):
        hits = []
        monkeypatch.setattr(scraper.bilibili, "scrape_episode", lambda u: hits.append("bili") or "B")
        monkeypatch.setattr(scraper.x, "scrape_episode", lambda u: hits.append("x") or "T")
        monkeypatch.setattr(scraper.xiaoyuzhou, "scrape_episode", lambda u: hits.append("xyz") or "X")

        assert scraper.scrape_episode("https://www.bilibili.com/video/BV1i24P6rEmt") == "B"
        assert scraper.scrape_episode("https://x.com/jmnzdev/status/2127865665017295044") == "T"
        assert scraper.scrape_episode("https://www.xiaoyuzhoufm.com/episode/abc") == "X"
        assert hits == ["bili", "x", "xyz"]

    def test_is_supported(self):
        assert scraper.is_supported("https://x.com/jmnzdev/status/2127865665017295044/video/1")
        assert scraper.is_supported("https://twitter.com/u/status/123")
        assert not scraper.is_supported("https://example.com/u/status/123")

    def test_main_fetch_audio_routes_x(self, monkeypatch, tmp_path):
        ep = cli_main.EpisodeInfo(
            url="https://x.com/jmnzdev/status/2127865665017295044",
            title="t",
            podcast_name="daniel",
            pub_date="2026-12-02",
            show_notes="s",
            audio_url="",
            source="x",
        )
        dl_path = tmp_path / "stem.m4a"
        wav_path = tmp_path / "stem.wav"
        monkeypatch.setattr(x, "download_audio", lambda url, out, stem: dl_path)
        monkeypatch.setattr(cli_main, "convert_to_wav", lambda p, out, stem: wav_path)

        assert cli_main._fetch_audio(ep, tmp_path, "stem") == wav_path
