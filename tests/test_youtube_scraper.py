"""YouTube 音源：链接解析、yt-dlp 元信息抓取、音频下载与路由单测（全离线）。"""

from __future__ import annotations

import json
import subprocess

import pytest

from src import main as cli_main
from src import scraper
from src.scraper import youtube


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?feature=share&v=dQw4w9WgXcQ&t=42", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abc123", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ?feature=share", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=bad", None),
        ("https://www.bilibili.com/video/BV159Tq67EFT", None),
    ],
)
def test_parse_video_id_variants(url, expected_id):
    assert youtube.parse_video_id(url) == expected_id


def test_scraper_routing_recognizes_youtube(monkeypatch):
    assert scraper.is_supported("https://youtu.be/dQw4w9WgXcQ")
    assert "youtube" in scraper.SUPPORTED_SOURCES

    called = []
    monkeypatch.setattr(youtube, "scrape_episode", lambda u: called.append(u) or "ok")
    assert scraper.scrape_episode("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "ok"
    assert called == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]


def test_scrape_episode_parses_ytdlp_metadata(monkeypatch):
    payload = {
        "id": "dQw4w9WgXcQ",
        "title": "Andrej Karpathy Talk",
        "channel": "Karpathy",
        "uploader": "Andrej Karpathy",
        "description": "Full lecture notes.",
        "upload_date": "20261201",
    }
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(youtube, "_ytdlp", lambda: ["yt-dlp"])
    monkeypatch.setattr(youtube.subprocess, "run", fake_run)

    ep = youtube.scrape_episode("https://youtu.be/dQw4w9WgXcQ?si=xyz")
    assert ep.url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert ep.title == "Andrej Karpathy Talk"
    assert ep.podcast_name == "Karpathy"
    assert ep.pub_date == "2026-12-01"
    assert ep.show_notes == "Full lecture notes."
    assert ep.source == "youtube"
    assert captured["cmd"][-1] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_scrape_episode_raises_on_invalid_id_or_failure(monkeypatch):
    with pytest.raises(ValueError, match="YouTube 视频 ID"):
        youtube.scrape_episode("https://www.youtube.com/channel/UC123")

    monkeypatch.setattr(youtube, "_ytdlp", lambda: ["yt-dlp"])
    monkeypatch.setattr(
        youtube.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: Video unavailable"),
    )
    with pytest.raises(RuntimeError, match="Video unavailable"):
        youtube.scrape_episode("https://www.youtube.com/watch?v=dQw4w9WgXcQ")


def test_download_audio_reuses_existing_or_runs_ytdlp(monkeypatch, tmp_path):
    cached = tmp_path / "stem1.m4a"
    cached.write_bytes(b"audio-bytes")
    called = []
    monkeypatch.setattr(youtube, "_ytdlp", lambda: ["yt-dlp"])
    monkeypatch.setattr(youtube.subprocess, "run", lambda cmd, **kw: called.append(cmd))

    assert youtube.download_audio("https://youtu.be/dQw4w9WgXcQ", tmp_path, "stem1") == cached
    assert called == []

    def fake_run(cmd, **kwargs):
        called.append(cmd)
        (tmp_path / "stem2.opus").write_bytes(b"opus-bytes")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(youtube.subprocess, "run", fake_run)
    out = youtube.download_audio("https://youtu.be/dQw4w9WgXcQ?si=1", tmp_path, "stem2")
    assert out == tmp_path / "stem2.opus"
    assert called[0][:3] == ["yt-dlp", "-f", "bestaudio/best"]
    assert called[0][-1] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_main_fetch_audio_routes_youtube(monkeypatch, tmp_path):
    ep = youtube.EpisodeInfo(
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        title="Talk",
        podcast_name="Chan",
        pub_date="2026-12-08",
        show_notes="",
        audio_url="",
        source="youtube",
    )
    fake_raw = tmp_path / "demo.m4a"
    fake_raw.write_bytes(b"raw")
    fake_wav = tmp_path / "demo.wav"
    monkeypatch.setattr(youtube, "download_audio", lambda u, d, stem: fake_raw)
    monkeypatch.setattr(cli_main, "convert_to_wav", lambda p, d, stem: fake_wav)
    assert cli_main._fetch_audio(ep, tmp_path, "demo") == fake_wav


class TestSubtitleFastLane:
    def test_select_track_manual_preferred_and_strict_auto_rules(self):
        # Level 1：有人工字幕优先（中文 > 英文）
        meta_both = {"subtitles": ["en", "zh-Hans"], "automatic_captions": ["en-orig"]}
        assert youtube.select_subtitle_track(meta_both, title="Interview with Bob") == {
            "kind": "manual",
            "lang": "zh-Hans",
        }
        # Level 2：无人工字幕时，单人视频可走英文自动字幕
        meta_auto_en = {"subtitles": [], "automatic_captions": ["en-orig", "zh-Hans"]}
        assert youtube.select_subtitle_track(meta_auto_en, title="Solo Lecture on AI") == {
            "kind": "auto",
            "lang": "en-orig",
        }
        # 多人访谈禁用英文自动字幕，回退本地 ASR
        assert youtube.select_subtitle_track(meta_auto_en, title="Podcast Interview with Sam") is None
        assert youtube.select_subtitle_track(meta_auto_en, title="Solo Lecture", expected_speakers=2) is None
        # Level 3：只有中文自动字幕一律回退本地 ASR
        meta_auto_zh = {"subtitles": [], "automatic_captions": ["zh-Hans"]}
        assert youtube.select_subtitle_track(meta_auto_zh, title="单口分享") is None

    def test_parse_json3_and_vtt_subtitles(self):
        json3 = json.dumps({
            "events": [
                {"tStartMs": 0, "dDurationMs": 2000, "segs": [{"utf8": "Hello world."}]},
                {"tStartMs": 2100, "dDurationMs": 2000, "segs": [{"utf8": "Hello world."}]},
                {"tStartMs": 4200, "dDurationMs": 2000, "segs": [{"utf8": "Next sentence."}]},
            ]
        })
        segs = youtube.parse_json3_subtitles(json3)
        assert len(segs) == 2
        assert segs[0]["text"] == "Hello world."
        assert segs[1]["text"] == "Next sentence."

        vtt = (
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:02.000\n"
            "First line here\n\n"
            "00:00:02.000 --> 00:00:04.000\n"
            "First line here\nSecond line here\n"
        )
        vsegs = youtube.parse_vtt_subtitles(vtt)
        assert len(vsegs) >= 1
        joined = " ".join(s["text"] for s in vsegs)
        assert joined.count("First line here") == 1
        assert "Second line here" in joined

    def test_check_auto_subtitle_quality_gates(self):
        good = [
            {"start_time": i * 5.0, "end_time": i * 5.0 + 4.5, "text": "one two three four five"}
            for i in range(12)
        ]
        ok, reason = youtube.check_auto_subtitle_quality(good, 60.0)
        assert ok is True and reason == "ok"

        sparse = [{"start_time": 0.0, "end_time": 5.0, "text": "only a few words"}]
        ok2, _ = youtube.check_auto_subtitle_quality(sparse, 120.0)
        assert ok2 is False

    def test_fetch_youtube_subtitles_force_asr_and_fallback(self, monkeypatch, tmp_path):
        ep = youtube.EpisodeInfo(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="Solo Talk",
            podcast_name="Chan",
            pub_date="2026-12-22",
            show_notes="",
            audio_url="",
            source="youtube",
            metadata={"duration": 10.0, "subtitles": ["en"], "automatic_captions": []},
        )
        res, why = youtube.fetch_youtube_subtitles(ep, tmp_path, "demo", force_asr=True)
        assert res is None and why == "force-asr"

        def fake_run(cmd, **kw):
            sub_dir = tmp_path / ".work" / "demo" / "subs"
            sub_dir.mkdir(parents=True, exist_ok=True)
            cap_payload = {
                "events": [
                    {"tStartMs": 0, "dDurationMs": 3000, "segs": [{"utf8": "Manual caption line."}]}
                ]
            }
            (sub_dir / "cap.en.json3").write_text(json.dumps(cap_payload), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(youtube, "_ytdlp", lambda: ["yt-dlp"])
        monkeypatch.setattr(youtube.subprocess, "run", fake_run)
        res2, label = youtube.fetch_youtube_subtitles(ep, tmp_path, "demo")
        assert res2 is not None
        assert "人工字幕/en" in label
        assert "Manual caption line." in res2.raw_text
