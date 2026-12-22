"""src/main.py 新架构回归测试：先分离再解码、会话交付提示、API 写盘规范化、--file 路由。"""

from __future__ import annotations

import argparse

from src.config import LLMConfig
from src.main import emit_session_handoff, main, process_episode
from src.models.schemas import EpisodeInfo, KeyPoint, OutputDoc, QuestionItem, TranscriptResult
from src.utils import CostTracker, episode_stem


def test_single_and_multi_url_pass_cli(monkeypatch, tmp_path):
    calls = []

    class DummyTranscriber:
        def shutdown(self):
            return None

    monkeypatch.setattr("src.main.Qwen3ASRTranscriber", lambda **kw: DummyTranscriber())
    monkeypatch.setattr("src.main.process_episode", lambda url, *a, **kw: calls.append(url) or True)
    monkeypatch.setattr(
        "sys.argv",
        [
            "xiesheng",
            "--jobs",
            "1",
            "-o",
            str(tmp_path),
            "https://www.xiaoyuzhoufm.com/episode/aaa",
            "https://www.xiaoyuzhoufm.com/episode/bbb",
        ],
    )
    main()
    assert calls == [
        "https://www.xiaoyuzhoufm.com/episode/aaa",
        "https://www.xiaoyuzhoufm.com/episode/bbb",
    ]


def test_emit_session_handoff_no_stale_hf_token_or_whole_render(tmp_path, capsys):
    ep = EpisodeInfo(
        url="https://www.xiaoyuzhoufm.com/episode/aaa",
        title="测试标题",
        podcast_name="测试播客",
        pub_date="2026-12-22",
        show_notes="简介",
        audio_url="https://example.com/a.mp3",
    )
    raw = tmp_path / "demo_raw.txt"
    raw.write_text("原始", encoding="utf-8")
    emit_session_handoff(tmp_path, ep.url, ep, raw, None, "demo")
    out1 = capsys.readouterr().out
    assert "HF_TOKEN" not in out1
    assert "--no-diarization" in out1

    labeled = tmp_path / "demo_diarized.txt"
    labeled.write_text("[SPEAKER_00] 原始", encoding="utf-8")
    emit_session_handoff(tmp_path, ep.url, ep, raw, labeled, "demo", transcript_text="[SPEAKER_00] 原始")
    out2 = capsys.readouterr().out
    assert "src.renderer.markdown" not in out2
    assert "render_upper_from_handoff.py" in out2
    assert "rebuild_transcript" in out2


def test_api_write_path_runs_normalize_unless_disabled(tmp_path, monkeypatch):
    ep = EpisodeInfo(
        url="https://www.xiaoyuzhoufm.com/episode/aaa",
        title="规范测试",
        podcast_name="测试播客",
        pub_date="2026-12-22",
        show_notes="",
        audio_url="https://example.com/a.mp3",
    )
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")

    class DummyTranscriber:
        model_name = "qwen3-asr"

        def transcribe(self, *a, **kw):
            return TranscriptResult(
                raw_text="【主播】我们有十六家伙伴。",
                segments=[{"text": "我们有十六家伙伴。", "start_time": 0.0, "end_time": 1.0}],
                duration_sec=1.0,
            )

    doc = OutputDoc(
        title=ep.title,
        podcast_name=ep.podcast_name,
        pub_date=ep.pub_date,
        show_notes="",
        key_points=[KeyPoint("要点。", "有十六家参与。")],
        full_text="【主播】我们有十六家伙伴。",
        summary="摘要。",
        questions=[QuestionItem("问题？", "回答。")],
    )
    llm_cfg = LLMConfig(api_key="k", base_url="https://x.test/v1", provider="qwen", model="qwen3.7-plus")
    monkeypatch.setattr("src.main.scrape_episode", lambda url: ep)
    monkeypatch.setattr("src.main.find_cached_markdown", lambda *a: None)
    monkeypatch.setattr("src.main.find_cached_handoff", lambda *a: None)
    monkeypatch.setattr("src.main.get_duration_seconds", lambda p: 1.0)
    monkeypatch.setattr("src.main.llm_processor.process", lambda *a, **kw: (doc, 1, 1))

    out_path = tmp_path / f"{episode_stem(ep.podcast_name, ep.title)}.md"

    args_norm = argparse.Namespace(
        refresh=True, no_diarization=True, llm_mode="api", speakers=None, jobs=1, model="qwen3-asr"
    )
    assert process_episode(ep.url, args_norm, tmp_path, CostTracker(), DummyTranscriber(), audio, llm_cfg)
    assert "16家伙伴" in out_path.read_text(encoding="utf-8")

    args_skip = argparse.Namespace(
        refresh=True,
        no_diarization=True,
        llm_mode="api",
        speakers=None,
        jobs=1,
        model="qwen3-asr",
        no_normalize=True,
    )
    assert process_episode(ep.url, args_skip, tmp_path, CostTracker(), DummyTranscriber(), audio, llm_cfg)
    assert "十六家伙伴" in out_path.read_text(encoding="utf-8")
