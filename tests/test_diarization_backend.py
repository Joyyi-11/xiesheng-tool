"""纯 ONNX 说话人分离 + 「先分离再按边界送入 Qwen3 解码」路由单测。"""

import argparse

import numpy as np

from src.config import LLMConfig
from src.diarization import onnx_diarizer as od
from src.diarization import probe as probe_mod
from src.diarization import speaker_diarization as sd
from src.main import process_episode
from src.models.schemas import EpisodeInfo, TranscriptResult
from src.utils import CostTracker


def test_run_diarization_reuses_precomputed_vad_and_embeddings(monkeypatch):
    speech = [
        od.SpeechSegment(start=0.0, end=2.0),
        od.SpeechSegment(start=3.0, end=5.0),
        od.SpeechSegment(start=6.0, end=8.0),
    ]
    probed_subs = [od.SubSegment(start=3.0, end=5.0, parent_idx=0)]
    probed_emb = np.array([[0.0, 1.0]], dtype="float32")
    calls = {"vad": 0, "extract": [], "cluster_k": None, "order": []}

    monkeypatch.setattr(od, "run_vad_onnx", lambda p: calls.__setitem__("vad", calls["vad"] + 1) or speech)

    def fake_extract(audio_path, segs):
        calls["extract"].append(list(segs))
        emb = np.array([[1.0, 0.0], [0.5, 0.5]], dtype="float32")
        subs = [
            od.SubSegment(start=0.0, end=2.0, parent_idx=0),
            od.SubSegment(start=6.0, end=8.0, parent_idx=1),
        ]
        return emb, subs

    def fake_cluster(emb, num_speakers=None):
        calls["cluster_k"] = num_speakers
        return np.array([0, 1, 0]), None

    def fake_build(all_speech, all_subs, labels, all_emb):
        calls["order"] = [(s.start, s.parent_idx) for s in all_subs]
        return [
            {"start": s.start, "end": s.end, "speaker": f"SPEAKER_{int(lb):02d}"}
            for s, lb in zip(all_subs, labels)
        ]

    monkeypatch.setattr(od, "extract_embeddings_onnx", fake_extract)
    monkeypatch.setattr(od, "cluster_speakers", fake_cluster)
    monkeypatch.setattr(od, "build_diarization_segments", fake_build)

    precomputed = {
        "speech": speech,
        "kept_indices": [1],
        "embeddings": probed_emb,
        "subsegments": probed_subs,
    }
    segs = sd.run_diarization("dummy.wav", num_speakers=2, precomputed=precomputed)
    assert calls["vad"] == 0
    assert len(calls["extract"]) == 1 and len(calls["extract"][0]) == 2
    assert calls["cluster_k"] == 2
    assert calls["order"] == [(0.0, 0), (3.0, 1), (6.0, 2)]
    assert [s["speaker"] for s in segs] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]


def _run_diar_first_scenario(
    monkeypatch,
    tmp_path,
    *,
    show_notes: str = "",
    probe_backend: str = "onnx",
    probe_num_speakers: int | None = 2,
    diarization_mode: str = "auto",
    no_probe: bool = False,
    probe_error: Exception | None = None,
):
    ep = EpisodeInfo(
        url="https://www.xiaoyuzhoufm.com/episode/onnx-test",
        title="Talk about Claude Code",
        podcast_name="Crossing",
        pub_date="2026-12-22",
        show_notes=show_notes,
        audio_url="https://example.com/test.mp3",
    )
    audio = tmp_path / "test.wav"
    audio.write_bytes(b"audio")
    events: list[str] = []
    captured: dict = {}

    class FakeTr:
        model_name = "qwen3-asr"

        def transcribe(self, *a, speaker_segments=None, hotwords="", no_diarization=False, **kw):
            events.append("transcribe")
            captured["speaker_segments"] = speaker_segments
            captured["hotwords"] = hotwords
            captured["no_diarization"] = no_diarization
            return TranscriptResult(
                raw_text="甲说。\n乙说。",
                segments=[
                    {"text": "甲说。", "start_time": 0.0, "end_time": 2.0, "speaker": "SPEAKER_00"},
                    {"text": "乙说。", "start_time": 2.0, "end_time": 4.0, "speaker": "SPEAKER_01"},
                ],
                duration_sec=10.0,
            )

    def fake_probe(path, sample_ratio=0.25, **kw):
        events.append("probe")
        if probe_error is not None:
            raise probe_error
        return {
            "elapsed_total_s": 0.1,
            "_cache": {"speech": [], "kept_indices": [], "embeddings": [], "subsegments": []},
        }

    def fake_suggest(res):
        return {"backend": probe_backend, "num_speakers": probe_num_speakers, "reason": "mock"}

    def fake_run_diar(path, num_speakers=None, **kw):
        events.append("diarize")
        captured["diar_k"] = num_speakers
        captured["precomputed"] = kw.get("precomputed")
        return [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01"},
        ]

    monkeypatch.setattr(probe_mod, "probe_diarization", fake_probe)
    monkeypatch.setattr(probe_mod, "suggest", fake_suggest)
    monkeypatch.setattr(sd, "run_diarization", fake_run_diar)
    monkeypatch.setattr("src.main.scrape_episode", lambda url: ep)
    monkeypatch.setattr("src.main.find_cached_markdown", lambda *a: None)
    monkeypatch.setattr("src.main.find_cached_handoff", lambda *a: None)
    monkeypatch.setattr("src.main.get_duration_seconds", lambda p: 10.0)

    args = argparse.Namespace(
        refresh=True,
        no_diarization=False,
        llm_mode="session",
        speakers=None,
        jobs=1,
        model="qwen3-asr",
        diarization=diarization_mode,
        no_probe=no_probe,
        probe_sample_ratio=0.25,
    )
    llm_cfg = LLMConfig(api_key="k", base_url="https://x.test/v1", provider="qwen", model="qwen3.7-plus")
    assert process_episode(ep.url, args, tmp_path, CostTracker(), FakeTr(), audio, llm_cfg)
    return events, captured


def test_auto_runs_probe_then_diarize_then_qwen3(monkeypatch, tmp_path):
    events, cap = _run_diar_first_scenario(
        monkeypatch, tmp_path, show_notes="Guests discuss CDN and DDoS.", probe_backend="onnx", probe_num_speakers=2
    )
    assert events == ["probe", "diarize", "transcribe"]
    assert cap["diar_k"] == 2
    assert cap["precomputed"] is not None
    assert len(cap["speaker_segments"]) == 2
    assert "Claude" in cap["hotwords"] and "CDN" in cap["hotwords"]


def test_auto_solo_skips_full_diarize_before_qwen3(monkeypatch, tmp_path):
    events, cap = _run_diar_first_scenario(
        monkeypatch, tmp_path, probe_backend="solo", probe_num_speakers=None
    )
    assert events == ["probe", "transcribe"]
    assert cap["speaker_segments"] is None


def test_auto_probe_error_falls_back_to_full_onnx(monkeypatch, tmp_path):
    events, cap = _run_diar_first_scenario(
        monkeypatch,
        tmp_path,
        show_notes="主播：张三\n嘉宾：李四",
        probe_error=RuntimeError("probe boom"),
    )
    assert events == ["probe", "diarize", "transcribe"]
    assert cap["diar_k"] == 2
    assert cap["precomputed"] is None


def test_onnx_mode_skips_probe(monkeypatch, tmp_path):
    events, cap = _run_diar_first_scenario(monkeypatch, tmp_path, diarization_mode="onnx")
    assert events == ["diarize", "transcribe"]
    assert cap["precomputed"] is None
