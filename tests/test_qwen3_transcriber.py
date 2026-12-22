"""Qwen3-ASR 转写器：热词提取、不跨说话人边界切段、断点续跑单测。"""

import numpy as np

from src.diarization.onnx_diarizer import SpeechSegment
from src.transcriber import qwen3_transcriber as qt


def test_extract_hotwords_prefers_proper_nouns_and_caps_count():
    notes = (
        "本期对谈 Koji 与卡兹克，聊到 CDN、DDoS、Claude Code、FDE、SaaS、"
        "ChatGPT、Docker、MCP、Transformer、WiFi、BLG、LPL、CRPG、"
        "以及《博德之门3》和 https://example.com/demo test@foo.com 00:12:34。"
    )
    hw = qt.extract_hotwords_from_show_notes(notes, title="Crossing", max_terms=12)
    terms = hw.split(",")
    assert 1 <= len(terms) <= 12
    assert "Crossing" in terms
    assert "Koji" in terms
    assert "CDN" in terms
    assert "DDoS" in terms
    assert all("http" not in t.lower() and "@" not in t and ":" not in t for t in terms)


def test_build_decode_units_never_crosses_speaker_boundaries(monkeypatch):
    sr = 16000
    samples = np.zeros(sr * 30, dtype=np.float32)
    speaker_segs = [
        {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
        {"start": 5.0, "end": 22.0, "speaker": "SPEAKER_01"},
        {"start": 22.0, "end": 26.0, "speaker": "SPEAKER_00"},
    ]

    # 模拟对 17s 长段内细切返回两段
    monkeypatch.setattr(
        qt,
        "run_vad_samples",
        lambda *a, **kw: [SpeechSegment(0.0, 8.0), SpeechSegment(8.5, 16.5)],
    )
    units = qt.build_decode_units(samples, sr, speaker_segments=speaker_segs, max_speech_duration=12.0)
    assert len(units) == 4
    assert units[0] == {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}
    assert units[1]["speaker"] == "SPEAKER_01" and units[1]["start"] >= 5.0 and units[1]["end"] <= 22.0
    assert units[2]["speaker"] == "SPEAKER_01" and units[2]["start"] >= 5.0 and units[2]["end"] <= 22.0
    assert units[3] == {"start": 22.0, "end": 26.0, "speaker": "SPEAKER_00"}


def test_transcribe_writes_and_reuses_checkpoint(monkeypatch, tmp_path):
    import soundfile as sf

    wav = tmp_path / "mini.wav"
    sr = 16000
    sf.write(str(wav), np.zeros(sr * 4, dtype=np.float32), sr)

    decode_calls = []

    class FakeStream:
        def __init__(self):
            self.result = type("R", (), {"text": f"第{len(decode_calls)}段。"})()

        def accept_waveform(self, sr_, data):
            return None

    class FakeRec:
        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            decode_calls.append(1)

    tr = qt.Qwen3ASRTranscriber(vad_model_path=tmp_path / "fake_vad.onnx")
    monkeypatch.setattr(tr, "_get_recognizer", lambda hotwords="": FakeRec())
    spk_segs = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
        {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01"},
    ]
    work_dir = tmp_path / "work"
    res1 = tr.transcribe(wav, work_dir=work_dir, speaker_segments=spk_segs, hotwords="Koji")
    assert len(decode_calls) == 2
    assert len(res1.segments) == 2
    assert res1.segments[0]["speaker"] == "SPEAKER_00"
    assert res1.segments[1]["speaker"] == "SPEAKER_01"

    # 第二次直接命中 qwen3_state.json，不再调用 decode_stream
    res2 = tr.transcribe(wav, work_dir=work_dir, speaker_segments=spk_segs, hotwords="Koji")
    assert len(decode_calls) == 2
    assert res2.raw_text == res1.raw_text
