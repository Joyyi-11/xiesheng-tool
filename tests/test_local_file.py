"""本地音视频文件一等入口（--file）单测。"""

import wave

import pytest

from src import main as cli_main
from src.scraper.local_file import build_local_episode, is_pcm16_16k_mono_wav, prepare_local_wav


def _write_wav(path, sr=16000, ch=1, sw=2, frames=1600):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(b"\x00" * (frames * ch * sw))


def test_build_local_episode_and_validation(tmp_path):
    media = tmp_path / "课程录音01.mp3"
    media.write_bytes(b"fake-mp3-data")

    ep = build_local_episode(media, title="自定义标题", source_name="内部培训")
    assert ep.source == "local"
    assert ep.title == "自定义标题"
    assert ep.podcast_name == "内部培训"
    assert ep.url.startswith("file://")
    assert ep.metadata["local_media_path"] == str(media.resolve())

    # 默认标题与来源名
    ep2 = build_local_episode(media)
    assert ep2.title == "课程录音01"
    assert ep2.podcast_name == "本地文件"

    # 不存在 / 不支持后缀 / 空文件
    with pytest.raises(FileNotFoundError):
        build_local_episode(tmp_path / "missing.mp3")

    bad_ext = tmp_path / "note.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="不支持的本地文件格式"):
        build_local_episode(bad_ext)

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="为空"):
        build_local_episode(empty)


def test_prepare_local_wav_reuses_compliant_or_converts(monkeypatch, tmp_path):
    good = tmp_path / "good.wav"
    _write_wav(good, sr=16000, ch=1, sw=2)
    assert is_pcm16_16k_mono_wav(good) is True
    assert prepare_local_wav(good, tmp_path, "stem") == good.resolve()

    stereo = tmp_path / "stereo.wav"
    _write_wav(stereo, sr=44100, ch=2, sw=2)
    assert is_pcm16_16k_mono_wav(stereo) is False
    out = tmp_path / "stem.wav"
    monkeypatch.setattr("src.scraper.local_file.convert_to_wav", lambda p, d, stem: out)
    assert prepare_local_wav(stereo, tmp_path, "stem") == out


def test_cli_accepts_file_without_url(monkeypatch, tmp_path):
    media = tmp_path / "talk.m4a"
    media.write_bytes(b"audio")
    captured = []

    class DummyTr:
        def shutdown(self):
            return None

    monkeypatch.setattr("src.main.Qwen3ASRTranscriber", lambda **kw: DummyTr())
    monkeypatch.setattr(
        "src.main.process_episode",
        lambda url, args, out_dir, tracker, tr, audio, llm_cfg, episode_override=None: (
            captured.append(episode_override) or True
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        ["xiesheng", "--file", str(media), "--title", "测试录音", "-o", str(tmp_path)],
    )
    cli_main.main()
    assert len(captured) == 1
    assert captured[0].source == "local"
    assert captured[0].title == "测试录音"
