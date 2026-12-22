"""Qwen3-ASR 0.6B INT8 本地转写器（基于 ``sherpa-onnx``，零 PyTorch 依赖）。

核心设计：
- 主路「先说话人分离、再按说话人边界切段解码」：
  - 若给定 ``speaker_segments``，严格在每个说话人区间内部解码（超 12s 段仅在该段内部
    跑 Silero VAD 细切，仍超 12s 则按 12s 等分），绝不跨换人边界；
  - 若无 ``speaker_segments``（如 ``--no-diarization`` 或预检确认为单人），整片跑 Silero VAD 切段。
- 自动从 Show Notes / 标题提取 10–15 个高价值专名作为 ``hotwords``；
- 固化防截断参数：``max_total_len=1024``、``max_new_tokens=512``、``max_speech_duration=12.0``；
- 断点续跑：每 20 段刷新 ``work_dir/transcribe/qwen3_state.json``，校验音频体积、热词与边界指纹。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from src.diarization.onnx_diarizer import (
    get_qwen3_model_dir,
    get_vad_model_path,
    import_sherpa_onnx,
    read_wav_float32,
    run_vad_samples,
)
from src.models.schemas import TranscriptResult
from src.transcriber.base import Transcriber

logger = logging.getLogger(__name__)

# 固化防截断推理参数（benchmark/kazike-asr-comparison 实测验证）
DEFAULT_NUM_THREADS = 4
DEFAULT_MAX_TOTAL_LEN = 1024
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_MAX_SPEECH_DURATION = 12.0
DEFAULT_HOTWORDS_LIMIT = 12
HARD_MAX_HOTWORDS = 15
CHECKPOINT_INTERVAL = 20

_ASCII_TERM_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_.+-]{1,24})\b")
_BRACKET_TERM_RE = re.compile(r"[《「]([^《》「」\n]{2,10})[》」]")
_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "you", "are", "was", "not", "but", "have",
    "from", "your", "our", "out", "all", "can", "will", "just", "more", "about", "what",
    "when", "where", "which", "who", "how", "why", "into", "over", "after", "before",
    "http", "https", "www", "com", "org", "net", "cn", "io", "ai", "html", "htm", "php",
    "mp3", "mp4", "wav", "m4a", "episode", "podcast", "show", "notes", "shownotes",
    "part", "vol", "ep", "no", "vs", "feat", "ft", "by", "in", "on", "at", "to", "of",
    "is", "it", "be", "or", "as", "an", "my", "we", "he", "she", "they", "them", "their",
    "his", "her", "its", "us", "me", "do", "does", "did", "done", "has", "had", "been",
    "being", "also", "very", "like", "here", "there", "then", "than", "so", "up", "down",
    "new", "now", "one", "two", "three", "four", "five", "get", "got", "make", "made",
}
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_PURE_NUM_RE = re.compile(r"^\d+(?:[._-]\d+)*$")


def extract_hotwords_from_show_notes(
    show_notes: str = "",
    title: str = "",
    podcast_name: str = "",
    *,
    max_terms: int = DEFAULT_HOTWORDS_LIMIT,
) -> str:
    """从节目元信息提取高价值专名作为 Qwen3-ASR ``hotwords``（逗号分隔，≤15 词）。"""
    limit = max(0, min(max_terms, HARD_MAX_HOTWORDS))
    if limit == 0:
        return ""

    raw = "\n".join(x for x in (podcast_name, title, show_notes) if x and x.strip())
    if not raw:
        return ""
    cleaned = _URL_RE.sub(" ", raw)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _TIMESTAMP_RE.sub(" ", cleaned)

    seen_lower: set[str] = set()
    terms: list[str] = []

    def _add(candidate: str) -> None:
        if len(terms) >= limit:
            return
        t = candidate.strip(" ._-:,;!?()[]{}\"'《》「」")
        if len(t) < 2 or len(t) > 24:
            return
        if _PURE_NUM_RE.match(t):
            return
        low = t.lower()
        if low in _STOP_WORDS or low in seen_lower:
            return
        seen_lower.add(low)
        terms.append(t)

    # 第一优先级：含大写字母/数字/点号的英文专名与缩写（如 Koji, CDN, DDoS, Claude, AIHOT.news）
    # 第二优先级：长度 >= 4 的普通小写英文词
    proper_cands: list[str] = []
    lower_cands: list[str] = []
    for m in _ASCII_TERM_RE.finditer(cleaned):
        word = m.group(1)
        if any(c.isupper() for c in word) or any(c.isdigit() for c in word) or "." in word:
            proper_cands.append(word)
        elif len(word) >= 4:
            lower_cands.append(word)

    for word in proper_cands:
        _add(word)
        if len(terms) >= limit:
            break

    # 其次补书名号/直角引号内的短专名（如《博德之门3》、节目名）
    if len(terms) < limit:
        for m in _BRACKET_TERM_RE.finditer(cleaned):
            phrase = m.group(1).strip()
            if 2 <= len(phrase) <= 10:
                _add(phrase)
            if len(terms) >= limit:
                break

    # 最后再用普通全小写英文词补足配额
    if len(terms) < limit:
        for word in lower_cands:
            _add(word)
            if len(terms) >= limit:
                break

    return ",".join(terms)


def _split_long_span(start: float, end: float, max_sec: float) -> list[tuple[float, float]]:
    """将单段超长区间等分为不超过 ``max_sec`` 的连续子区间。"""
    dur = end - start
    if dur <= max_sec:
        return [(start, end)]
    n = int(np.ceil(dur / max_sec))
    step = dur / n
    out = []
    for i in range(n):
        st = start + i * step
        ed = end if i == n - 1 else start + (i + 1) * step
        out.append((round(st, 3), round(ed, 3)))
    return out


def build_decode_units(
    samples: np.ndarray,
    sample_rate: int,
    *,
    speaker_segments: list[dict] | None = None,
    max_speech_duration: float = DEFAULT_MAX_SPEECH_DURATION,
    vad_model_path: str | Path | None = None,
    default_speaker: str | None = "SPEAKER_00",
) -> list[dict]:
    """构建送入 Qwen3-ASR 解码的切片清单。

    每个元素为 ``{"start": float, "end": float, "speaker": str | None}``。
    当提供 ``speaker_segments`` 时，严格不跨越任何换人边界。
    """
    units: list[dict] = []
    total_dur = len(samples) / sample_rate if sample_rate else 0.0

    if speaker_segments:
        ordered = sorted(speaker_segments, key=lambda s: (float(s["start"]), float(s["end"])))
        for seg in ordered:
            st = max(0.0, float(seg["start"]))
            ed = min(total_dur, float(seg["end"])) if total_dur > 0 else float(seg["end"])
            if ed - st < 0.15:
                continue
            spk = seg.get("speaker") or default_speaker
            if ed - st <= max_speech_duration:
                units.append({"start": round(st, 3), "end": round(ed, 3), "speaker": spk})
                continue
            # 仅在当前单人区间内部做 Silero VAD 细切
            s_idx = int(round(st * sample_rate))
            e_idx = int(round(ed * sample_rate))
            sub_samples = samples[s_idx:e_idx]
            try:
                sub_vad = run_vad_samples(
                    sub_samples,
                    sample_rate,
                    threshold=0.45,
                    min_speech_duration=0.2,
                    min_silence_duration=0.3,
                    max_speech_duration=max_speech_duration,
                    vad_model_path=vad_model_path,
                )
            except Exception as exc:
                logger.warning("段内细切 VAD 失败（%.1f-%.1fs），改为等分：%s", st, ed, exc)
                sub_vad = []

            if sub_vad:
                for sv in sub_vad:
                    g_st = st + sv.start
                    g_ed = min(ed, st + sv.end)
                    if g_ed - g_st < 0.15:
                        continue
                    for a, b in _split_long_span(g_st, g_ed, max_speech_duration):
                        units.append({"start": round(a, 3), "end": round(b, 3), "speaker": spk})
            else:
                for a, b in _split_long_span(st, ed, max_speech_duration):
                    units.append({"start": round(a, 3), "end": round(b, 3), "speaker": spk})
        return units

    # 模式 B：无外部说话人边界，整片跑 Silero VAD
    vad_segs = run_vad_samples(
        samples,
        sample_rate,
        threshold=0.5,
        min_speech_duration=0.25,
        min_silence_duration=0.4,
        max_speech_duration=max_speech_duration,
        vad_model_path=vad_model_path,
    )
    for sv in vad_segs:
        for a, b in _split_long_span(sv.start, sv.end, max_speech_duration):
            if b - a < 0.15:
                continue
            units.append({"start": round(a, 3), "end": round(b, 3), "speaker": default_speaker})
    return units


def _boundaries_fingerprint(units: list[dict]) -> str:
    payload = "|".join(f"{u['start']}-{u['end']}-{u.get('speaker') or ''}" for u in units)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


class Qwen3ASRTranscriber(Transcriber):
    """基于 ``sherpa-onnx`` 的 Qwen3-ASR 0.6B INT8 本地 CPU 转写器。"""

    model_name = "qwen3-asr"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        vad_model_path: str | Path | None = None,
        *,
        num_threads: int = DEFAULT_NUM_THREADS,
        max_total_len: int = DEFAULT_MAX_TOTAL_LEN,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_speech_duration: float = DEFAULT_MAX_SPEECH_DURATION,
    ):
        self._model_dir = Path(model_dir) if model_dir else None
        self._vad_model_path = Path(vad_model_path) if vad_model_path else None
        self.num_threads = num_threads
        self.max_total_len = max_total_len
        self.max_new_tokens = max_new_tokens
        self.max_speech_duration = max_speech_duration
        self._recognizer = None
        self._loaded_hotwords: str | None = None

    def _resolve_model_files(self) -> tuple[str, str, str, str]:
        qdir = self._model_dir or get_qwen3_model_dir()
        conv = qdir / "conv_frontend.onnx"
        enc_matches = list(qdir.glob("encoder*.onnx"))
        dec_matches = list(qdir.glob("decoder*.onnx"))
        tok = qdir / "tokenizer"
        if not (conv.is_file() and enc_matches and dec_matches and tok.is_dir()):
            raise FileNotFoundError(f"Qwen3-ASR 模型文件不完整：{qdir}")
        return str(conv), str(enc_matches[0]), str(dec_matches[0]), str(tok)

    def _get_recognizer(self, hotwords: str = ""):
        if self._recognizer is not None and self._loaded_hotwords == hotwords:
            return self._recognizer
        sherpa_onnx = import_sherpa_onnx()
        conv, enc, dec, tok = self._resolve_model_files()
        t0 = time.perf_counter()
        logger.info(
            "Loading Qwen3-ASR 0.6B INT8 (threads=%d, max_total_len=%d, max_new_tokens=%d, hotwords=%s)...",
            self.num_threads,
            self.max_total_len,
            self.max_new_tokens,
            "ON" if hotwords else "OFF",
        )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=conv,
            encoder=enc,
            decoder=dec,
            tokenizer=tok,
            num_threads=self.num_threads,
            sample_rate=16000,
            provider="cpu",
            debug=False,
            max_total_len=self.max_total_len,
            max_new_tokens=self.max_new_tokens,
            hotwords=hotwords,
        )
        self._loaded_hotwords = hotwords
        logger.info("Qwen3-ASR loaded in %.1fs", time.perf_counter() - t0)
        return self._recognizer

    def _write_status(self, work_dir: Path | None, stage: str, progress: float, msg: str = "") -> None:
        if work_dir is None:
            return
        try:
            d = Path(work_dir)
            d.mkdir(parents=True, exist_ok=True)
            status = {"stage": stage, "progress": round(progress, 3), "msg": msg, "ts": time.time()}
            (d / "status.json").write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _state_path(self, work_dir: Path | None) -> Path | None:
        if work_dir is None:
            return None
        return Path(work_dir) / "transcribe" / "qwen3_state.json"

    def _load_state(self, state_path: Path | None, audio_size: int, hotwords: str, fp: str) -> list[dict]:
        if state_path is None or not state_path.is_file():
            return []
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if (
            data.get("audio_size") == audio_size
            and data.get("hotwords") == hotwords
            and data.get("boundaries_fp") == fp
            and isinstance(data.get("results"), list)
        ):
            return list(data["results"])
        return []

    def _save_state(
        self, state_path: Path | None, audio_size: int, hotwords: str, fp: str, results: list[dict]
    ) -> None:
        if state_path is None:
            return
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(
                json.dumps(
                    {
                        "audio_size": audio_size,
                        "hotwords": hotwords,
                        "boundaries_fp": fp,
                        "results": results,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.debug("保存 qwen3_state.json 失败：%s", exc)

    def transcribe(
        self,
        audio_path: Path,
        duration_sec: float | None = None,
        *,
        work_dir: Path | None = None,
        jobs: int = 1,  # noqa: ARG002 - 接口兼容
        speaker_segments: list[dict] | None = None,
        hotwords: str = "",
        no_diarization: bool = False,
    ) -> TranscriptResult:
        audio_path = Path(audio_path)
        samples, sr = read_wav_float32(audio_path)
        actual_dur = duration_sec or (len(samples) / sr if sr else 0.0)
        vad_path = self._vad_model_path or get_vad_model_path()
        default_spk = None if no_diarization else "SPEAKER_00"

        self._write_status(work_dir, "prepare", 0.02, "切分解码单元")
        units = build_decode_units(
            samples,
            sr,
            speaker_segments=speaker_segments,
            max_speech_duration=self.max_speech_duration,
            vad_model_path=vad_path,
            default_speaker=default_spk,
        )
        total = len(units)
        if total == 0:
            self._write_status(work_dir, "done", 1.0, "未检测到有效语音")
            return TranscriptResult(raw_text="", segments=[], duration_sec=actual_dur, cost_yuan=0.0)

        mode_label = "按说话人边界切段" if speaker_segments else "整片 Silero VAD"
        logger.info("Qwen3-ASR 解码开始：%d 段（%s，时长 %.1fs）", total, mode_label, actual_dur)

        audio_size = audio_path.stat().st_size if audio_path.exists() else 0
        fp = _boundaries_fingerprint(units)
        state_path = self._state_path(work_dir)
        results = self._load_state(state_path, audio_size, hotwords, fp)
        if results:
            logger.info("命中 Qwen3 断点续跑缓存：已完成 %d/%d 段", len(results), total)

        if len(results) < total:
            rec = self._get_recognizer(hotwords=hotwords)
            self._write_status(work_dir, "loaded", 0.05, "Qwen3-ASR 已加载")
            t_start = time.perf_counter()
            for idx in range(len(results), total):
                u = units[idx]
                s_idx = max(0, int(round(u["start"] * sr)))
                e_idx = min(len(samples), int(round(u["end"] * sr)))
                wav_seg = samples[s_idx:e_idx]
                text = ""
                if len(wav_seg) > 0:
                    stream = rec.create_stream()
                    stream.accept_waveform(sr, wav_seg)
                    rec.decode_stream(stream)
                    text = (stream.result.text or "").strip()
                seg_item: dict = {
                    "start_time": u["start"],
                    "end_time": u["end"],
                    "text": text,
                }
                if u.get("speaker") is not None:
                    seg_item["speaker"] = u["speaker"]
                results.append(seg_item)

                done = idx + 1
                if done % CHECKPOINT_INTERVAL == 0 or done == total:
                    self._save_state(state_path, audio_size, hotwords, fp, results)
                    self._write_status(
                        work_dir,
                        "transcribe",
                        0.05 + 0.9 * done / total,
                        f"Qwen3 解码 {done}/{total} 段",
                    )
                    elapsed = time.perf_counter() - t_start
                    logger.info("  Qwen3 进度 %d/%d（已耗时 %.1fs）", done, total, elapsed)

        non_empty = [r for r in results if r.get("text")]
        raw_text = "\n".join(r["text"] for r in non_empty)
        self._write_status(work_dir, "done", 1.0, "转写完成")
        return TranscriptResult(
            raw_text=raw_text,
            segments=non_empty,
            duration_sec=actual_dur,
            cost_yuan=0.0,
        )

    def shutdown(self) -> None:
        self._recognizer = None
        self._loaded_hotwords = None
