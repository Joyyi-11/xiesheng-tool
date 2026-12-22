"""说话人分离调度（纯 ONNX 底座，零 PyTorch 依赖）。"""

from __future__ import annotations

import logging
import re
from copy import copy
from pathlib import Path

import numpy as np

from src.diarization import onnx_diarizer as od

logger = logging.getLogger(__name__)

SPEAKER_GAP = 0.2  # seconds — 同说话人碎片合并间隔上限（跨说话人绝不合并）


def _remap_subsegments(subs: list, index_map: list[int]) -> list:
    """将按子集切片的 SubSegment.parent_idx 重映射回完整 speech 索引。"""
    remapped = []
    for sub in subs:
        new_idx = index_map[sub.parent_idx]
        if hasattr(sub, "model_copy"):
            remapped.append(sub.model_copy(update={"parent_idx": new_idx}))
        elif isinstance(sub, od.SubSegment):
            remapped.append(od.SubSegment(start=sub.start, end=sub.end, parent_idx=new_idx))
        else:
            cloned = copy(sub)
            cloned.parent_idx = new_idx
            remapped.append(cloned)
    return remapped


def _run_with_precomputed(
    audio_path: Path,
    num_speakers: int | None,
    precomputed: dict,
) -> list[dict]:
    """复用 probe 阶段已提取的 VAD 与部分 embedding，只对剩余片段提特征后统一聚类。"""
    speech = list(precomputed.get("speech") or [])
    if not speech:
        return []
    kept_indices = list(precomputed.get("kept_indices") or [])
    kept_set = set(kept_indices)
    rem_indices = [i for i in range(len(speech)) if i not in kept_set]

    probed_emb = np.asarray(precomputed["embeddings"])
    probed_subs = _remap_subsegments(list(precomputed["subsegments"]), kept_indices)

    if rem_indices:
        remaining = [speech[i] for i in rem_indices]
        rem_emb_raw, rem_subs_raw = od.extract_embeddings_onnx(audio_path, remaining)
        rem_emb = np.asarray(rem_emb_raw)
        rem_subs = _remap_subsegments(list(rem_subs_raw), rem_indices)
        all_subs = probed_subs + rem_subs
        if len(probed_emb) and len(rem_emb):
            all_emb = np.vstack([probed_emb, rem_emb])
        elif len(probed_emb):
            all_emb = probed_emb
        else:
            all_emb = rem_emb
    else:
        all_subs = probed_subs
        all_emb = probed_emb

    if len(all_emb) == 0 or not all_subs:
        return []

    order = sorted(
        range(len(all_subs)),
        key=lambda i: (all_subs[i].start, all_subs[i].end, all_subs[i].parent_idx),
    )
    all_subs = [all_subs[i] for i in order]
    all_emb = all_emb[order]

    labels, _ = od.cluster_speakers(all_emb, num_speakers=num_speakers)
    segments = od.build_diarization_segments(speech, all_subs, labels, all_emb)
    logger.info(
        "ONNX diarization done (reused probe VAD+%d/%d segments): %d turns",
        len(kept_indices),
        len(speech),
        len(segments),
    )
    return segments


def run_diarization(
    audio_path: str | Path,
    num_speakers: int | None = None,
    *,
    precomputed: dict | None = None,
) -> list[dict]:
    """对音频运行纯 ONNX 说话人分离，返回 ``[{start, end, speaker}, ...]``。"""
    path = Path(audio_path)
    logger.info("Running ONNX speaker diarization on %s...", path.name)
    if precomputed is not None:
        return _run_with_precomputed(path, num_speakers, precomputed)

    speech = od.run_vad_onnx(path)
    if not speech:
        return []
    embeddings, subsegments = od.extract_embeddings_onnx(path, speech)
    if len(embeddings) == 0 or not subsegments:
        return [
            {"start": seg.start, "end": seg.end, "speaker": "SPEAKER_00"}
            for seg in speech
        ]
    labels, _ = od.cluster_speakers(embeddings, num_speakers=num_speakers)
    segments = od.build_diarization_segments(speech, subsegments, labels, embeddings)
    spk_cnt = len({s["speaker"] for s in segments})
    logger.info("ONNX diarization done: %d speakers, %d turns", spk_cnt, len(segments))
    return segments


def assign_speakers(
    asr_segments: list[dict],
    diarization_segments: list[dict],
) -> list[dict]:
    """将说话人时间轴与 ASR 句段按最大重叠对齐（供 ``--refresh-diarization`` 使用）。"""
    dseg = sorted(diarization_segments, key=lambda d: d["start"])
    n = len(dseg)
    ptr = 0

    labeled = []
    for wseg in asr_segments:
        ws, we = wseg["start_time"], wseg["end_time"]
        while ptr < n and dseg[ptr]["end"] <= ws:
            ptr += 1
        best_overlap, best_speaker = 0.0, "UNKNOWN"
        for k in range(ptr, n):
            if dseg[k]["start"] >= we:
                break
            overlap = min(we, dseg[k]["end"]) - max(ws, dseg[k]["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = dseg[k]["speaker"]
        labeled.append(
            {"speaker": best_speaker, "text": wseg["text"], "start": ws, "end": we}
        )

    merged = []
    for seg in labeled:
        if (
            merged
            and merged[-1]["speaker"] == seg["speaker"]
            and seg["start"] - merged[-1]["end"] <= SPEAKER_GAP
        ):
            merged[-1]["text"] += " " + seg["text"]
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(
                {
                    "speaker": seg["speaker"],
                    "text": seg["text"],
                    "start": seg["start"],
                    "end": seg["end"],
                }
            )
    return merged


def format_labeled_segments(segments: list[dict], max_line_chars: int = 1500) -> str:
    """将带说话人标签的段格式化为 ``[SPEAKER_XX] 文本``，同段超长时按句折行。"""
    out: list[str] = []
    for seg in segments:
        tag = f"[{seg['speaker']}] "
        text = seg["text"]
        chunks = re.split(r"(?<=。|！|？|；)", text)
        buf = ""
        for ch in chunks:
            if len(buf) + len(ch) > max_line_chars:
                if buf:
                    out.append(tag + buf.strip())
                    buf = ""
                out.append(tag + ch.strip())
            else:
                buf += ch
        if buf.strip():
            out.append(tag + buf.strip())
    return "\n".join(out)
