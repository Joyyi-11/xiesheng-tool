"""纯 ONNX 说话人分离底座（零 PyTorch / torchaudio / diarize 依赖）。

架构：
1. ``sherpa_onnx.VoiceActivityDetector`` + ``silero_vad.onnx``（纯 C++ Silero VAD）；
2. ``sherpa_onnx.SpeakerEmbeddingExtractor`` + ``3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx``
   （滑窗纯内存切片提取声纹，消灭原 ``diarize`` 数千次临时 WAV 磁盘 I/O）；
3. ``numpy + scikit-learn`` 完成余弦相似度、GMM-BIC 估 K、谱聚类与球面质心精修。
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)

# ── 路径常量 ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_PYDEPS_DIR = REPO_ROOT / "tools" / "pydeps"
VAD_MODEL_NAME = "silero_vad.onnx"
SPEAKER_MODEL_NAME = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
QWEN3_MODEL_DIR_NAME = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"

# ── 滑窗与聚类常量（与原 diarize 口径对齐）───────────────────────────────────
MIN_SEGMENT_DURATION: float = 0.4
EMBEDDING_WINDOW: float = 1.2
EMBEDDING_STEP: float = 0.6
_SILHOUETTE_K_BONUS: float = 0.04
_MAX_AFFINITY_N: int = 5000
_SINGLE_SPEAKER_SIM_P10: float = 0.16


@dataclass(frozen=True)
class SpeechSegment:
    """VAD 检出的单段语音区间（秒）。"""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class SubSegment:
    """声纹滑窗子段（记录起止秒数与所属 VAD 段索引）。"""

    start: float
    end: float
    parent_idx: int


def import_sherpa_onnx():
    """优先从系统环境导入 ``sherpa_onnx``，否则回退加载 ``tools/pydeps``。"""
    try:
        import sherpa_onnx

        return sherpa_onnx
    except ImportError:
        pass
    if LOCAL_PYDEPS_DIR.is_dir():
        pydeps_str = str(LOCAL_PYDEPS_DIR)
        if pydeps_str not in sys.path:
            sys.path.insert(0, pydeps_str)
        try:
            import sherpa_onnx

            return sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                f"无法从 {LOCAL_PYDEPS_DIR} 导入 sherpa_onnx：{exc}"
            ) from exc
    raise RuntimeError(
        "未安装 sherpa-onnx，且未找到本地隔离运行时 tools/pydeps。"
        "请安装：pip install sherpa-onnx 或将运行包放入 tools/pydeps。"
    )


def resolve_models_dir() -> Path:
    """解析 ONNX 模型根目录（环境变量 ``XIESHENG_MODELS_DIR`` > ``<repo>/models``）。"""
    env_dir = os.getenv("XIESHENG_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return REPO_ROOT / "models"


def get_vad_model_path() -> Path:
    p = resolve_models_dir() / VAD_MODEL_NAME
    if not p.is_file():
        raise FileNotFoundError(f"未找到 Silero VAD ONNX 模型：{p}")
    return p


def get_speaker_model_path() -> Path:
    p = resolve_models_dir() / SPEAKER_MODEL_NAME
    if not p.is_file():
        raise FileNotFoundError(f"未找到说话人声纹 ONNX 模型：{p}")
    return p


def get_qwen3_model_dir() -> Path:
    p = resolve_models_dir() / QWEN3_MODEL_DIR_NAME
    if not p.is_dir():
        raise FileNotFoundError(f"未找到 Qwen3-ASR 0.6B INT8 模型目录：{p}")
    return p


def read_wav_float32(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """读取音频为单声道 ``float32`` numpy 数组与采样率。"""
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def run_vad_samples(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold: float = 0.45,
    min_speech_duration: float = 0.2,
    min_silence_duration: float = 0.1,
    max_speech_duration: float = 30.0,
    window_size: int = 512,
    vad_model_path: str | Path | None = None,
) -> list[SpeechSegment]:
    """对内存中的单声道音频数组执行纯 C++ Silero VAD。"""
    sherpa_onnx = import_sherpa_onnx()
    model_path = str(vad_model_path or get_vad_model_path())
    vad_cfg = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=model_path,
            threshold=threshold,
            min_silence_duration=min_silence_duration,
            min_speech_duration=min_speech_duration,
            max_speech_duration=max_speech_duration,
            window_size=window_size,
        ),
        sample_rate=sample_rate,
        num_threads=1,
        debug=False,
    )
    buffer_sec = max(30, int(max_speech_duration) + 15)
    vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=buffer_sec)

    segments: list[SpeechSegment] = []
    n = len(samples)
    for i in range(0, n, window_size):
        vad.accept_waveform(samples[i : i + window_size])
        while not vad.empty():
            seg = vad.front
            st = seg.start / sample_rate
            ed = (seg.start + len(seg.samples)) / sample_rate
            segments.append(SpeechSegment(start=round(st, 3), end=round(ed, 3)))
            vad.pop()
    vad.flush()
    while not vad.empty():
        seg = vad.front
        st = seg.start / sample_rate
        ed = (seg.start + len(seg.samples)) / sample_rate
        segments.append(SpeechSegment(start=round(st, 3), end=round(ed, 3)))
        vad.pop()
    return segments


def run_vad_onnx(
    audio_path: str | Path,
    *,
    threshold: float = 0.45,
    min_speech_duration: float = 0.2,
    min_silence_duration: float = 0.1,
    max_speech_duration: float = 30.0,
) -> list[SpeechSegment]:
    """用 ``sherpa_onnx`` + ``silero_vad.onnx`` 检测音频中的语音区间。"""
    samples, sr = read_wav_float32(audio_path)
    segments = run_vad_samples(
        samples,
        sr,
        threshold=threshold,
        min_speech_duration=min_speech_duration,
        min_silence_duration=min_silence_duration,
        max_speech_duration=max_speech_duration,
    )
    total_speech = sum(seg.duration for seg in segments)
    logger.info(
        "ONNX VAD complete: %d speech segments, %.1f seconds of speech",
        len(segments),
        total_speech,
    )
    return segments


def extract_embeddings_onnx(
    audio_path: str | Path,
    speech_segments: list[SpeechSegment],
    *,
    num_threads: int = 4,
    speaker_model_path: str | Path | None = None,
) -> tuple[np.ndarray, list[SubSegment]]:
    """纯内存滑窗切片提取说话人声纹 embedding（零临时文件 I/O）。"""
    sherpa_onnx = import_sherpa_onnx()
    model_path = str(speaker_model_path or get_speaker_model_path())

    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=model_path,
        num_threads=num_threads,
        provider="cpu",
    )
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    dim = extractor.dim

    audio_data, sr = read_wav_float32(audio_path)
    embeddings: list[np.ndarray] = []
    subsegments: list[SubSegment] = []

    for idx, seg in enumerate(speech_segments):
        seg_duration = seg.duration
        if seg_duration < MIN_SEGMENT_DURATION:
            continue

        if seg_duration <= EMBEDDING_WINDOW * 1.5:
            windows = [(seg.start, seg.end)]
        else:
            windows = []
            win_start = seg.start
            while win_start + MIN_SEGMENT_DURATION < seg.end:
                win_end = min(win_start + EMBEDDING_WINDOW, seg.end)
                windows.append((win_start, win_end))
                win_start += EMBEDDING_STEP

        for win_start, win_end in windows:
            s_idx = max(0, int(round(win_start * sr)))
            e_idx = min(len(audio_data), int(round(win_end * sr)))
            chunk = audio_data[s_idx:e_idx]
            if len(chunk) < int(MIN_SEGMENT_DURATION * sr * 0.5):
                continue
            stream = extractor.create_stream()
            stream.accept_waveform(sr, chunk)
            stream.input_finished()
            if not extractor.is_ready(stream):
                continue
            emb = extractor.compute(stream)
            if emb is None:
                continue
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            if vec.size == 0 or not np.all(np.isfinite(vec)):
                continue
            embeddings.append(vec)
            subsegments.append(
                SubSegment(start=round(win_start, 3), end=round(win_end, 3), parent_idx=idx)
            )

    if not embeddings:
        return np.empty((0, dim), dtype=np.float32), []
    mat = np.stack(embeddings, axis=0)
    logger.info("Extracted %d ONNX speaker embeddings (dim=%d)", mat.shape[0], mat.shape[1])
    return mat, subsegments


def estimate_speakers(
    embeddings: np.ndarray,
    min_k: int = 1,
    max_k: int = 20,
) -> tuple[int, dict[str, Any]]:
    """GMM-BIC 自动估 K（含与原 diarize 一致的 ``sim_p10 >= 0.16`` 单人短路检测）。"""
    n = embeddings.shape[0]
    if n == 0:
        return max(1, min_k), {"method": "gmm_bic", "best_k": max(1, min_k), "reason": "no_embeddings"}

    emb = normalize(embeddings, norm="l2")
    if n < 4:
        return max(1, min_k), {"method": "gmm_bic", "best_k": max(1, min_k), "reason": "too_few_samples"}

    sim_matrix = cosine_similarity(emb)
    mask = ~np.eye(n, dtype=bool)
    sim_p10 = float(np.percentile(sim_matrix[mask], 10))
    if sim_p10 >= _SINGLE_SPEAKER_SIM_P10 and min_k <= 1:
        return 1, {
            "method": "gmm_bic",
            "best_k": 1,
            "reason": "cosine_similarity_single_speaker",
            "cosine_sim_p10": round(sim_p10, 4),
        }

    actual_pca = min(8, n - 1, emb.shape[1])
    emb_pca = PCA(n_components=actual_pca, random_state=42).fit_transform(emb)
    k_upper = max(min_k + 1, min(max_k + 1, n // 2 + 1))
    k_to_bic: dict[int, float] = {}
    for k in range(min_k, k_upper):
        try:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=42,
                n_init=5,
                max_iter=300,
            )
            gmm.fit(emb_pca)
            k_to_bic[k] = float(gmm.bic(emb_pca))
        except Exception:
            continue

    if not k_to_bic:
        return min_k, {"method": "gmm_bic", "best_k": min_k, "reason": "gmm_failed"}

    best_k = min(k_to_bic, key=k_to_bic.get)  # type: ignore[arg-type]
    return best_k, {
        "method": "gmm_bic",
        "best_k": best_k,
        "pca_dim": actual_pca,
        "cosine_sim_p10": round(sim_p10, 4),
        "k_bics": {k: round(b, 1) for k, b in sorted(k_to_bic.items())},
    }


def _refine_labels_spherical(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    max_iter: int = 8,
) -> np.ndarray:
    """球面质心迭代精修，压低滑窗抖动。"""
    n = len(embeddings)
    if n == 0:
        return labels
    unique_labels = sorted({int(lb) for lb in labels})
    k = len(unique_labels)
    if k <= 1:
        return np.zeros(n, dtype=int)

    label_map = {lb: idx for idx, lb in enumerate(unique_labels)}
    refined = np.array([label_map[int(lb)] for lb in labels], dtype=int)
    emb = normalize(embeddings, norm="l2")

    for _ in range(max_iter):
        centroids = np.zeros((k, emb.shape[1]), dtype=np.float32)
        valid = np.zeros(k, dtype=bool)
        for lb in range(k):
            members = emb[refined == lb]
            if len(members) == 0:
                continue
            c = members.mean(axis=0)
            norm = float(np.linalg.norm(c))
            if norm > 0:
                centroids[lb] = c / norm
                valid[lb] = True
        if not np.all(valid):
            break
        updated = np.argmax(emb @ centroids.T, axis=1)
        if len(set(updated.tolist())) < k or np.array_equal(updated, refined):
            break
        refined = updated
    return refined


def _cluster_spectral_core(embeddings: np.ndarray, k: int) -> np.ndarray:
    affinity = (cosine_similarity(embeddings) + 1.0) / 2.0
    np.fill_diagonal(affinity, 1.0)
    affinity = np.maximum(affinity, 0.0)
    sc = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=42,
        n_init=10,
    )
    labels = sc.fit_predict(affinity)
    return _refine_labels_spherical(embeddings, labels)


def cluster_spectral(embeddings: np.ndarray, k: int) -> np.ndarray:
    """余弦亲和矩阵谱聚类；``N > 5000`` 时自动走固定种子子样本 + 最近质心归属。"""
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=int)
    k = min(k, n)
    if k == 1:
        return np.zeros(n, dtype=int)

    if n > _MAX_AFFINITY_N:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(n, size=_MAX_AFFINITY_N, replace=False))
        sub = embeddings[idx]
        sub_labels = _cluster_spectral_core(sub, k)

        emb_n = normalize(embeddings, norm="l2")
        sub_n = normalize(sub, norm="l2")
        centroids = np.zeros((k, sub_n.shape[1]), dtype=np.float32)
        for c in range(k):
            members = sub_n[sub_labels == c]
            if len(members):
                centroid = members.mean(axis=0)
                norm = float(np.linalg.norm(centroid))
                if norm > 0:
                    centroids[c] = centroid / norm
        full_labels = np.argmax(emb_n @ centroids.T, axis=1)
        if len(np.unique(full_labels)) < 2:
            full_labels = np.zeros(n, dtype=int)
            full_labels[idx] = sub_labels
        return _refine_labels_spherical(embeddings, full_labels)

    return _cluster_spectral_core(embeddings, k)


def cluster_speakers(
    embeddings: np.ndarray,
    min_speakers: int = 1,
    max_speakers: int = 20,
    num_speakers: int | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """给定 ``num_speakers`` 直接谱聚类；否则 GMM-BIC + 轮廓系数微调自动估 K。"""
    if len(embeddings) < 2:
        return np.zeros(len(embeddings), dtype=int), None
    if num_speakers is not None:
        if num_speakers < 1:
            raise ValueError(f"num_speakers must be >= 1, got {num_speakers}")
        return cluster_spectral(embeddings, num_speakers), None

    k, details = estimate_speakers(embeddings, min_k=min_speakers, max_k=max_speakers)
    n = len(embeddings)
    if k >= 2:
        lower = max(2, min_speakers, k - 2)
        upper = min(max_speakers, n - 1, k + 3)
        if upper > lower:
            dist = np.maximum(1.0 - (cosine_similarity(embeddings) + 1.0) / 2.0, 0.0)
            best_k, best_labels, best_score = k, None, -1.0
            for c in range(lower, upper + 1):
                labels_c = cluster_spectral(embeddings, c)
                if len(set(labels_c.tolist())) < 2:
                    continue
                sil = float(silhouette_score(dist, labels_c, metric="precomputed"))
                score = sil + _SILHOUETTE_K_BONUS * float(np.log(max(c, 1)))
                if score > best_score:
                    best_k, best_labels, best_score = c, labels_c, score
            if best_labels is not None:
                details["best_k"] = best_k
                return best_labels, details
    return cluster_spectral(embeddings, k), details


def build_diarization_segments(
    speech: list[SpeechSegment],
    subsegments: list[SubSegment],
    labels: np.ndarray,
    embeddings: np.ndarray | None = None,  # noqa: ARG001 - 保留签名兼容
    *,
    merge_gap: float = 0.5,
) -> list[dict]:
    """将滑窗子段标签还原为时间轴说话人段。

    关键优化：同一长 VAD 段内若相邻子窗属于不同说话人，在中点处切开，
    保留约 0.6s 级换人边界（避免把两人无缝接话吞进同一人）。
    """
    if not speech:
        return []
    if not subsegments or len(labels) == 0:
        return [
            {"start": round(seg.start, 3), "end": round(seg.end, 3), "speaker": "SPEAKER_00"}
            for seg in speech
        ]

    by_parent: dict[int, list[tuple[SubSegment, int]]] = {}
    for sub, lb in zip(subsegments, labels):
        by_parent.setdefault(sub.parent_idx, []).append((sub, int(lb)))

    raw_turns: list[dict] = []
    unlabeled: list[tuple[int, SpeechSegment]] = []

    for idx, seg in enumerate(speech):
        items = by_parent.get(idx)
        if not items:
            unlabeled.append((idx, seg))
            continue
        items.sort(key=lambda pair: (pair[0].start, pair[0].end))

        # 先合并连续同标签子窗，保留说话人切换点
        runs: list[list] = []  # [start, end, label]
        for sub, lb in items:
            if runs and runs[-1][2] == lb:
                runs[-1][1] = max(runs[-1][1], sub.end)
            else:
                runs.append([sub.start, sub.end, lb])

        # 去掉孤立单子窗毛刺（前后同说话人夹着极短异类窗）
        if len(runs) >= 3:
            cleaned: list[list] = [runs[0]]
            for i in range(1, len(runs) - 1):
                prev_r, cur_r, next_r = cleaned[-1], runs[i], runs[i + 1]
                cur_dur = cur_r[1] - cur_r[0]
                if prev_r[2] == next_r[2] and cur_r[2] != prev_r[2] and cur_dur <= EMBEDDING_WINDOW * 0.9:
                    prev_r[1] = max(prev_r[1], cur_r[1])
                else:
                    cleaned.append(cur_r)
            last_r = runs[-1]
            if cleaned and cleaned[-1][2] == last_r[2]:
                cleaned[-1][1] = max(cleaned[-1][1], last_r[1])
            else:
                cleaned.append(last_r)
            runs = cleaned

        # 将切换点设在相邻异类窗中点，首尾对齐父 VAD 段边界
        for i, (st, ed, lb) in enumerate(runs):
            seg_start = seg.start if i == 0 else (runs[i - 1][1] + st) / 2.0
            seg_end = seg.end if i == len(runs) - 1 else (ed + runs[i + 1][0]) / 2.0
            if seg_end <= seg_start:
                continue
            raw_turns.append({
                "start": round(seg_start, 3),
                "end": round(seg_end, 3),
                "speaker": f"SPEAKER_{lb:02d}",
            })

    # 短语音段（< 0.4s，未提 embedding）归属最近相邻说话人
    if unlabeled and raw_turns:
        for _, seg in unlabeled:
            mid = (seg.start + seg.end) / 2.0
            nearest = min(
                raw_turns,
                key=lambda t: 0.0 if t["start"] <= mid <= t["end"] else min(abs(mid - t["start"]), abs(mid - t["end"])),
            )
            raw_turns.append({
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "speaker": nearest["speaker"],
            })
    elif unlabeled:
        for _, seg in unlabeled:
            raw_turns.append({
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "speaker": "SPEAKER_00",
            })

    raw_turns.sort(key=lambda t: (t["start"], t["end"]))
    merged: list[dict] = []
    for turn in raw_turns:
        if (
            merged
            and merged[-1]["speaker"] == turn["speaker"]
            and turn["start"] - merged[-1]["end"] <= merge_gap
        ):
            merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
        else:
            merged.append(dict(turn))
    return merged
