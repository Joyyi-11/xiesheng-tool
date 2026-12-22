"""说话人人数预检（probe）——**在跑分离与转写之前**判断该用单人直通还是多簇分离。

底层已切换至纯 ONNX（``src.diarization.onnx_diarizer``），零 PyTorch 依赖：
1. ``sweep`` 多 K 扫描：强制切成 K 个簇时的余弦**轮廓系数**与各簇占比；
2. ``forced_k``：``estimate_speakers(min_k=2)`` 绕开 ``sim_p10 >= 0.16`` 短路后的 GMM-BIC 结果；
3. ``sim_p10`` / ``auto_reason``：是否命中单说话人短路（命中即说明自动估 K 不可信）。

``suggest()`` 只在「存在 K>=2 且轮廓系数达标、且每簇都不是碎片」时返回
``backend="onnx"`` 与显式人数 ``K``；否则返回 ``backend="solo"``（跳过全量分离）。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# 轮廓系数门槛：低于此值说明簇在 embedding 空间里仍挤成一团，强制多 K 无意义。
SILHOUETTE_MIN = 0.12
# 真实说话人的最小段数占比：低于此值视为碎片簇而非一个人（#757 主播 Lenny 占 32%）。
MIN_CLUSTER_SHARE = 0.05
# 短路阈值，仅用于标注解释。
SHORT_CIRCUIT_P10 = 0.16
# 预检抽样段数硬上限：封顶 120 段。
DEFAULT_MAX_SAMPLES = 120


def _l2norm(mat):
    import numpy as np

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def cosine_sim_p10(embeddings) -> float:
    """embedding 两两余弦相似度的 10 分位。"""
    import numpy as np

    mat = _l2norm(np.asarray(embeddings, dtype="float32"))
    n = mat.shape[0]
    if n < 2:
        return 0.0
    sim = mat @ mat.T
    mask = ~np.eye(n, dtype=bool)
    return float(np.percentile(sim[mask], 10))


def silhouette_cosine(embeddings, labels) -> float:
    """余弦距离下的轮廓系数均值；簇数 < 2 时返回 0.0。"""
    import numpy as np

    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return 0.0
    mat = _l2norm(np.asarray(embeddings, dtype="float32"))
    dist = 1.0 - mat @ mat.T
    unique = sorted(set(labels.tolist()))
    sils = []
    for i in range(len(labels)):
        own = labels[i]
        same = labels == own
        same_cnt = int(same.sum()) - 1
        if same_cnt <= 0:
            continue
        a_i = dist[i][same].sum() / same_cnt
        b_i = min(float(dist[i][labels == u].mean()) for u in unique if u != own)
        denom = max(a_i, b_i)
        sils.append(0.0 if denom == 0 else (b_i - a_i) / denom)
    return float(sum(sils) / len(sils)) if sils else 0.0


def _subsample_indices(n: int, ratio: float, max_samples: int | None = None) -> list[int]:
    """按时间顺序均匀抽样索引（先按 ratio，再按 max_samples 封顶）。"""
    if n <= 0:
        return []
    if ratio >= 1.0:
        indices = list(range(n))
    else:
        k = max(1, int(n * ratio))
        if k >= n:
            indices = list(range(n))
        else:
            step = n / float(k)
            indices = [int(i * step) for i in range(k)]
    if max_samples is not None and max_samples > 0 and len(indices) > max_samples:
        step = len(indices) / float(max_samples)
        indices = [indices[int(i * step)] for i in range(max_samples)]
    return indices


def _subsample_uniform(speech_segments, ratio: float, max_samples: int | None = None):
    """按时间顺序均匀抽样 VAD 段。"""
    indices = _subsample_indices(len(speech_segments), ratio, max_samples=max_samples)
    return [speech_segments[i] for i in indices]


def probe_diarization(
    audio_path: str | Path,
    sample_ratio: float = 1.0,
    max_k: int = 6,
    *,
    max_samples: int | None = DEFAULT_MAX_SAMPLES,
    return_cache: bool = False,
) -> dict:
    """跑纯 ONNX VAD + 声纹 embedding + 多 K 扫描，返回人数与可分性诊断。"""
    from src.diarization import onnx_diarizer as od

    audio_path = Path(audio_path)
    t0 = time.time()
    speech = od.run_vad_onnx(audio_path)
    t_vad = time.time() - t0

    kept_indices = _subsample_indices(len(speech), sample_ratio, max_samples=max_samples)
    kept = [speech[i] for i in kept_indices]
    t1 = time.time()
    emb, subs = od.extract_embeddings_onnx(audio_path, kept)
    t_emb = time.time() - t1

    sim_p10 = cosine_sim_p10(emb)

    try:
        auto_k, auto_details = od.estimate_speakers(emb)
        auto_reason = (
            auto_details.get("reason")
            if isinstance(auto_details, dict)
            else getattr(auto_details, "reason", None)
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("自动估 K 失败：%s", exc)
        auto_k, auto_reason = 1, "error"
    try:
        forced_k, _ = od.estimate_speakers(emb, min_k=2, max_k=max_k)
    except Exception as exc:  # pragma: no cover
        logger.warning("绕短路估 K 失败：%s", exc)
        forced_k = max_k

    total = len(subs) or 1
    sweep: dict[int, dict] = {}
    for k in range(2, max_k + 1):
        try:
            labels, _ = od.cluster_speakers(emb, num_speakers=k)
        except Exception as exc:  # pragma: no cover
            logger.warning("K=%d 聚类失败：%s", k, exc)
            continue
        counts: dict[int, int] = {}
        for lb in labels.tolist() if hasattr(labels, "tolist") else labels:
            counts[int(lb)] = counts.get(int(lb), 0) + 1
        shares = {c: round(v / total, 4) for c, v in sorted(counts.items())}
        sweep[k] = {
            "silhouette": round(silhouette_cosine(emb, labels), 4),
            "shares": shares,
            "min_share": min(shares.values()) if shares else 0.0,
        }

    res = {
        "audio": str(audio_path),
        "vad_segments": len(speech),
        "embedded_segments": len(subs),
        "sample_ratio": sample_ratio,
        "sim_p10": round(sim_p10, 4),
        "hit_short_circuit": bool(auto_reason == "cosine_similarity_single_speaker"),
        "auto_k": int(auto_k),
        "auto_reason": auto_reason,
        "forced_k": int(forced_k),
        "sweep": sweep,
        "elapsed_vad_s": round(t_vad, 1),
        "elapsed_embed_s": round(t_emb, 1),
        "elapsed_total_s": round(time.time() - t0, 1),
    }
    if return_cache:
        res["_cache"] = {
            "speech": speech,
            "kept_indices": kept_indices,
            "embeddings": emb,
            "subsegments": subs,
        }
    return res


def suggest(probe_result: dict) -> dict:
    """按三层判据给出分离建议，返回 ``{"backend", "num_speakers", "reason"}``。

    - 多人声学可分：``backend="onnx"``, ``num_speakers=k``；
    - 单人或不可分：``backend="solo"``, ``num_speakers=None``。
    """
    sweep = probe_result.get("sweep") or {}
    candidates = [
        k
        for k in sweep
        if sweep[k]["silhouette"] >= SILHOUETTE_MIN
        and sweep[k]["min_share"] >= MIN_CLUSTER_SHARE
    ]
    hit = probe_result.get("hit_short_circuit")

    if candidates:
        k = max(candidates, key=lambda kk: sweep[kk]["silhouette"])
        info = sweep[k]
        minority = sorted(info["shares"].values())[0]
        note = (
            f"（注：自动估 K 命中 sim_p10>={SHORT_CIRCUIT_P10} 短路，"
            f"实为 sim_p10={probe_result.get('sim_p10')}，该结果不可信）"
            if hit
            else ""
        )
        warn = (
            f"；最小簇仅占 {minority:.1%}，可能是插入的原声片段而非第三位说话人，映射时留意"
            if minority < 0.15
            else ""
        )
        extras = [
            f"K={kk}:{sweep[kk]['silhouette']:.2f}"
            for kk in sorted(sweep)
            if kk != k and kk >= k
        ]
        return {
            "backend": "onnx",
            "num_speakers": k,
            "reason": (
                f"声学可分 {k} 人：K={k} 轮廓系数 {info['silhouette']:.2f}"
                f"（其余候选 {' '.join(extras)}），最小簇占比 {info['min_share']:.1%}"
                f"——必须显式指定人数，否则会塌成 1 簇{note}{warn}"
            ),
        }

    second = sorted(sweep, reverse=True)[0] if sweep else None
    detail = ""
    if second:
        detail = (
            f"（最优候选 K={second} 轮廓系数仅 {sweep[second]['silhouette']:.2f}"
            f"，最小簇占比 {sweep[second]['min_share']:.1%}）"
        )
    return {
        "backend": "solo",
        "num_speakers": None,
        "reason": f"未找到可分的多簇形态{detail}，按单人直通 SPEAKER_00 处理",
    }


def main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="纯 ONNX 说话人人数预检")
    ap.add_argument("audio", help="音频路径（16k mono WAV）")
    ap.add_argument("--sample-ratio", type=float, default=1.0, help="VAD 段抽样比例（降本）")
    ap.add_argument("--max-k", type=int, default=6, help="扫描的最大 K")
    args = ap.parse_args()

    res = probe_diarization(args.audio, args.sample_ratio, max_k=args.max_k)
    res["suggestion"] = suggest(res)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
