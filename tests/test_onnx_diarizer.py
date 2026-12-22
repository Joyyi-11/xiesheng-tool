"""纯 ONNX 说话人分离（onnx_diarizer）纯逻辑单测。"""

import numpy as np

from src.diarization import onnx_diarizer as od


def test_build_diarization_segments_splits_within_same_vad_segment():
    speech = [od.SpeechSegment(start=0.0, end=10.0)]
    subs = [
        od.SubSegment(start=0.0, end=1.2, parent_idx=0),
        od.SubSegment(start=0.6, end=1.8, parent_idx=0),
        od.SubSegment(start=4.0, end=5.2, parent_idx=0),
        od.SubSegment(start=4.6, end=5.8, parent_idx=0),
        od.SubSegment(start=8.0, end=9.2, parent_idx=0),
    ]
    labels = np.array([0, 0, 1, 1, 1])
    turns = od.build_diarization_segments(speech, subs, labels)
    assert len(turns) == 2
    assert turns[0]["speaker"] == "SPEAKER_00"
    assert turns[1]["speaker"] == "SPEAKER_01"
    assert turns[0]["start"] == 0.0
    assert turns[1]["end"] == 10.0
    # 切换点位于异类相邻子窗中点：(1.8 + 4.0) / 2 = 2.9
    assert abs(turns[0]["end"] - 2.9) < 0.01
    assert abs(turns[1]["start"] - 2.9) < 0.01


def test_build_diarization_segments_assigns_short_unlabeled_to_nearest():
    speech = [
        od.SpeechSegment(start=0.0, end=0.2),
        od.SpeechSegment(start=1.0, end=3.0),
        od.SpeechSegment(start=10.0, end=12.0),
    ]
    subs = [
        od.SubSegment(start=1.0, end=2.2, parent_idx=1),
        od.SubSegment(start=10.0, end=11.2, parent_idx=2),
    ]
    labels = np.array([1, 0])
    turns = od.build_diarization_segments(speech, subs, labels, merge_gap=0.2)
    assert turns[0]["speaker"] == "SPEAKER_01"
    assert turns[0]["end"] == 0.2
    assert turns[-1]["speaker"] == "SPEAKER_00"


def test_build_diarization_segments_smooths_single_glitch():
    speech = [od.SpeechSegment(start=0.0, end=10.0)]
    subs = [
        od.SubSegment(start=0.0, end=1.2, parent_idx=0),
        od.SubSegment(start=2.0, end=2.8, parent_idx=0),  # 0.8s 孤立毛刺
        od.SubSegment(start=3.5, end=4.7, parent_idx=0),
    ]
    labels = np.array([0, 1, 0])
    turns = od.build_diarization_segments(speech, subs, labels)
    assert len(turns) == 1
    assert turns[0]["speaker"] == "SPEAKER_00"
    assert turns[0]["start"] == 0.0 and turns[0]["end"] == 10.0


def test_estimate_and_cluster_speakers_separates_two_orthogonal_clusters():
    rng = np.random.default_rng(7)
    a = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (12, 1)) + rng.normal(0, 0.03, (12, 4))
    b = np.tile(np.array([0.0, 1.0, 0.0, 0.0]), (12, 1)) + rng.normal(0, 0.03, (12, 4))
    emb = np.vstack([a, b]).astype(np.float32)

    k, details = od.estimate_speakers(emb, min_k=1, max_k=4)
    assert k == 2
    assert details["method"] == "gmm_bic"

    labels, _ = od.cluster_speakers(emb, num_speakers=2)
    assert len(set(labels[:12].tolist())) == 1
    assert len(set(labels[12:].tolist())) == 1
    assert labels[0] != labels[12]


def test_estimate_speakers_detects_single_speaker_short_circuit():
    rng = np.random.default_rng(1)
    emb = (np.tile(np.array([1.0, 0.2, 0.0]), (10, 1)) + rng.normal(0, 0.02, (10, 3))).astype(np.float32)
    k, details = od.estimate_speakers(emb, min_k=1, max_k=4)
    assert k == 1
    assert details["reason"] == "cosine_similarity_single_speaker"
