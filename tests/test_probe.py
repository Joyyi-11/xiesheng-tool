"""纯 ONNX 分离前人数预检 ``suggest()`` 的判据单测。"""

import json

import numpy as np
import pytest

from src.diarization.probe import (
    DEFAULT_MAX_SAMPLES,
    MIN_CLUSTER_SHARE,
    SILHOUETTE_MIN,
    _subsample_indices,
    probe_diarization,
    suggest,
)

SWEEP_757 = {
    2: {"silhouette": 0.3098, "min_share": 0.3225, "shares": {0: 0.6775, 1: 0.3225}},
    3: {"silhouette": 0.1383, "min_share": 0.3144, "shares": {0: 0.3144, 1: 0.3225, 2: 0.3631}},
    4: {"silhouette": 0.0825, "min_share": 0.0850, "shares": {0: 0.3482, 1: 0.3279, 2: 0.0850, 3: 0.2389}},
}

SWEEP_28 = {
    2: {"silhouette": 0.0712, "min_share": 0.3100, "shares": {0: 0.6900, 1: 0.3100}},
    3: {"silhouette": 0.0600, "min_share": 0.1000, "shares": {0: 0.6000, 1: 0.3000, 2: 0.1000}},
}


class TestSuggest:
    def test_two_speaker_interview_is_split(self):
        got = suggest({"sweep": SWEEP_757, "hit_short_circuit": True, "sim_p10": 0.2362})
        assert got["backend"] == "onnx"
        assert got["num_speakers"] == 2

    def test_short_circuit_is_flagged_in_reason(self):
        got = suggest({"sweep": SWEEP_757, "hit_short_circuit": True, "sim_p10": 0.2362})
        assert "sim_p10" in got["reason"]

    def test_no_short_circuit_note_when_not_hit(self):
        got = suggest({"sweep": SWEEP_757, "hit_short_circuit": False, "sim_p10": 0.0696})
        assert "sim_p10" not in got["reason"]

    def test_solo_episode_is_not_misreported(self):
        got = suggest({"sweep": SWEEP_28, "hit_short_circuit": True, "sim_p10": 0.3127})
        assert got["backend"] == "solo"
        assert got["num_speakers"] is None

    def test_picks_argmax_not_largest_k(self):
        got = suggest({"sweep": SWEEP_757, "hit_short_circuit": True, "sim_p10": 0.2362})
        assert got["num_speakers"] == 2

    def test_fragment_cluster_is_excluded(self):
        sweep = {
            2: {"silhouette": 0.4014, "min_share": 0.2330, "shares": {0: 0.7670, 1: 0.2330}},
            3: {"silhouette": 0.4149, "min_share": 0.0398, "shares": {0: 0.7585, 1: 0.2017, 2: 0.0398}},
        }
        got = suggest({"sweep": sweep, "hit_short_circuit": False, "sim_p10": 0.0696})
        assert got["num_speakers"] == 2

    def test_silhouette_below_threshold_stays_solo(self):
        sweep = {2: {"silhouette": SILHOUETTE_MIN - 0.01, "min_share": 0.4, "shares": {0: 0.6, 1: 0.4}}}
        got = suggest({"sweep": sweep, "hit_short_circuit": False, "sim_p10": 0.05})
        assert got["backend"] == "solo"

    def test_min_share_below_threshold_stays_solo(self):
        sweep = {2: {"silhouette": 0.5, "min_share": MIN_CLUSTER_SHARE - 0.01, "shares": {0: 0.97, 1: 0.04}}}
        got = suggest({"sweep": sweep, "hit_short_circuit": False, "sim_p10": 0.05})
        assert got["backend"] == "solo"

    def test_empty_sweep_falls_back_to_solo(self):
        got = suggest({"sweep": {}, "hit_short_circuit": False, "sim_p10": None})
        assert got["backend"] == "solo"
        assert got["num_speakers"] is None

    def test_missing_sweep_key_is_tolerated(self):
        got = suggest({"hit_short_circuit": False})
        assert got["backend"] == "solo"


class TestSuggestReason:
    def test_reason_mentions_silhouette_and_share(self):
        got = suggest({"sweep": SWEEP_757, "hit_short_circuit": True, "sim_p10": 0.2362})
        assert "轮廓系数" in got["reason"]
        assert "最小簇" in got["reason"]

    def test_minority_warns_about_possible_clip(self):
        sweep = {2: {"silhouette": 0.40, "min_share": 0.08, "shares": {0: 0.92, 1: 0.08}}}
        got = suggest({"sweep": sweep, "hit_short_circuit": False, "sim_p10": 0.05})
        assert got["num_speakers"] == 2
        assert "原声" in got["reason"]

    def test_reason_is_str_for_all_inputs(self):
        for probe_result in (
            {"sweep": SWEEP_757, "hit_short_circuit": True, "sim_p10": 0.2362},
            {"sweep": SWEEP_28, "hit_short_circuit": True, "sim_p10": 0.3127},
            {"sweep": {}, "hit_short_circuit": False, "sim_p10": None},
        ):
            assert isinstance(suggest(probe_result)["reason"], str)


@pytest.mark.parametrize("backend", ["solo", "onnx"])
def test_result_shape(backend):
    got = suggest({"sweep": SWEEP_757, "hit_short_circuit": True, "sim_p10": 0.2362})
    assert set(got) == {"backend", "num_speakers", "reason"}


def test_subsample_indices_caps_at_max_samples():
    indices = _subsample_indices(1000, ratio=0.5, max_samples=DEFAULT_MAX_SAMPLES)
    assert len(indices) == DEFAULT_MAX_SAMPLES
    assert indices == sorted(set(indices))
    assert indices[0] == 0
    assert indices[-1] < 1000


def test_probe_diarization_return_cache_and_max_samples(monkeypatch):
    from src.diarization import onnx_diarizer as od

    speech = [od.SpeechSegment(start=float(i), end=float(i) + 0.8) for i in range(400)]
    captured = {}

    def fake_run_vad(audio_path):
        return speech

    def fake_extract_embeddings(audio_path, kept):
        captured["kept_len"] = len(kept)
        emb = np.eye(len(kept), dtype="float32")
        subs = [od.SubSegment(start=s.start, end=s.end, parent_idx=idx) for idx, s in enumerate(kept)]
        return emb, subs

    def fake_estimate_speakers(emb, min_k=1, max_k=20):
        return 2, {"reason": "gmm_bic"}

    def fake_cluster_speakers(emb, num_speakers=None):
        labels = np.array([i % num_speakers for i in range(len(emb))])
        return labels, None

    monkeypatch.setattr(od, "run_vad_onnx", fake_run_vad)
    monkeypatch.setattr(od, "extract_embeddings_onnx", fake_extract_embeddings)
    monkeypatch.setattr(od, "estimate_speakers", fake_estimate_speakers)
    monkeypatch.setattr(od, "cluster_speakers", fake_cluster_speakers)

    res_plain = probe_diarization("dummy.wav", sample_ratio=0.5, max_k=3, max_samples=50)
    assert captured["kept_len"] == 50
    assert "_cache" not in res_plain
    json.dumps(res_plain)

    res_cached = probe_diarization("dummy.wav", sample_ratio=0.5, max_k=3, max_samples=50, return_cache=True)
    assert "_cache" in res_cached
    cache = res_cached["_cache"]
    assert cache["speech"] == speech
    assert len(cache["kept_indices"]) == 50
    assert len(cache["subsegments"]) == 50
    assert cache["embeddings"].shape == (50, 50)
