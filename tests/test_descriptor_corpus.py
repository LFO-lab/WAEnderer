import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from stable_audio_wanderer.io.descriptor_corpus import load_descriptor_corpus


def test_legacy_columns_use_names_and_preserve_frame_order():
    data = {
        "manual_desc_names": np.array([
            "spec_flatness", "mfcc_01", "spec_centroid", "chroma_00", "pitch_log_hz", "pitch_conf"
        ]),
        "manual_desc_weighted": np.array([
            [3, 9, 0, 0.2, 0, -0.1], [5, 7, -2, 0.4, 2, 0.1], [1, 8, 6, 0.6, 3, 0.2]
        ]),
    }

    corpus = load_descriptor_corpus(data, expected_frames=3)

    assert corpus.scale == "approximate"
    assert corpus.axis_ids == ("spec_centroid", "spec_flatness")
    np.testing.assert_array_equal(corpus.values, [[0.25, 0.5], [0, 1], [1, 0]])


def test_raw_columns_take_priority_and_drop_unusable_axes():
    data = {
        "descriptor_nav_names": np.array(
            ["spec_centroid", "loudness_log_rms", "spec_spread", "spec_flatness"]
        ),
        "descriptor_nav_values": np.array(
            [[8, 7, 3, np.inf], [1, 7, 4, 1], [29, 7, 7, 2]], dtype=np.float32
        ),
        "manual_desc_names": np.array(["spec_centroid"]),
        "manual_desc_weighted": np.array([[0], [0], [1]]),
    }

    corpus = load_descriptor_corpus(data, expected_frames=3)

    assert corpus.scale == "exact"
    assert corpus.axis_ids == ("spec_centroid", "spec_spread")
    assert corpus.metadata()["default_axes"] == ["spec_centroid", "spec_spread"]
    assert corpus.values.dtype == np.float32
    assert not corpus.values.flags.writeable
    np.testing.assert_array_equal(corpus.values, [[0.25, 0], [0, 0.25], [1, 1]])


@pytest.mark.parametrize(
    "data, reason",
    [
        ({}, "no named"),
        ({"manual_desc_weighted": np.zeros((3, 1))}, "no named"),
        ({"descriptor_nav_names": np.array(["spec_centroid"])}, "Invalid corpus"),
        (
            {"descriptor_nav_names": np.array(["unknown"]), "descriptor_nav_values": np.zeros((3, 1))},
            "unknown descriptor names",
        ),
        (
            {"manual_desc_names": np.array(["spec_spread"]), "manual_desc_weighted": np.zeros((2, 1))},
            "shape does not match latent frames",
        ),
        (
            {"manual_desc_names": np.array(["spec_spread"] * 2), "manual_desc_weighted": np.zeros((3, 2))},
            "unique names",
        ),
        (
            {"manual_desc_names": np.array(["spec_spread"]), "manual_desc_weighted": np.ones((3, 1))},
            "varying finite values",
        ),
    ],
)
def test_unavailable_corpora_report_a_reason(data, reason):
    corpus = load_descriptor_corpus(data, expected_frames=3)

    assert corpus.values is None
    assert not corpus.metadata()["available"]
    assert reason in corpus.metadata()["reason"]


def test_preprocess_persists_trimmed_measurements_and_serve_reports_scale(monkeypatch, tmp_path):
    from stable_audio_wanderer.cli import preprocess
    from stable_audio_wanderer.cli.serve import _setup_perform_phase
    from stable_audio_wanderer.cli.train_policy import _save_manual_navigation_artifact
    from stable_audio_wanderer.runtime.decoder_player import sd
    from stable_audio_wanderer.runtime.ws_server import WSBroadcaster

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STABLE_AUDIO_DISABLE_FAISS", "1")
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    for name in ("a.wav", "b.wav"):
        (audio_dir / name).touch()

    first_levels = [0.25] * 4 + [0.0] * 4 + [0.25] * 4
    waves = {
        "a.wav": np.repeat(np.repeat(np.array(first_levels)[:, None], 2, axis=1), 64, axis=0),
        "b.wav": np.full((12 * 64, 2), 0.5),
    }
    names = preprocess.MANUAL_DESCRIPTOR_NAMES
    rng = np.random.default_rng(42)
    descriptors = rng.normal(size=(2, 12, len(names))).astype(np.float32)
    latents = rng.normal(size=(2, 12, 8)).astype(np.float32)
    # This retained extreme would be clipped by the robust transformation for Manual.
    descriptors[1, -1, names.index("spec_centroid")] = 10_000
    vae_info = SimpleNamespace(vae_id="test", sample_rate=640, latent_hz=10.0)
    monkeypatch.setattr(preprocess, "load_vae", lambda *_: SimpleNamespace(info=lambda: vae_info))
    monkeypatch.setattr(preprocess, "load_wav", lambda path, **_: waves[Path(path).name])
    monkeypatch.setattr(
        preprocess, "encode_full", lambda _adapter, wav, **_: latents[int(wav[0, 0] == 0.5)]
    )
    monkeypatch.setattr(
        preprocess,
        "compute_latent_aligned_descriptors",
        lambda wav_stereo, **_: descriptors[int(wav_stereo[0, 0] == 0.5)],
    )

    result = preprocess.run_preprocess(str(audio_dir), "roundtrip", silence_keep_sec=0.0)
    keep = np.array(first_levels) > 0
    kept_descriptors = np.concatenate((descriptors[0, keep], descriptors[1]))
    kept_latents = np.concatenate((latents[0, keep], latents[1]))
    corpus_path = Path(result["corpus_path"])
    scalar_names = [
        "spec_centroid", "loudness_log_rms", "spec_spread", "spec_flatness", "spec_rolloff",
        "spec_skew", "spec_kurtosis", "spec_crest", "pitch_log_hz", "pitch_conf",
    ]
    with np.load(corpus_path, allow_pickle=False) as data:
        assert data["descriptor_nav_names"].tolist() == scalar_names
        columns = [names.index(axis) for axis in data["descriptor_nav_names"]]
        np.testing.assert_array_equal(data["descriptor_nav_values"], kept_descriptors[:, columns])
        initial_raw_data = {
            "descriptor_nav_names": data["descriptor_nav_names"][:5],
            "descriptor_nav_values": data["descriptor_nav_values"][:, :5],
        }
        np.testing.assert_allclose(data["Z_concat"] * data["Z_std"] + data["Z_mean"], kept_latents, atol=1e-6)
        expected_manual = preprocess.compute_manual_navigation_features(kept_descriptors)
        np.testing.assert_array_equal(data["manual_embed_points"], expected_manual["manual_embed_points"])
        _save_manual_navigation_artifact(
            data, corpus_path, corpus_path.with_name("manual_navigation.npz"), leafsize=32
        )
        legacy_data = {key: data[key] for key in data.files if not key.startswith("descriptor_nav_")}

    monkeypatch.setattr(sd, "OutputStream", Mock())
    decoder = SimpleNamespace(
        info=SimpleNamespace(vae_id="test", backend="test", provider="test"),
        metadata_for=lambda _: SimpleNamespace(latent_dim=8, latent_hop=1, audio_hop_samples=64,
                                               audio_window_samples=128),
        default_window=2,
        supported_windows=(2,),
    )
    broadcaster = WSBroadcaster()
    corpus_versions = (
        (None, "exact", scalar_names),
        ({**legacy_data, **initial_raw_data}, "exact", scalar_names[:5]),
        (legacy_data, "approximate", scalar_names[:-2]),
        ({key: value for key, value in legacy_data.items() if key != "manual_desc_names"}, None, []),
    )
    for archive, expected_scale, expected_axes in corpus_versions:
        if archive is not None:
            np.savez_compressed(corpus_path, **archive)
        controller = _setup_perform_phase(str(corpus_path.parent), decoder, {}, broadcaster, 0)
        try:
            state = json.loads(broadcaster._get_state_json())
            assert state["navigation"]["mode"] == "wander"
            assert state["descriptor_corpus"]["scale"] == expected_scale
            assert state["descriptor_corpus"]["available"] == (expected_scale is not None)
            assert [axis["id"] for axis in state["descriptor_corpus"]["catalog"]] == expected_axes
            if expected_scale is None:
                assert "no named" in state["descriptor_corpus"]["reason"]
                available, reason = controller.set_mode("descriptors")
                assert not available and "no named" in reason
            else:
                np.testing.assert_array_equal(controller.descriptor_corpus.values.min(axis=0), 0)
                np.testing.assert_array_equal(controller.descriptor_corpus.values.max(axis=0), 1)
                assert controller.descriptor_engine.get_targets() == dict(zip(
                    expected_axes[:2], np.median(controller.descriptor_corpus.values[:, :2], axis=0)
                ))
                assert controller.set_mode("descriptors")[0]
                assert json.loads(broadcaster._get_state_json())["navigation"]["mode"] == "descriptors"
                assert controller.set_descriptor_targets({expected_axes[0]: 0.0})[0]
        finally:
            broadcaster.unbind_nav_decoder()
            controller.close()
