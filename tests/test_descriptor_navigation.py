from concurrent.futures import ThreadPoolExecutor
from math import dist, sqrt
from threading import Event

import numpy as np
import pytest

from stable_audio_wanderer.io.descriptor_corpus import DescriptorCorpus
from stable_audio_wanderer.runtime.descriptor_navigation import DescriptorNavigationEngine


AXES = ("spec_centroid", "loudness_log_rms", "spec_spread", "spec_flatness", "spec_rolloff", "spec_crest")
BRIGHTNESS, LEVEL, SPREAD = AXES[:3]


def make_engine(rows):
    values = np.array(rows, dtype=np.float32)
    values.setflags(write=False)
    return DescriptorNavigationEngine(DescriptorCorpus(values=values, axis_ids=AXES[:values.shape[1]]))


@pytest.mark.parametrize("count", range(1, 6))
def test_search_matches_equal_weight_distance_on_selected_axes(count):
    rows = [
        (0.125, 1.0, 0.25, 0.0, 0.25, 1.0),
        (0.75, 0.25, 0.5, 0.5, 0.0, 0.0),
        (1.0, 0.5, 1.0, 1.0, 0.75, 0.25),
    ]
    target = (0.875, 0.25, 0.375, 0.75, 0.125, 0.875)
    selected = (0, 4, 3, 2, 1)[:count]
    engine = make_engine(rows)
    engine.set_targets({AXES[index]: target[index] for index in selected})

    match = engine.step()

    query = [target[index] for index in selected]
    distances = [dist([row[index] for index in selected], query) / sqrt(count) for row in rows]
    assert match.frame_index == distances.index(min(distances))
    assert match.distance == pytest.approx(min(distances))


def test_unavailable_combination_uses_first_nearest_frame_and_reuses_unchanged_search():
    engine = make_engine([(0.0, 1.0), (1.0, 0.0)])
    engine.set_targets({BRIGHTNESS: 1.0, LEVEL: 1.0})

    match = engine.step()

    assert match.frame_index == 0
    assert match.distance == pytest.approx(sqrt(0.5))
    engine.set_targets({LEVEL: 1.0, BRIGHTNESS: 1.0})
    assert engine.step() is match


def test_anchor_holds_for_small_gesture_and_reset_preserves_targets():
    engine = make_engine([(0.25,), (0.75,)])
    engine.set_targets({BRIGHTNESS: 0.25})
    assert engine.step().frame_index == 0

    engine.set_targets({BRIGHTNESS: 0.505})
    held = engine.step()
    assert held.frame_index == 0
    assert held.distance == pytest.approx(0.255)

    engine.set_targets({BRIGHTNESS: 0.55})
    assert engine.step().frame_index == 1
    engine.set_targets({BRIGHTNESS: 0.495})
    assert engine.step().frame_index == 1

    engine.reset()
    assert engine.get_targets() == {BRIGHTNESS: 0.495}
    assert engine.step().frame_index == 0


def test_axis_change_retains_existing_targets_and_seeds_new_ones_from_playback():
    engine = make_engine([(0.25, 0.5, 0.25), (0.75, 0.5, 0.75)])
    assert engine.get_targets() == {BRIGHTNESS: 0.5, LEVEL: 0.5}
    engine.set_targets({BRIGHTNESS: 0.25})
    assert engine.step().frame_index == 0
    engine.set_targets({BRIGHTNESS: 0.505})
    assert engine.step().frame_index == 0

    engine.set_active_axes([BRIGHTNESS, LEVEL], presented_index=np.int64(1))
    assert engine.get_targets() == {BRIGHTNESS: 0.505, LEVEL: 0.5}
    assert engine.step().frame_index == 1

    engine.set_active_axes([BRIGHTNESS, SPREAD], presented_index=1)
    assert engine.get_targets() == {BRIGHTNESS: 0.505, SPREAD: 0.75}
    engine.set_active_axes([SPREAD, LEVEL], presented_index=99)
    assert engine.get_targets() == {SPREAD: 0.75, LEVEL: 0.5}


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), "0.25", True])
def test_invalid_target_leaves_the_snapshot_unchanged(value):
    engine = make_engine([(0.0, 0.0), (1.0, 1.0)])
    with pytest.raises(ValueError, match="finite number"):
        engine.set_targets({BRIGHTNESS: 0.25, LEVEL: value})
    assert engine.get_targets() == {BRIGHTNESS: 0.5, LEVEL: 0.5}


def test_rejects_empty_unknown_duplicate_and_six_axis_selections():
    engine = make_engine([(0.0,) * 6, (1.0,) * 6])
    for axes in ([], ["mfcc_01"], [BRIGHTNESS, BRIGHTNESS], AXES):
        with pytest.raises(ValueError):
            engine.set_active_axes(axes)
    with pytest.raises(ValueError, match="one to 5"):
        engine.set_targets(dict.fromkeys(AXES, 0.25))
    assert engine.get_targets() == {BRIGHTNESS: 0.5, LEVEL: 0.5}


def test_updates_during_search_replace_pending_targets(monkeypatch):
    engine = make_engine([(0.0, 1.0), (1.0, 0.0), (0.5, 0.5)])
    engine.set_targets({BRIGHTNESS: 0.0, LEVEL: 1.0})
    entered, release = Event(), Event()
    einsum = np.einsum

    def delayed_search(*args):
        entered.set()
        assert release.wait(timeout=5)
        return einsum(*args)

    monkeypatch.setattr(np, "einsum", delayed_search)
    with ThreadPoolExecutor(max_workers=1) as producer:
        running = producer.submit(engine.step)
        try:
            assert entered.wait(timeout=5)
            engine.set_targets({BRIGHTNESS: 0.5, LEVEL: 0.5})
            engine.set_targets({BRIGHTNESS: 1.0, LEVEL: 0.0})
        finally:
            release.set()

        assert running.result(timeout=5).frame_index == 0
        assert producer.submit(engine.step).result(timeout=5).frame_index == 1
