from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

from stable_audio_wanderer.runtime.manual_player import ManualNavigationEngine


def _engine(points):
    p01, p99 = np.percentile(points, [1, 99], axis=0)
    return ManualNavigationEngine(points, p01, p99)


@pytest.mark.parametrize("dimensions", [3, 4])
def test_uniform_faders_cover_equal_counts_on_each_axis(dimensions):
    positions = np.linspace(0, 1, 1001, dtype=np.float32)
    points = np.column_stack([positions ** (axis + 2) for axis in range(dimensions)])
    engine = _engine(points)
    engine.set_faders(np.full(dimensions, 0.5))
    linear_midpoint = engine.get_current_query()[0]
    assert not engine.get_state()["uniform_slice_distribution"]

    assert engine.set_uniform_slice_distribution(True)
    assert not engine.set_uniform_slice_distribution(True)
    assert engine.get_state()["faders"] == [0.5] * dimensions
    np.testing.assert_allclose(engine.get_current_query()[0], np.median(points, axis=0))

    queries = []
    for fader in [0, 0.25, 0.5, 0.75, 1]:
        engine.set_faders(np.full(dimensions, fader))
        queries.append(engine.get_current_query()[0])
    np.testing.assert_allclose(np.asarray(queries)[[0, -1]], [engine.fader_p01, engine.fader_p99])
    for lower, upper in zip(queries, queries[1:]):
        counts = np.count_nonzero((points >= lower) & (points < upper), axis=0)
        np.testing.assert_array_equal(counts, np.full(dimensions, 245))

    assert engine.set_uniform_slice_distribution(False)
    engine.set_faders(np.full(dimensions, 0.5))
    np.testing.assert_array_equal(engine.get_current_query()[0], linear_midpoint)


def test_uniform_faders_for_a_point_handle_ties_and_constant_axes():
    positions = np.arange(101, dtype=np.float32)
    points = np.column_stack((positions**2, positions // 10, np.ones(101), -positions))
    engine = _engine(points)
    engine.set_uniform_slice_distribution(True)

    faders = engine.uniform_faders_for_point(34)
    assert faders[1] == pytest.approx((0.345 - 0.01) / 0.98)
    assert faders[2] == 0.5
    engine.set_faders(faders)
    np.testing.assert_allclose(engine.get_current_query()[0], points[34], rtol=1e-6)
    assert engine.step().nearest_index == 34
    assert engine.uniform_faders_for_point(0)[0] == 0
    assert engine.uniform_faders_for_point(100)[0] == 1
    for bad_index in [-1, len(points), 2.5, True, None]:
        with pytest.raises(ValueError, match="index"):
            engine.uniform_faders_for_point(bad_index)


def test_uniform_faders_for_a_single_slice():
    points = np.array([[2, 3, 5]], dtype=np.float32)
    engine = _engine(points)
    engine.set_uniform_slice_distribution(True)
    engine.set_faders([0, 0.25, 1])
    np.testing.assert_array_equal(engine.get_current_query()[0], points[0])
    np.testing.assert_array_equal(engine.uniform_faders_for_point(0), [0.5, 0.5, 0.5])



def test_standalone_distribution_refreshes_pending_latents():
    from stable_audio_wanderer.cli.perform import TransportController
    from stable_audio_wanderer.runtime.osc_input import OscInput

    axis = np.linspace(0, 1, 101, dtype=np.float32)
    points = np.column_stack((axis**2, axis**3, axis**4))
    controller = TransportController(
        args=SimpleNamespace(
            manual_window_size=6, manual_fader_motion_threshold=0.01, window_size=6
        ),
        nav=None,
        manual_engine=_engine(points),
        manifold=None,
        decoder=None,
        vae=None,
        Z_concat=points,
        frame_file_ids=np.zeros(len(points)),
        Z_mean=np.zeros(3),
        Z_std=np.ones(3),
        initial_mode="manual",
    )
    osc = OscInput(port=0)
    osc.bind(controller)
    try:
        osc._dispatch("/manual/xyz", 0.25, 0.5, 0.75)
        controller._running.set()
        controller._latent_queue = Queue()
        controller._latent_queue.put(controller._next_manual_latent_batch(1))
        assert controller.handle_ws_message({"type": "manual_distribution", "enabled": True})
        assert controller._latent_queue.empty()
        state = controller.get_extra_state()["manual"]
        assert state["uniform_slice_distribution"] is True
        assert state["faders"] == [0.25, 0.5, 0.75]

        assert controller.handle_ws_message({"type": "manual_point", "index": 34})
        np.testing.assert_array_equal(controller._next_manual_latent_batch(1)[0], points[34])
    finally:
        osc.close()
