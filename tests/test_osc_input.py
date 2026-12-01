import asyncio
import json
import socket
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from pythonosc.udp_client import SimpleUDPClient

from stable_audio_wanderer.io.descriptor_corpus import DESCRIPTOR_AXES, DescriptorCorpus
from stable_audio_wanderer.runtime.osc_input import OscInput
from stable_audio_wanderer.runtime.ws_server import WSBroadcaster
from test_onnx_transport import _controller, _descriptor_controller, _wait_until
from test_ws_server import _bind_descriptor_transport


def test_camera_controls_without_audio_controller():
    osc = OscInput()
    osc._dispatch("/camera/left", 1)
    osc._dispatch("/camera/right", 1)
    osc._dispatch("/camera/speed", 8)
    state = osc.get_state()["osc_input"]
    updates = state["camera_updates"]
    assert not state["ready"]
    assert updates["left"]["value"] is False
    assert updates["right"]["value"] is True
    assert updates["speed"]["value"] == 3
    revision = osc._camera_revision
    for address, values in (("/camera/left", (float("nan"),)),
                            ("/camera/speed", ("invalid",)),
                            ("/camera/over", (0.5,))):
        osc._dispatch(address, *values)
        assert osc._camera_revision == revision
        assert osc.get_state()["osc_input"]["error"]
    osc._dispatch("/camera/stop", 0)
    assert osc._camera_revision == revision
    osc._dispatch("/camera/stop")
    updates = osc.get_state()["osc_input"]["camera_updates"]
    assert all(updates[key]["value"] is False for key in osc._camera_opposites)
    assert updates["speed"]["value"] == 3


def test_current_transport_manual_axes_and_wander_reset():
    controller, _, _ = _controller(initial_mode="manual")
    osc = OscInput()
    try:
        osc.bind(controller)
        osc._dispatch("/manual/x", 0.25)
        osc._dispatch("/manual/xyz", 0.1, 0.2, 0.3)
        assert controller.manual.faders.tolist() == pytest.approx([0.1, 0.2, 0.3])
        osc._dispatch("/manual/x", float("nan"))
        osc._dispatch("/cursor", "bad")
        assert controller.manual.faders.tolist() == pytest.approx([0.1, 0.2, 0.3])
        serial = controller._wander_reset_serial
        osc._dispatch("/wander/reset")
        assert controller._wander_reset_serial == serial + 1
        assert not osc.get_state()["osc_input"]["error"]
    finally:
        osc.close()
        controller.close()


def test_descriptor_udp_faders_follow_active_web_rows_and_update_the_broadcast_state():
    axes = tuple(DESCRIPTOR_AXES)[:5]
    values = np.repeat(np.linspace(0, 1, 12, dtype=np.float32)[:, None], 5, axis=1)
    values.setflags(write=False)
    corpus = DescriptorCorpus(values=values, axis_ids=axes)
    controller, _, _ = _descriptor_controller(descriptor_corpus=corpus)
    osc = OscInput(port=0)
    broadcaster = WSBroadcaster()
    _bind_descriptor_transport(broadcaster, controller)
    binding = json.loads(broadcaster._get_corpus_json())["descriptor_corpus"]["binding_id"]

    class Client:
        async def send(self, message):
            assert json.loads(message)["ok"]

    def configure_rows(targets):
        request = {"type": "descriptor_controls", "binding_id": binding, "sequence": 1,
                   "axes": [{"id": axis, "target": value} for axis, value in targets.items()]}
        asyncio.run(broadcaster._handle_message(Client(), json.dumps(request)))

    try:
        expected = dict(zip(reversed(axes), (0.25, 0.5, 0.75, 0.125, 0.875), strict=True))
        configure_rows(dict.fromkeys(expected, 0.0))
        osc.bind(controller)
        osc.set_enabled(True)
        client = SimpleUDPClient("127.0.0.1", osc.get_state()["osc_input"]["port"])
        for slot, target in enumerate(expected.values(), 1):
            client.send_message(f"/descriptors/fader/{slot}", target)
        _wait_until(lambda: osc.get_state()["osc_input"]["received"] == 5)
        state = json.loads(broadcaster._get_state_json())["descriptor_corpus"]
        assert list(state["targets"].items()) == list(expected.items())
        assert state["revision"] == 6

        expected.pop(axes[-1])
        configure_rows(expected)
        client.send_message("/descriptors/fader/1", 1)
        client.send_message("/descriptors/fader/5", 0)
        _wait_until(lambda: osc.get_state()["osc_input"]["received"] == 7)
        expected[axes[-2]] = 1.0
        assert list(controller.descriptor_engine.get_targets().items()) == list(expected.items())
    finally:
        osc.close()
        broadcaster.unbind_nav_decoder()
        controller.close()


def test_descriptor_fader_ignores_malformed_values():
    controller, _, _ = _descriptor_controller()
    osc = OscInput()
    try:
        osc.bind(controller)
        before = controller.get_extra_state()["descriptor_corpus"]
        for args in ((), (0.1, 0.2), (float("nan"),), (float("inf"),), (-0.1,), (1.1,), ("0.25",), (True,)):
            osc._dispatch("/descriptors/fader/1", *args)
        assert controller.get_extra_state()["descriptor_corpus"] == before
        assert not osc.get_state()["osc_input"]["error"]
    finally:
        osc.close()
        controller.close()


def test_udp_routing_unbind_and_port_release():
    changed = threading.Event()
    values = []

    def set_faders(faders):
        values.append(faders)
        changed.set()
        return True, "updated"

    controller = SimpleNamespace(
        nav=SimpleNamespace(), decoder=SimpleNamespace(), selected_mode="manual",
        manual=SimpleNamespace(control_dim=3), set_manual_faders=set_faders)
    osc = OscInput(port=0)
    try:
        osc.bind(controller)
        osc.set_enabled(True)
        port = osc.get_state()["osc_input"]["port"]
        client = SimpleUDPClient("127.0.0.1", port)
        client.send_message("/cursor", [0.25, 0.5, 0.75])
        assert changed.wait(2)
        assert values[-1] == pytest.approx([0.25, 0.5, 0.75])
        assert osc.get_state()["osc_input"]["last_address"] == "/cursor"

        changed.clear()
        client.send_message("/camera/over", 1)
        client.send_message("/cursor", [0.25, 0.5, 0.75])
        assert changed.wait(2)
        broadcaster = WSBroadcaster(service_state_provider=osc.get_state)
        camera = json.loads(broadcaster._get_state_json())["osc_input"]["camera_updates"]
        assert camera["over"]["value"] is True
        assert camera["under"]["value"] is False

        osc.bind(None)
        changed.clear()
        client.send_message("/cursor", [1, 1, 1])
        osc.set_enabled(False)  # Joins any in-flight handler.
        assert not changed.is_set()
        assert not osc.get_state()["osc_input"]["enabled"]
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", port))
        osc.set_enabled(True)
        assert osc.get_state()["osc_input"]["enabled"]
    finally:
        osc.close()


def test_web_switch_reports_port_conflict_and_survives_perform_unbind():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        osc = OscInput(port=occupied.getsockname()[1])
        broadcaster = WSBroadcaster(service_message_handler=osc.handle_message,
                                    service_state_provider=osc.get_state)
        try:
            asyncio.run(broadcaster._handle_message(
                None, json.dumps({"type": "osc_input", "enabled": True})))
            state = json.loads(broadcaster._get_state_json())["osc_input"]
            assert not state["enabled"] and state["error"]
            broadcaster.unbind_nav_decoder()
            assert "osc_input" in json.loads(broadcaster._get_state_json())
        finally:
            osc.close()
