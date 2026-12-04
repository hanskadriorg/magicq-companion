"""Integration tests for config migration, syncopated grooves, watchdog, and Web UI."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import struct
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from magicq_companion.config import Config, load_config
from magicq_companion.features import Features
from magicq_companion.genre_agent import blend_control_vector
from magicq_companion.pipeline import Bridge
from magicq_companion.state_machine import Section, SectionTracker
from magicq_companion.ui import _Manager, _run_stdlib_server
from scripts.deploy_venue_lan import build_bundle_tarball, probe_remote_dashboard


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestVenueSystem(unittest.TestCase):
    def test_legacy_config_with_retired_sections_and_channels_loads_cleanly(self) -> None:
        legacy_toml = """
[app]
mode = "standalone_fx"

[fx]
input_universe = 2
input_ip = "0.0.0.0"
record_fps = 40

[matter]
enabled = true
protocol = "artnet"
universe = 1

[network]
ip = "127.0.0.1"

[artnet]
protocol = "sacn"
mode = "localhost"
port = 5568
universe = 10

[channels]
groove = 1
breakdown = 2
buildup = 3
drop = 4
build_progress = 5
beat_pulse = 6
drop_hit = 9
four_four = 11
bpm_rate = 14
drop_momentary = 10

[detection]
intensity = 0.42
"""
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as handle:
            handle.write(legacy_toml)
            cfg_path = Path(handle.name)
        try:
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.channels.drop_hit, 7)
            self.assertEqual(cfg.channels.four_four, 8)
            self.assertEqual(cfg.channels.bpm_rate, 9)
            self.assertAlmostEqual(cfg.detection.build_intensity, 0.42)
            self.assertAlmostEqual(cfg.detection.drop_intensity, 0.42)
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_syncopated_non_4_4_groove_avoids_false_breakdown(self) -> None:
        cfg = Config()
        fps = 44_100 / 512
        dt = 1.0 / fps
        tracker = SectionTracker(cfg.detection, fps)
        urban_vec = blend_control_vector({"hiphop_urban": 0.6, "fast_bass": 0.4})

        # Simulate 25s of syncopated groove: kick only hits every ~3.2s, while
        # snares/hats (onset_density=3.4) and bassline (bass_norm=0.78) stay active.
        t = 0.0
        for step in range(int(25.0 * fps)):
            t += dt
            sparse_kick = (step % int(3.2 * fps)) == 0
            f = Features(
                bass_norm=0.78,
                energy_norm=1.0,
                kick_depth=0.18,
                kick_regularity=0.25,
                onset_density=3.4,
                music_score=0.75,
                bpm=88.0,
                beat=sparse_kick,
            )
            tracker.update(f, dt, genre=urban_vec)
        self.assertEqual(tracker.state, Section.GROOVE)

        # Now drop both bass and percussion -> must enter BREAKDOWN cleanly.
        for _ in range(int(8.0 * fps)):
            f = Features(
                bass_norm=0.20,
                energy_norm=0.45,
                kick_depth=0.0,
                kick_regularity=0.0,
                onset_density=0.4,
                music_score=0.55,
                bpm=0.0,
                beat=False,
            )
            tracker.update(f, dt, genre=urban_vec)
        self.assertEqual(tracker.state, Section.BREAKDOWN)

    def test_supervised_bridge_auto_reconnects_after_capture_failure(self) -> None:
        cfg = Config()
        cfg.server.audio_reconnect_seconds = 0.05
        stop_event = threading.Event()
        attempts = 0
        statuses: list[str] = []

        def flaky_source(_cfg: Config):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                def first_stream():
                    for _ in range(8):
                        yield np.zeros(512, dtype=np.float64)
                    raise RuntimeError("USB interface reset")
                return first_stream(), "usb-card-attempt-1"
            if attempts == 2:
                raise OSError("device busy")

            def recovered_stream():
                for _ in range(12):
                    yield 0.2 * np.sin(np.linspace(0, 6.28, 512))
                stop_event.set()
            return recovered_stream(), "usb-card-recovered"

        bridge = Bridge(cfg, pace=False, async_genre=False)
        bridge.run_supervised(
            flaky_source,
            reconnect=True,
            on_status=statuses.append,
            stop_event=stop_event,
        )
        self.assertEqual(attempts, 3)
        self.assertIn("usb-card-recovered", statuses)
        self.assertGreaterEqual(bridge._frame_idx, 20)

    def test_web_ui_http_routes_and_websocket_telemetry(self) -> None:
        cfg = Config()
        port = _free_port()
        tmp_dir = tempfile.TemporaryDirectory()
        cfg_file = Path(tmp_dir.name) / "config.toml"
        cfg_file.write_text("[genre]\nmode = \"auto\"\n", encoding="utf-8")

        def sim_source(_c: Config):
            def gen():
                t = 0.0
                while True:
                    arr = 0.4 * np.sin(2 * np.pi * 55.0 * (np.arange(512) / 44_100 + t))
                    t += 512 / 44_100
                    yield arr
            return gen(), "test-sim"

        manager = _Manager(
            cfg,
            source_factory=sim_source,
            dry_run=True,
            pace=True,
            duration=None,
            config_path=str(cfg_file),
            simulate=True,
        )
        manager.start(sim_source(cfg))

        loop = asyncio.new_event_loop()
        srv_task: list[asyncio.Task] = []

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            task = loop.create_task(_run_stdlib_server(manager, "127.0.0.1", port))
            srv_task.append(task)
            try:
                loop.run_until_complete(task)
            except asyncio.CancelledError:
                pass
            finally:
                loop.close()

        server_thread = threading.Thread(target=_run_loop, daemon=True)
        server_thread.start()
        time.sleep(0.25)

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("MAGICQ VENUE COMPANION", html)
                self.assertNotIn("Matter to DMX", html)
                self.assertNotIn("Standalone FX", html)
                self.assertNotIn("Pixel mapper", html)

            for removed in ("/api/matter/devices", "/pixel-mapper/", "/api/fx/state"):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}{removed}", timeout=2)
                self.assertEqual(ctx.exception.code, 404)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/settings",
                data=json.dumps({"genre_mode": "groovy_warm"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(result["ok"])
                self.assertEqual(manager.cfg.genre.mode, "groovy_warm")

            # Verify RFC 6455 WebSocket upgrade and live frame payload.
            with socket.create_connection(("127.0.0.1", port), timeout=3) as ws_sock:
                key = base64.b64encode(b"0123456789abcdef").decode("ascii")
                ws_req = (
                    f"GET /ws HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\n"
                    "Sec-WebSocket-Version: 13\r\n\r\n"
                )
                ws_sock.sendall(ws_req.encode("ascii"))
                resp_buf = b""
                while b"\r\n\r\n" not in resp_buf:
                    resp_buf += ws_sock.recv(1024)
                head, rest = resp_buf.split(b"\r\n\r\n", 1)
                self.assertIn(b"101 Switching Protocols", head)
                while len(rest) < 4:
                    rest += ws_sock.recv(4096)
                length = rest[1] & 0x7F
                offset = 2
                if length == 126:
                    length = struct.unpack("!H", rest[2:4])[0]
                    offset = 4
                while len(rest) < offset + length:
                    rest += ws_sock.recv(4096)
                frame_json = json.loads(rest[offset : offset + length].decode("utf-8"))
                self.assertIn("archetype", frame_json)
                self.assertIn("pace", frame_json)
                self.assertIn("dmx", frame_json)

            probed = probe_remote_dashboard("127.0.0.1", port=port, timeout=3.0)
            self.assertEqual(probed["config"]["meta"]["genre_mode"], "groovy_warm")
            self.assertIn("pace", probed["ws"])
            self.assertIn("fx_size", probed["ws"])
            self.assertIn("policy", probed["ws"])

            # Verify online learning via /settings updates groovy_warm profile & persists.
            learn_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/settings",
                data=json.dumps({"fx_size_base": 122, "fx_size_max": 244, "drop_intensity": 0.66}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(learn_req, timeout=3) as resp:
                learn_res = json.loads(resp.read().decode("utf-8"))
                self.assertIn("learned into Deep / Warm Groove", learn_res["message"])

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/genre/profiles", timeout=3) as resp:
                prof_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(prof_data["profiles"]["groovy_warm"]["fx_size_base"], 122)
                self.assertEqual(prof_data["profiles"]["groovy_warm"]["edits"], 1)
                self.assertEqual(prof_data["profiles"]["club_peak"]["edits"], 0)

            reset_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/genre/reset",
                data=json.dumps({"archetype": "groovy_warm"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(reset_req, timeout=3) as resp:
                reset_res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(reset_res["ok"])

            cm_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/settings",
                data=json.dumps({"channel_mode": "or"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(cm_req, timeout=3) as resp:
                cm_res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(cm_res["ok"])
                self.assertIn("always-on OR", cm_res["message"])
                self.assertEqual(manager.cfg.artnet.channel_mode, "or")
        finally:
            manager.stop_all()
            if srv_task:
                loop.call_soon_threadsafe(srv_task[0].cancel)
            server_thread.join(timeout=2.0)
            tmp_dir.cleanup()

    def test_deploy_bundle_tarball_contains_required_files_without_runtime_junk(self) -> None:
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            tar_path = Path(tmp) / "bundle.tar.gz"
            build_bundle_tarball(tar_path, include_models=False)
            self.assertTrue(tar_path.is_file())
            with tarfile.open(tar_path, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("magicq_companion/genre_agent.py", names)
            self.assertIn("magicq_companion/static/index.html", names)
            self.assertIn("packaging/install-venue.sh", names)
            self.assertIn("config.toml", names)
            self.assertFalse(any("__pycache__" in n or n.endswith(".pyc") for n in names))

    def test_no_audio_clears_groove_and_buildup_and_wakes_fast(self) -> None:
        cfg = Config()
        sr, hop = cfg.audio.samplerate, cfg.audio.blocksize
        rng = np.random.default_rng(7)
        snapshots: dict[str, tuple[bool, float, list[int]]] = {}

        def stream():
            # 1. Boot in silence (-75 dBFS hiss below -55 dBFS floor) -> DMX must stay 0.
            for _ in range(int(3.0 * sr / hop)):
                yield 1e-4 * rng.standard_normal(hop)
            # 2. Play 15s of music -> DMX wakes up with groove active.
            for i in range(int(15.0 * sr / hop)):
                t = np.arange(hop) / sr + i * hop / sr
                p = t % (60.0 / 128.0)
                yield 0.5 * np.sin(2 * np.pi * 55.0 * t) * np.exp(-p / 0.06) * (p < 0.2)
            # 3. Stop audio into hiss for 12s -> after 2s, groove & buildup MUST be 0.
            for _ in range(int(12.0 * sr / hop)):
                yield 1e-4 * rng.standard_normal(hop)
            # 4. Resume music -> wakes back up within 0.2s.
            for i in range(int(2.0 * sr / hop)):
                t = np.arange(hop) / sr + i * hop / sr
                p = t % (60.0 / 128.0)
                yield 0.5 * np.sin(2 * np.pi * 55.0 * t) * np.exp(-p / 0.06) * (p < 0.2)

        bridge = Bridge(cfg, stream(), pace=False, async_genre=False)

        def on_frame(b: Bridge) -> None:
            if "boot" not in snapshots and b.t >= 2.0:
                snapshots["boot"] = (b.signal_live, b.features.build_score, list(b.dmx[:10]))
            elif "playing" not in snapshots and b.t >= 8.0:
                snapshots["playing"] = (b.signal_live, b.features.build_score, list(b.dmx[:10]))
            elif "stopped" not in snapshots and b.t >= 24.0:
                snapshots["stopped"] = (b.signal_live, b.features.build_score, list(b.dmx[:10]))
            elif "resumed" not in snapshots and b.t >= 31.0:
                snapshots["resumed"] = (b.signal_live, b.features.build_score, list(b.dmx[:10]))

        bridge.run(on_frame=on_frame)

        self.assertFalse(snapshots["boot"][0])
        self.assertEqual(snapshots["boot"][2], [0] * 10)

        self.assertTrue(snapshots["playing"][0])
        self.assertEqual(snapshots["playing"][2][0], 255)

        self.assertFalse(snapshots["stopped"][0])
        self.assertEqual(snapshots["stopped"][1], 0.0)
        self.assertEqual(snapshots["stopped"][2], [0] * 10)

        self.assertTrue(snapshots["resumed"][0])
        self.assertEqual(snapshots["resumed"][2][0], 255)

    def test_or_channel_mode_guarantees_no_darkness_across_silence_and_transitions(self) -> None:
        from magicq_companion.dmx import build_frame
        from magicq_companion.simulate import generate_blocks

        cfg = Config()
        cfg.artnet.channel_mode = "or"
        sr, hop = cfg.audio.samplerate, cfg.audio.blocksize
        rng = np.random.default_rng(13)

        def stream():
            # 3s boot silence -> scripted techno sections -> 6s post-track silence
            for _ in range(int(3.0 * sr / hop)):
                yield 1e-4 * rng.standard_normal(hop)
            for _sec, blk in generate_blocks(
                sr,
                hop,
                script=[("groove", 14), ("breakdown", 8), ("buildup", 10), ("drop", 8)],
            ):
                yield blk
            for _ in range(int(6.0 * sr / hop)):
                yield 1e-4 * rng.standard_normal(hop)

        bridge = Bridge(cfg, stream(), pace=False, async_genre=False)
        dark_frames = 0
        saw_overlap = False
        boot_dmx: list[int] = []
        end_dmx: list[int] = []

        def on_frame(b: Bridge) -> None:
            nonlocal dark_frames, saw_overlap
            sec_vals = [b.dmx[0], b.dmx[1], b.dmx[2], b.dmx[3]]
            if max(sec_vals) < 255:
                dark_frames += 1
            if sum(1 for v in sec_vals if v == 255) >= 2:
                saw_overlap = True
            self.assertGreaterEqual(b.dmx[9], 36)
            if not boot_dmx and b.t >= 1.5:
                boot_dmx.extend(b.dmx[:10])
            if b.t >= 48.0:
                end_dmx[:] = list(b.dmx[:10])

        bridge.run(on_frame=on_frame)

        self.assertEqual(dark_frames, 0, "OR mode must never leave all section playbacks at 0")
        self.assertTrue(saw_overlap, "OR mode should overlap outgoing/incoming sections cleanly")
        # In boot silence & post-track silence, Breakdown (ch 2 -> idx 1) stays at 255.
        self.assertEqual(boot_dmx[1], 255)
        self.assertEqual(end_dmx[1], 255)

        # Direct unit check of early BUILDUP ramp protection in build_frame.
        tracker = SectionTracker(cfg.detection, sr / hop)
        tracker.prev_state = Section.BREAKDOWN
        tracker.state = Section.BUILDUP
        tracker.t_in_state = 1.0
        tracker.build_progress = 0.05
        dmx_buf = bytearray(512)
        build_frame(
            dmx_buf,
            cfg.channels,
            Features(fx_size=80.0, bpm_rate=64.0),
            tracker,
            cfg.detection,
            channel_mode="or",
            audio_live=True,
        )
        self.assertEqual(dmx_buf[1], 255)  # Breakdown held while ramp < 0.30
        self.assertEqual(dmx_buf[2], 255)  # Buildup active
        self.assertGreaterEqual(dmx_buf[4], 48)  # Ramp floor prevents dark build start


if __name__ == "__main__":
    unittest.main()
