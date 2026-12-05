"""OBS WebSocket client: volume meters, replay buffer watchdog, facecam bounds."""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable

from .config import get_secret

logger = logging.getLogger("clipper")


def _mul_to_db(mul: float) -> float:
    """Convert OBS linear amplitude multiplier to dBFS."""
    if mul <= 1e-6:
        return -90.0
    return 20.0 * math.log10(mul)


class OBSBridge:
    """Manages non-intrusive OBS WebSocket connections (ReqClient + EventClient)."""

    def __init__(self, cfg: dict[str, Any], on_mic_db: Callable[[float], None] | None = None):
        self.cfg = cfg
        self.obs_cfg = cfg.get("obs", {})
        self.host = self.obs_cfg.get("host", "127.0.0.1") or "127.0.0.1"
        self.port = int(self.obs_cfg.get("port", 4455))
        self.mic_source = self.obs_cfg.get("mic_source", "Mic/Aux")
        self.game_source = self.obs_cfg.get("game_audio_source", "Desktop Audio")
        self.facecam_source = self.obs_cfg.get("facecam_source", "Webcam")
        self.on_mic_db = on_mic_db

        self.connected = False
        self.mic_found = False
        self.game_found = False
        self.replay_buffer_active = False
        self.last_mic_db = -90.0
        self.last_error = ""

        self._req = None
        self._evt = None
        self._video_res_cache: dict[str, int] | None = None
        self._video_res_ts = 0.0
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._watchdog_thread: threading.Thread | None = None
        # Set while set_output_resolution() toggles the replay buffer so the
        # watchdog does not restart it mid-change.
        self._resolution_busy = threading.Event()

    def connect(self) -> bool:
        """Connect to OBS WebSocket and subscribe to InputVolumeMeters."""
        password = get_secret("OBS_PASSWORD")
        try:
            import obsws_python as obs  # type: ignore

            self._req = obs.ReqClient(host=self.host, port=self.port, password=password, timeout=5)
            inputs = self._req.get_input_list().inputs
            names = {item.get("inputName", "") for item in inputs}
            self.mic_found = self.mic_source in names
            self.game_found = self.game_source in names

            # Check replay buffer status
            try:
                rb = self._req.get_replay_buffer_status()
                self.replay_buffer_active = bool(getattr(rb, "output_active", False))
            except Exception:
                self.replay_buffer_active = False

            # Event client with InputVolumeMeters subscription (bit 1 << 16 = 65536)
            self._evt = obs.EventClient(
                host=self.host,
                port=self.port,
                password=password,
                subs=obs.Subs.LOW_VOLUME | obs.Subs.INPUTVOLUMEMETERS,
            )
            self._evt.callback.register(self._on_input_volume_meters)
            self.connected = True
            self.last_error = ""
            logger.info(
                "OBS connected (%s:%s) | mic=%s (%s) | game=%s (%s)",
                self.host,
                self.port,
                self.mic_source,
                self.mic_found,
                self.game_source,
                self.game_found,
            )
            return True
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            logger.warning("OBS connection failed: %s", exc)
            return False

    def _on_input_volume_meters(self, data: Any) -> None:
        inputs = getattr(data, "inputs", None) or []
        for inp in inputs:
            if inp.get("inputName") == self.mic_source:
                levels = inp.get("inputLevelsMul") or []
                peak_mul = 0.0
                for ch in levels:
                    if isinstance(ch, (list, tuple)) and len(ch) >= 2:
                        peak_mul = max(peak_mul, float(ch[1]))
                db = _mul_to_db(peak_mul)
                self.last_mic_db = db
                if self.on_mic_db:
                    self.on_mic_db(db)
                break

    def start_watchdog(self) -> None:
        """Keep OBS connected and auto-restart Replay Buffer if it stops during a stream."""
        if self._watchdog_thread and self._watchdog_thread.is_alive():
            return
        self._stop_event.clear()
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()

    def _watchdog_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.connected:
                self.connect()
            elif self.obs_cfg.get("auto_restart_replay_buffer", True) and self._req:
                try:
                    with self._lock:
                        # Skip the auto-restart while set_output_resolution() is
                        # toggling the buffer to change the video settings.
                        if not self._resolution_busy.is_set():
                            rb = self._req.get_replay_buffer_status()
                            active = bool(getattr(rb, "output_active", False))
                            if not active:
                                logger.warning("OBS Replay Buffer stopped! Restarting automatically...")
                                self._req.start_replay_buffer()
                                time.sleep(0.5)
                                rb2 = self._req.get_replay_buffer_status()
                                active = bool(getattr(rb2, "output_active", False))
                                if active:
                                    logger.info("OBS Replay Buffer restarted.")
                            self.replay_buffer_active = active
                except Exception as exc:
                    logger.warning("OBS watchdog check failed: %s", exc)
                    self.connected = False
            self._stop_event.wait(5.0)

    def save_replay_buffer(self) -> bool:
        """Ask OBS to save the current Replay Buffer."""
        if not self._req:
            return False
        try:
            with self._lock:
                self._req.save_replay_buffer()
            return True
        except Exception as exc:
            logger.error("Failed to save OBS Replay Buffer: %s", exc)
            return False

    def list_inputs(self) -> list[str]:
        """Return all input names configured in OBS."""
        if not self._req:
            return []
        try:
            with self._lock:
                return [item.get("inputName", "") for item in self._req.get_input_list().inputs]
        except Exception:
            return []

    def get_facecam_bounds(self) -> dict[str, float] | None:
        """Query OBS for the facecam source position [x, y, width, height] in the current scene."""
        if not self._req or not self.obs_cfg.get("has_facecam", True):
            return None
        try:
            with self._lock:
                scene = self._req.get_current_program_scene().current_program_scene_name
                items = self._req.get_scene_item_list(scene).scene_items
                for item in items:
                    if item.get("sourceName") == self.facecam_source:
                        t = item.get("sceneItemTransform", {})
                        src_w = float(t.get("sourceWidth", 0) or 0)
                        src_h = float(t.get("sourceHeight", 0) or 0)
                        scale_x = float(t.get("scaleX", 1.0) or 1.0)
                        scale_y = float(t.get("scaleY", 1.0) or 1.0)
                        width = float(t.get("width", src_w * scale_x) or (src_w * scale_x))
                        height = float(t.get("height", src_h * scale_y) or (src_h * scale_y))
                        return {
                            "x": float(t.get("positionX", 0)),
                            "y": float(t.get("positionY", 0)),
                            "width": width,
                            "height": height,
                        }
        except Exception as exc:
            logger.warning("Could not query facecam bounds from OBS: %s", exc)
        return None

    def get_video_resolution(self, force: bool = False) -> dict[str, int] | None:
        """Return OBS canvas + scaled output resolution (cached for 30 seconds)."""
        if not self._req:
            return None
        now = time.time()
        if not force and self._video_res_cache and now - self._video_res_ts < 30.0:
            return dict(self._video_res_cache)
        try:
            with self._lock:
                vs = self._req.get_video_settings()
            res = {
                "base_width": int(getattr(vs, "base_width", 0) or 0),
                "base_height": int(getattr(vs, "base_height", 0) or 0),
                "output_width": int(getattr(vs, "output_width", 0) or 0),
                "output_height": int(getattr(vs, "output_height", 0) or 0),
                "fps_numerator": int(getattr(vs, "fps_numerator", 30) or 30),
                "fps_denominator": int(getattr(vs, "fps_denominator", 1) or 1),
            }
        except Exception as exc:
            logger.debug("Could not read OBS video settings: %s", exc)
            return None
        self._video_res_cache = res
        self._video_res_ts = now
        return dict(res)

    def output_is_scaled_down(self) -> bool:
        """True when OBS records/streams below the canvas size (soft facecam)."""
        res = self.get_video_resolution()
        if not res:
            return False
        return res["output_height"] > 0 and res["output_height"] < res["base_height"]

    def _output_active(self) -> bool:
        """True if OBS is streaming or recording (resolution cannot change then)."""
        if not self._req:
            return False
        try:
            with self._lock:
                streaming = bool(getattr(self._req.get_stream_status(), "output_active", False))
                recording = bool(getattr(self._req.get_record_status(), "output_active", False))
            return streaming or recording
        except Exception as exc:
            # Unknown state: refuse the change rather than risk a live glitch.
            logger.debug("Could not read OBS output status: %s", exc)
            return True

    def _replay_buffer_active_locked(self) -> bool:
        """Read the Replay Buffer output state. Call while holding self._lock."""
        try:
            rb = self._req.get_replay_buffer_status()
            return bool(getattr(rb, "output_active", False))
        except Exception:
            return self.replay_buffer_active

    def _wait_replay_buffer(self, want_active: bool, timeout: float = 4.0) -> bool:
        """Poll the Replay Buffer until it reaches the requested state."""
        deadline = time.time() + max(0.0, timeout)
        while time.time() < deadline:
            with self._lock:
                if self._replay_buffer_active_locked() == want_active:
                    return True
            time.sleep(0.15)
        with self._lock:
            return self._replay_buffer_active_locked() == want_active

    def set_output_resolution(self) -> dict[str, int]:
        """Match the scaled output to the canvas so recordings keep full detail.

        OBS refuses to change video settings while *any* output is active, and
        the Replay Buffer counts as one. The watchdog keeps that buffer running,
        so we briefly stop it, apply the new settings, then restart it. A live
        stream or recording is never interrupted - that is reported as an error.
        """
        if not self._req:
            raise RuntimeError("OBS is not connected.")
        res = self.get_video_resolution(force=True)
        if not res or res["base_width"] <= 0 or res["base_height"] <= 0:
            raise RuntimeError("Could not read the OBS canvas resolution.")
        # Streaming/recording is a hard block; only the replay buffer is pausable.
        if self._output_active():
            raise RuntimeError("Stop streaming or recording before changing the OBS resolution.")

        # Tell the watchdog to stand down, then stop the buffer under the lock so
        # it cannot restart between the stop and the settings change.
        with self._lock:
            self._resolution_busy.set()
            try:
                rb_was_active = self._replay_buffer_active_locked()
                if rb_was_active:
                    self._req.stop_replay_buffer()
            except Exception:
                self._resolution_busy.clear()
                raise

        try:
            if rb_was_active and not self._wait_replay_buffer(False, timeout=4.0):
                logger.warning("OBS Replay Buffer did not stop in time; applying settings anyway.")
            with self._lock:
                self._req.set_video_settings(
                    res["fps_numerator"],
                    res["fps_denominator"],
                    res["base_width"],
                    res["base_height"],
                    res["base_width"],
                    res["base_height"],
                )
        finally:
            # Always bring the replay buffer back, even if the change failed.
            if rb_was_active:
                try:
                    with self._lock:
                        if not self._replay_buffer_active_locked():
                            self._req.start_replay_buffer()
                    if self._wait_replay_buffer(True, timeout=4.0):
                        logger.info("OBS Replay Buffer restarted after the resolution change.")
                    else:
                        logger.warning("OBS Replay Buffer did not restart automatically.")
                except Exception as exc:
                    logger.warning("Could not restart the OBS Replay Buffer: %s", exc)
            self._resolution_busy.clear()

        self._video_res_cache = None
        updated = self.get_video_resolution(force=True) or res
        logger.info(
            "OBS output resolution raised to %sx%s (canvas %sx%s).",
            updated["output_width"],
            updated["output_height"],
            updated["base_width"],
            updated["base_height"],
        )
        return updated

    def close(self) -> None:
        self._stop_event.set()
        try:
            if self._evt:
                self._evt.disconnect()
        except Exception:
            pass
        try:
            if self._req:
                self._req.disconnect()
        except Exception:
            pass
