"""Watch triggers: Shout (adaptive dB), YouTube Live Chat, and Hotkey/Manual."""

from __future__ import annotations

import logging
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any, Callable

logger = logging.getLogger("clipper")


class TriggerEngine:
    """Monitors shout, chat, and manual/hotkey triggers with 40s merge/cooldown."""

    def __init__(self, cfg: dict[str, Any], on_moment: Callable[[dict[str, Any]], None]):
        self.cfg = cfg
        self.t_cfg = cfg.get("triggers", {})
        self.shout_cfg = self.t_cfg.get("shout", {})
        self.chat_cfg = self.t_cfg.get("chat", {})
        self.on_moment = on_moment

        self.cooldown_s = float(self.t_cfg.get("cooldown_seconds", 40))

        # Shout state
        self._mic_sec_bucket: list[float] = []
        self._mic_sec_start = time.time()
        self._talking_history: deque[tuple[float, float]] = deque()
        self.current_mic_db = -90.0
        self.normal_mic_db = -24.0
        self.shout_threshold_db = -11.0

        # Chat state
        self.chat_connected = False
        self.chat_url = cfg.get("stream", {}).get("live_stream_url", "").strip()
        self._chat_start_ts = time.time()
        self._chat_bucket_start = time.time()
        self._chat_bucket_msgs: list[str] = []
        self._chat_history: deque[int] = deque(maxlen=18)  # 3 minutes of 10s buckets
        self.current_chat_rate = 0
        self.normal_chat_rate = 0.0

        # Merge / cooldown state
        self._lock = threading.Lock()
        self._last_moment_ts = 0.0
        self._active_moment: dict[str, Any] | None = None
        self._stop_event = threading.Event()
        self._chat_thread: threading.Thread | None = None

    def feed_mic_db(self, db: float) -> None:
        """Receive ~50ms mic level from OBS and evaluate whole-second shout rules."""
        self.current_mic_db = db
        if not self.shout_cfg.get("enabled", True):
            return

        now = time.time()
        self._mic_sec_bucket.append(db)
        if now - self._mic_sec_start < 1.0:
            return

        sec_db = statistics.mean(self._mic_sec_bucket)
        self._mic_sec_bucket.clear()
        self._mic_sec_start = now

        talking_thresh = float(self.shout_cfg.get("talking_threshold_db", -30.0))
        window_s = float(self.shout_cfg.get("baseline_window_seconds", 180))
        above_normal = float(self.shout_cfg.get("db_above_normal", 13.0))
        floor_db = float(self.shout_cfg.get("min_floor_db", -13.0))

        if sec_db > talking_thresh:
            self._talking_history.append((now, sec_db))
        while self._talking_history and now - self._talking_history[0][0] > window_s:
            self._talking_history.popleft()

        if len(self._talking_history) >= 5:
            self.normal_mic_db = statistics.median(val for _, val in self._talking_history)
        self.shout_threshold_db = max(self.normal_mic_db + above_normal, floor_db)

        if sec_db >= self.shout_threshold_db and len(self._talking_history) >= 5:
            logger.info(
                "TRIGGER [SHOUT] sec_db=%.1f dB | normal=%.1f dB | thresh=%.1f dB",
                sec_db,
                self.normal_mic_db,
                self.shout_threshold_db,
            )
            self._emit_trigger(
                kind="shout",
                moment_ts=now,
                details={"sec_db": round(sec_db, 1), "normal_db": round(self.normal_mic_db, 1)},
            )

    def trigger_hotkey(self, source: str = "hotkey") -> None:
        """Fire an immediate manual/hotkey 50-second clip trigger."""
        now = time.time()
        logger.info("TRIGGER [%s] immediate 50s clip requested", source.upper())
        self._emit_trigger(kind=source, moment_ts=now, details={"hotkey": True})

    def _emit_trigger(self, kind: str, moment_ts: float, details: dict[str, Any]) -> None:
        with self._lock:
            if self._active_moment and (moment_ts - self._last_moment_ts) <= self.cooldown_s:
                self._active_moment["triggers"].append({"type": kind, "ts": moment_ts, **details})
                self._active_moment["score_bonus"] = min(3, self._active_moment["score_bonus"] + 1)
                logger.info(
                    "Merged trigger [%s] into active moment %s (bonus=+%d)",
                    kind,
                    self._active_moment["id"],
                    self._active_moment["score_bonus"],
                )
                return

            moment = {
                "id": f"m_{int(moment_ts)}",
                "moment_ts": moment_ts,
                "is_hotkey": kind in ("hotkey", "manual"),
                "triggers": [{"type": kind, "ts": moment_ts, **details}],
                "score_bonus": 0,
            }
            self._active_moment = moment
            self._last_moment_ts = moment_ts

        threading.Thread(target=self.on_moment, args=(moment,), daemon=True).start()

    def start_chat_watcher(self) -> None:
        """Start background YouTube live chat listener if enabled."""
        if not self.chat_cfg.get("enabled", True):
            return
        if self._chat_thread and self._chat_thread.is_alive():
            return
        self._stop_event.clear()
        self._chat_thread = threading.Thread(target=self._chat_loop, daemon=True)
        self._chat_thread.start()

    def _resolve_live_url(self) -> str:
        if self.chat_url:
            return self.chat_url
        channel_url = self.cfg.get("stream", {}).get("youtube_channel_url", "").strip()
        if not channel_url:
            return ""
        live_probe = channel_url.rstrip("/") + "/live"
        try:
            res = subprocess.run(
                [sys.executable, "-m", "yt_dlp", "--js-runtimes", "node", "--get-id", "--no-warnings", live_probe],
                capture_output=True,
                text=True,
                timeout=15,
            )
            vid = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
            if vid:
                return f"https://www.youtube.com/watch?v={vid}"
        except Exception:
            pass
        return ""

    def _chat_loop(self) -> None:
        self._chat_start_ts = time.time()
        while not self._stop_event.is_set():
            url = self._resolve_live_url()
            if not url:
                self.chat_connected = False
                self._stop_event.wait(20.0)
                continue

            try:
                from chat_downloader import ChatDownloader  # type: ignore

                logger.info("Connecting to YouTube live chat: %s", url)
                chat = ChatDownloader().get_chat(url)
                self.chat_connected = True
                for msg in chat:
                    if self._stop_event.is_set():
                        break
                    text = str(msg.get("message", "") or "")
                    self._process_chat_message(text)
            except Exception as exc:
                self.chat_connected = False
                logger.warning("Chat listener disconnected (%s). Retrying in 15s...", exc)
                self._stop_event.wait(15.0)

    def _process_chat_message(self, text: str) -> None:
        now = time.time()
        bucket_s = float(self.chat_cfg.get("bucket_seconds", 10))
        self._chat_bucket_msgs.append(text)
        if now - self._chat_bucket_start < bucket_s:
            return

        msgs = list(self._chat_bucket_msgs)
        self._chat_bucket_msgs.clear()
        self._chat_bucket_start = now

        count = len(msgs)
        self.current_chat_rate = count
        if self._chat_history:
            self.normal_chat_rate = statistics.median(self._chat_history)
        self._chat_history.append(count)

        warmup_s = float(self.chat_cfg.get("warmup_minutes", 5)) * 60.0
        if now - self._chat_start_ts < warmup_s:
            return

        delay_offset = float(self.chat_cfg.get("delay_offset_seconds", 12))
        spike_mult = float(self.chat_cfg.get("spike_multiplier", 2.5))
        min_msgs = int(self.chat_cfg.get("min_messages", 5))

        if count >= min_msgs and self.normal_chat_rate > 0 and count >= self.normal_chat_rate * spike_mult:
            logger.info(
                "TRIGGER [CHAT SPIKE] count=%d | median=%.1f | offset=-%ds",
                count,
                self.normal_chat_rate,
                int(delay_offset),
            )
            self._emit_trigger(
                kind="chat_spike",
                moment_ts=now - delay_offset,
                details={"count": count, "median": round(self.normal_chat_rate, 1)},
            )
            return

        hype_words = [w.lower() for w in self.chat_cfg.get("hype_words", [])]
        hype_min = int(self.chat_cfg.get("hype_word_min_count", 4))
        hype_ratio = float(self.chat_cfg.get("hype_word_min_ratio", 0.33))
        hype_hits = sum(1 for m in msgs if any(w in m.lower() for w in hype_words))
        if count > 0 and hype_hits >= hype_min and (hype_hits / count) >= hype_ratio:
            logger.info(
                "TRIGGER [CHAT HYPE] hits=%d/%d | offset=-%ds",
                hype_hits,
                count,
                int(delay_offset),
            )
            self._emit_trigger(
                kind="chat_hype",
                moment_ts=now - delay_offset,
                details={"hype_hits": hype_hits, "total": count},
            )

    def stop(self) -> None:
        self._stop_event.set()
