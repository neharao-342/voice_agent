"""One Session per WebSocket connection.

Concurrent asyncio tasks, connected only by queues and the event bus:

    receiver ──audio_q──► vad_worker ──bus: speech_start / speech_end / vad_prob──┐
        └──────frame slot──► video_worker ──bus: frame──────────────────────────┤
                                                                                 ▼
    sender ◄──out_q── client_forwarder (subscribes to bus)      logger (subscribes to bus)

The sender is the ONLY task that writes to the socket, so sends never interleave.
Later phases add more subscribers (turn manager, inference, TTS) without
changing anything here.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid

import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from . import protocol
from .config import Settings
from .events import EventBus
from .metrics import RollingStat, SessionLog
from .vad import FRAME, SileroModel, SileroVAD, VADSegmenter

log = logging.getLogger("session")

CLIENT_EVENTS = {"speech_start", "speech_end", "vad_prob", "stats", "error", "session"}


class Session:
    def __init__(self, ws: WebSocket, model: SileroModel, cfg: Settings):
        self.id = uuid.uuid4().hex[:8]
        self.ws = ws
        self.cfg = cfg
        self.bus = EventBus()
        self.log = SessionLog(cfg.log_dir, self.id)

        self.audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=cfg.audio_queue_max)
        self.frame_slot: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue(maxsize=1)  # latest frame only
        self.out_q: asyncio.Queue[str | bytes] = asyncio.Queue(maxsize=cfg.out_queue_max)

        self.vad = SileroVAD(model)
        self.seg = VADSegmenter(cfg.vad)
        self.latest_frame: tuple[float, bytes] | None = None   # read by later phases

        # counters (reset every stats interval unless noted)
        self.c = dict(audio_frames=0, audio_bytes=0, video_frames=0, video_bytes=0,
                      audio_dropped=0, video_dropped=0, out_dropped=0)
        self.protocol_errors = 0           # total, not reset
        self.vad_ms = RollingStat()

    # ------------------------------------------------------------------ lifecycle
    async def run(self) -> None:
        self.log.write("session_open", session=self.id)
        self.bus.publish("session", id=self.id, vad=self.cfg.vad.__dict__)
        tasks = [
            asyncio.create_task(self._receiver(), name="receiver"),
            asyncio.create_task(self._vad_worker(), name="vad"),
            asyncio.create_task(self._video_worker(), name="video"),
            asyncio.create_task(self._client_forwarder(), name="forwarder"),
            asyncio.create_task(self._sender(), name="sender"),
            asyncio.create_task(self._logger(), name="logger"),
            asyncio.create_task(self._stats(), name="stats"),
        ]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception() is not None:
                    log.error("[%s] task %s crashed: %r", self.id, t.get_name(), t.exception())
                    self.log.write("task_crash", task=t.get_name(), error=repr(t.exception()))
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.log.write("session_close", protocol_errors=self.protocol_errors)
            self.log.close()
            if self.ws.client_state == WebSocketState.CONNECTED:
                try:
                    await self.ws.close()
                except Exception:
                    pass
            log.info("[%s] session closed", self.id)

    # ------------------------------------------------------------------ ingest
    async def _receiver(self) -> None:
        while True:
            try:
                msg = await self.ws.receive()
            except WebSocketDisconnect:
                return
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                self._on_binary(msg["bytes"])
            elif msg.get("text") is not None:
                self._on_text(msg["text"])

    def _on_binary(self, data: bytes) -> None:
        try:
            kind, ts, payload = protocol.unpack(data)
        except protocol.ProtocolError as e:
            self._protocol_error(str(e))
            return

        if kind == protocol.MSG_AUDIO_IN:
            if len(payload) % 2:
                self._protocol_error("odd-length PCM16 payload")
                return
            self.c["audio_frames"] += 1
            self.c["audio_bytes"] += len(payload)
            if self.audio_q.full():                  # backpressure: drop oldest, never block the socket
                self.audio_q.get_nowait()
                self.c["audio_dropped"] += 1
            self.audio_q.put_nowait(payload)

        elif kind == protocol.MSG_VIDEO_IN:
            if not payload.startswith(b"\xff\xd8"):
                self._protocol_error("video payload is not a JPEG")
                return
            self.c["video_frames"] += 1
            self.c["video_bytes"] += len(payload)
            if self.frame_slot.full():                # only the newest frame matters
                self.frame_slot.get_nowait()
                self.c["video_dropped"] += 1
            self.frame_slot.put_nowait((ts, payload))

    def _on_text(self, text: str) -> None:
        try:
            m = json.loads(text)
        except json.JSONDecodeError:
            self._protocol_error("invalid JSON")
            return
        t = m.get("type")
        if t == "ping":   # answer immediately so the client can measure round-trip time
            self._enqueue_out(json.dumps({"type": "pong", "t": m.get("t"), "server_ms": time.time() * 1000}))
        elif t == "hello":
            self.log.write("client_hello", **{k: v for k, v in m.items() if k != "type"})
        elif t == "reset_vad":
            self.vad.reset()
            self.seg.reset()

    def _protocol_error(self, reason: str) -> None:
        self.protocol_errors += 1
        if self.protocol_errors <= 20:   # don't flood the client or the log
            self.bus.publish("error", reason=reason)

    # ------------------------------------------------------------------ VAD
    async def _vad_worker(self) -> None:
        buf = bytearray()
        frame_bytes = FRAME * 2
        n = 0
        while True:
            buf += await self.audio_q.get()
            while len(buf) >= frame_bytes:          # re-chunk: works whatever size the client sends
                frame = bytes(buf[:frame_bytes])
                del buf[:frame_bytes]
                x = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0

                t0 = time.perf_counter()
                p = self.vad.prob(x)
                self.vad_ms.add((time.perf_counter() - t0) * 1000)

                for ev in self.seg.process(frame, p):
                    if ev.kind == "speech_start":
                        self.bus.publish("speech_start", audio_ms=ev.audio_ms,
                                         detect_delay_ms=ev.detection_delay_ms)
                    else:
                        self.bus.publish("speech_end", audio_ms=ev.audio_ms,
                                         detect_delay_ms=ev.detection_delay_ms,
                                         duration_ms=ev.duration_ms, forced=ev.forced,
                                         audio=ev.audio)   # PCM16 utterance for STT (Phase 3)
                n += 1
                if n % self.cfg.vad_prob_every_n_frames == 0:
                    self.bus.publish("vad_prob", p=round(p, 3), speaking=self.seg.in_speech)
            await asyncio.sleep(0)                  # let other tasks run between bursts

    # ------------------------------------------------------------------ video
    async def _video_worker(self) -> None:
        # Phase 1: keep the newest frame and announce it. Phase 2 adds change detection here.
        while True:
            ts, jpeg = await self.frame_slot.get()
            self.latest_frame = (ts, jpeg)
            self.bus.publish("frame", client_ts=ts, size=len(jpeg), jpeg=jpeg)

    # ------------------------------------------------------------------ output
    async def _client_forwarder(self) -> None:
        q = self.bus.subscribe(CLIENT_EVENTS)
        while True:
            ev = await q.get()
            data = {k: v for k, v in ev.data.items() if not isinstance(v, (bytes, bytearray))}
            self._enqueue_out(json.dumps({"type": ev.name, **data}))

    def _enqueue_out(self, item: str | bytes) -> None:
        if self.out_q.full():
            self.out_q.get_nowait()
            self.c["out_dropped"] += 1
        self.out_q.put_nowait(item)

    async def _sender(self) -> None:
        while True:
            item = await self.out_q.get()
            try:
                if isinstance(item, bytes):
                    await self.ws.send_bytes(item)
                else:
                    await self.ws.send_text(item)
            except (WebSocketDisconnect, RuntimeError):
                return

    # ------------------------------------------------------------------ observability
    async def _logger(self) -> None:
        q = self.bus.subscribe(None)
        while True:
            ev = await q.get()
            if ev.name in ("vad_prob", "frame"):     # too frequent; summarised in stats instead
                continue
            self.log.write(ev.name, **ev.data)

    async def _stats(self) -> None:
        interval = self.cfg.stats_interval_s
        while True:
            await asyncio.sleep(interval)
            c = self.c
            self.bus.publish(
                "stats",
                audio_fps=round(c["audio_frames"] / interval, 1),
                audio_kbps=round(c["audio_bytes"] * 8 / 1000 / interval, 1),
                video_fps=round(c["video_frames"] / interval, 1),
                video_kbps=round(c["video_bytes"] * 8 / 1000 / interval, 1),
                audio_dropped=c["audio_dropped"], video_dropped=c["video_dropped"],
                out_dropped=c["out_dropped"], audio_q=self.audio_q.qsize(),
                vad_ms_mean=round(self.vad_ms.mean, 3), vad_ms_max=round(self.vad_ms.max, 3),
                protocol_errors=self.protocol_errors, in_speech=self.seg.in_speech,
            )
            for k in c:
                c[k] = 0
            self.vad_ms.reset()
