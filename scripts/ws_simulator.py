"""Transport robustness test: pretends to be one or more browsers.

Streams a WAV file in real time (32 ms PCM16 frames) plus synthetic JPEG
frames over the real WebSocket, then reports what the server saw.

    python scripts/ws_simulator.py                                  # one client, tests/data/clean_01.wav
    python scripts/ws_simulator.py --sessions 5                     # 5 clients at once
    python scripts/ws_simulator.py --chaos                          # also send malformed messages
    python scripts/ws_simulator.py --reconnects 5                   # abrupt disconnect/reconnect cycles
    python scripts/ws_simulator.py --url ws://localhost:8000/ws --wav my.wav

Server must be running first (see README).
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import statistics as st
import struct
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
HDR = struct.Struct("<Bd")
FRAME = 512
FRAME_S = FRAME / 16000


def make_jpeg(i: int) -> bytes:
    img = Image.new("RGB", (640, 480), (30, 30, 40))
    d = ImageDraw.Draw(img)
    d.rectangle([50 + (i * 7) % 400, 100, 200 + (i * 7) % 400, 300], fill=(200, 80, 60))
    d.text((20, 20), f"frame {i}", fill=(255, 255, 255))
    b = io.BytesIO()
    img.save(b, "JPEG", quality=70)
    return b.getvalue()


def labels_for(wav: Path) -> list[tuple[float, float]]:
    p = wav.with_suffix(".csv")
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            a, b = line.split(",")
            out.append((float(a), float(b)))
        except ValueError:
            pass
    return out


async def client(idx: int, url: str, audio: np.ndarray, fps: float, chaos: bool, speed: float) -> dict:
    jpegs = [make_jpeg(i) for i in range(10)]
    events, rtts, stats = [], [], []
    sent = dict(audio=0, video=0, bad=0)
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "userAgent": f"simulator-{idx}"}))

        async def reader():
            async for msg in ws:
                if isinstance(msg, bytes):
                    continue
                m = json.loads(msg)
                if m["type"] == "pong":
                    rtts.append((time.perf_counter() * 1000) - m["t"])
                elif m["type"] == "stats":
                    stats.append(m)
                elif m["type"] in ("speech_start", "speech_end", "error"):
                    m["recv_wall"] = time.perf_counter()
                    events.append(m)

        rd = asyncio.create_task(reader())
        t0 = time.perf_counter()
        n_frames = len(audio) // FRAME
        next_video = 0.0
        for i in range(n_frames):
            stream_t = i * FRAME_S
            chunk = audio[i * FRAME:(i + 1) * FRAME].tobytes()
            await ws.send(HDR.pack(1, time.time() * 1000) + chunk)
            sent["audio"] += 1
            if stream_t >= next_video:
                await ws.send(HDR.pack(2, time.time() * 1000) + jpegs[sent["video"] % len(jpegs)])
                sent["video"] += 1
                next_video += 1 / fps
            if i % 60 == 0:
                await ws.send(json.dumps({"type": "ping", "t": time.perf_counter() * 1000}))
            if chaos and random.random() < 0.02:
                bad = random.choice([b"", b"\x07" + b"\x00" * 20, HDR.pack(1, 0) + b"\x01",
                                     HDR.pack(2, 0) + b"not a jpeg", "{not json"])
                await ws.send(bad)
                sent["bad"] += 1
            if speed > 0:   # pace like a real microphone
                delay = t0 + (i + 1) * FRAME_S / speed - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
        await asyncio.sleep(1.5)     # let trailing events + stats arrive
        rd.cancel()
    return dict(idx=idx, events=events, rtts=rtts, stats=stats, sent=sent,
                duration=time.perf_counter() - t0)


async def reconnect_test(url: str, audio: np.ndarray, cycles: int) -> None:
    ok = 0
    for c in range(cycles):
        try:
            ws = await websockets.connect(url)
            for i in range(random.randint(10, 60)):
                await ws.send(HDR.pack(1, 0) + audio[i * FRAME:(i + 1) * FRAME].tobytes())
            ws.transport.abort()          # rip the connection out, no close handshake
            ok += 1
        except Exception as e:
            print(f"cycle {c}: {e!r}")
        await asyncio.sleep(0.2)
    print(f"reconnect test: {ok}/{cycles} abrupt disconnect/reconnect cycles OK")


def report(r: dict, labels: list[tuple[float, float]]) -> None:
    starts = [e for e in r["events"] if e["type"] == "speech_start"]
    ends = [e for e in r["events"] if e["type"] == "speech_end"]
    errors = [e for e in r["events"] if e["type"] == "error"]
    drops = sum(s["audio_dropped"] for s in r["stats"])
    print(f"\n--- client {r['idx']}: sent {r['sent']['audio']} audio / {r['sent']['video']} video / "
          f"{r['sent']['bad']} malformed msgs in {r['duration']:.1f}s")
    print(f"    speech_start={len(starts)} speech_end={len(ends)} (labelled utterances: {len(labels) or 'n/a'})")
    if r["rtts"]:
        print(f"    RTT median {st.median(r['rtts']):.1f} ms, max {max(r['rtts']):.1f} ms")
    if r["stats"]:
        afps = [s["audio_fps"] for s in r["stats"] if s["audio_fps"] > 0]
        print(f"    server audio fps (expect 31.2): median {st.median(afps) if afps else 0}; "
              f"audio dropped={drops}; VAD max {max(s['vad_ms_max'] for s in r['stats']):.2f} ms/frame")
    if errors:
        print(f"    server reported {len(errors)} protocol errors (expected with --chaos) and kept running")
    for e in ends[:20]:
        print(f"    turn: {e['audio_ms'] - e['duration_ms']:>6} -> {e['audio_ms']:>6} ms  "
              f"(end detected after {e['detect_delay_ms']} ms)")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--wav", type=Path, default=ROOT / "tests" / "data" / "clean_01.wav")
    ap.add_argument("--sessions", type=int, default=1)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time, 0 = as fast as possible")
    ap.add_argument("--chaos", action="store_true")
    ap.add_argument("--reconnects", type=int, default=0)
    a = ap.parse_args()

    audio, sr = sf.read(a.wav, dtype="int16")
    if sr != 16000:
        sys.exit("WAV must be 16 kHz mono")
    if a.reconnects:
        await reconnect_test(a.url, audio, a.reconnects)
        return
    results = await asyncio.gather(*(client(i, a.url, audio, a.fps, a.chaos, a.speed)
                                     for i in range(a.sessions)))
    labels = labels_for(a.wav)
    for r in results:
        report(r, labels)


if __name__ == "__main__":
    asyncio.run(main())
