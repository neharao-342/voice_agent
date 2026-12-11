# Real-Time Multimodal Voice Agent

Streams webcam video and microphone audio from the browser to a Python server over a WebSocket. The goal is a spoken reply that starts in under 500 ms after the user stops talking, and that stops in under 150 ms when the user interrupts.

**Status:** Phase 1 (streaming ingestion and VAD) is done. Phases 2–4 come next.

---

## Architecture (Phase 1)

```
Browser                                         Server (FastAPI + asyncio, one Session per connection)
───────                                         ───────────────────────────────────────────────────────
mic ─► AudioWorklet (48k→16k, PCM16, 32 ms) ─┐
                                             ├─► WebSocket /ws ─► receiver ─┬─ audio_q ─► vad_worker (Silero ONNX + segmenter)
webcam ─► canvas ─► JPEG @ 5 fps ────────────┘   (binary frames)           └─ frame slot (newest only) ─► video_worker
                                                                                         │
                                                       EventBus: speech_start · speech_end · vad_prob · frame · stats
                                                                                         │
UI (VAD meter, stats, events) ◄── JSON ◄── sender ◄── out_q ◄── client_forwarder ◄───────┤
                                                                logger ─► logs/session-*.jsonl
```

Design points:

* **Decoupled stages.** Each stage is its own asyncio task. Stages talk only through queues and a publish/subscribe `EventBus`. Later phases (STT, VLM, TTS, barge-in) subscribe to `speech_end` and `speech_start` without changing ingestion code.
* **Single writer.** Only the `sender` task writes to the socket, so messages never interleave.
* **Backpressure.**
  * Audio queue is bounded. If it fills, the oldest frame is dropped and counted, so the socket is never blocked.
  * Video keeps only the newest frame.
  * The browser skips video frames when `ws.bufferedAmount` is high. Audio always goes first.
* **Robustness.**
  * Malformed messages are counted and reported, and never crash the session.
  * The client reconnects with exponential backoff (0.5 s → 8 s).
  * A ping/pong runs every 2 s to measure round-trip time.
  * All tasks are cancelled and cleaned up on disconnect.
* **VAD.**
  * Model: Silero VAD v5 run directly with ONNX Runtime on CPU (no PyTorch needed), about 0.15 ms per 32 ms frame.
  * Hysteresis: speech starts at probability ≥ 0.5 and ends below 0.35.
  * Minimum speech of 96 ms, so clicks and knocks don't start a turn.
  * Minimum silence of 320 ms, so pauses between words don't end a turn.
  * 256 ms of pre-roll, so the first syllable isn't cut off.

### Wire protocol

Binary messages: `[1 byte type][float64 LE timestamp ms][payload]`

| type | direction | payload |
|---|---|---|
| `0x01` | client → server | PCM16 mono 16 kHz audio (512 samples = 32 ms) |
| `0x02` | client → server | JPEG frame |
| `0x03` | server → client | PCM16 TTS audio (Phase 3) |

Control messages are JSON text: `hello`, `ping`/`pong`, `speech_start`, `speech_end`, `vad_prob`, `stats`, `error`.

---

## Quick start

### Option A: Docker (recommended)

```bash
docker compose up --build
```

Open **http://localhost:8000** in **Chrome**, click **Start mic + camera** and allow access.

### Option B: Local Python 3.10+

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn server.app.main:app --host 0.0.0.0 --port 8000
```

macOS and Linux:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server.app.main:app --host 0.0.0.0 --port 8000
```

> The page must be opened as `http://localhost:8000` (not your IP address). Browsers only allow camera and mic on `localhost` or `https`.

---

## Testing Phase 1

### 1. Live, in the browser
Speak, pause and speak again. The badge switches to **speaking**, and the event log shows `speech_start` / `speech_end` with timings. The Transport panel shows RTT, frames per second, bitrate, drops and VAD inference time.

### 2. VAD precision (offline, labelled data)
```bash
python scripts/eval_vad.py            # current settings
python scripts/eval_vad.py --sweep    # compare 5 threshold settings
```
`tests/data/` holds 6 labelled files: clean, 20 dB SNR and 10 dB SNR, 48 utterances in total. They include non-speech distractors (beeps, keyboard clicks, knocks) that must **not** trigger a turn. Regenerate them with `scripts/make_test_audio.py` (needs `espeak-ng`).

To test your own voice, record a 16 kHz mono WAV, write `start_s,end_s` rows into a CSV with the same name, then run `python scripts/eval_vad.py my.wav`.

### 3. Transport robustness (with the server running)
```bash
python scripts/ws_simulator.py                    # 1 simulated client, real-time
python scripts/ws_simulator.py --sessions 5       # 5 clients at once
python scripts/ws_simulator.py --chaos            # + malformed messages
python scripts/ws_simulator.py --reconnects 10    # abrupt disconnects
```

---

## Phase 1 results

Measured on a 2-vCPU cloud Linux machine, CPU only. Re-run on your machine and update this table.

**VAD (`eval_vad.py`, default config, 48 labelled utterances, 6 files)**

| Condition | Precision | Recall | F1 | Turns detected | False turns | Median start delay | Median end-of-turn delay |
|---|---|---|---|---|---|---|---|
| Clean | 0.994 | 0.984 | 0.989 | 16/16 | 0 | 97 ms | 336 ms |
| 20 dB SNR | 0.991 | 0.981 | 0.986 | 16/16 | 0 | 95 ms | 326 ms |
| 10 dB SNR | 0.983 | 0.972 | 0.977 | 16/16 | 0 | 94 ms | 354 ms |
| **All** | **0.990** | **0.979** | **0.984** | **48/48** | **0** | 97 ms | 336 ms (p95 404) |

VAD inference cost: about **0.15 ms per 32 ms frame**, under 0.5% of one CPU core.

**Transport (`ws_simulator.py`)**

* 3 concurrent clients, each streaming 29 s of audio plus 5 fps video, with about 2% malformed messages injected (`--chaos`).
  * Every client received audio at the full 31 frames/s with 0 audio frames dropped.
  * All 8 turns were detected per client, identical across clients.
  * Malformed messages were reported as errors and the sessions kept running.
  * Local round-trip time was about 1.5 ms median.
* 10 abrupt disconnect/reconnect cycles: 10/10 OK, and `/health` returned to 0 active sessions.
* Real Chrome with a WAV file as the fake microphone (44.1 kHz → 16 kHz in the worklet): every utterance was detected, with no JS errors.

**Note on end-of-turn delay.** The silence wait (`VAD_MIN_SILENCE_MS`, default 320 ms) is a deliberate trade-off. A lower value responds faster but risks cutting users off mid-sentence. TTFAB in Phase 3 is measured from the `speech_end` event, and this delay is reported separately.

---

## Configuration

Copy `.env.example` to `.env`. Every VAD value can be tuned with no code changes:

| Variable | Default | Meaning |
|---|---|---|
| `VAD_START_THRESHOLD` | 0.5 | probability needed to count as speech |
| `VAD_END_THRESHOLD` | 0.35 | probability below which counts as silence |
| `VAD_MIN_SPEECH_MS` | 96 | speech needed before `speech_start` fires |
| `VAD_MIN_SILENCE_MS` | 320 | silence needed before `speech_end` fires |
| `VAD_PRE_ROLL_MS` | 256 | audio kept from before speech start |

## Project layout

```
server/app/
  main.py        FastAPI app: /ws, /health, serves the client
  session.py     per-connection pipeline (receiver, vad, video, sender, logger, stats)
  vad.py         Silero ONNX wrapper + streaming segmenter
  events.py      async publish/subscribe EventBus
  protocol.py    binary message format
  metrics.py     JSONL session logs
  config.py      settings (env overridable)
server/models/silero_vad.onnx   Silero VAD v5 (MIT licence)
client/          index.html, app.js, audio-worklet.js, style.css
scripts/         eval_vad.py, ws_simulator.py, make_test_audio.py
tests/data/      labelled VAD test audio
logs/            session-<id>.jsonl (one line per event)
```

## Troubleshooting

* **No camera or mic prompt:** use `http://localhost:8000`, not `127.0.0.1` or a LAN IP, and use Chrome or Edge.
* **"Address already in use":** another program has port 8000. Use `--port 8001` and open that port instead.
* **The agent's own voice triggers VAD (Phase 3+):** keep `echoCancellation: true` (the default here) or use headphones.
