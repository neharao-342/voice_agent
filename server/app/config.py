"""All tunable settings in one place. Every value can be overridden with an
environment variable of the same name (e.g. VAD_START_THRESHOLD=0.6)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class VADConfig:
    # Probability needed to count a frame as speech (entering speech).
    start_threshold: float = field(default_factory=lambda: _f("VAD_START_THRESHOLD", 0.5))
    # Probability below which a frame counts as silence (leaving speech).
    # Lower than start_threshold = hysteresis, so speech doesn't flicker on/off.
    end_threshold: float = field(default_factory=lambda: _f("VAD_END_THRESHOLD", 0.35))
    # Speech must last this long before we fire speech_start (filters clicks/coughs).
    min_speech_ms: int = field(default_factory=lambda: _i("VAD_MIN_SPEECH_MS", 96))
    # Silence must last this long before we fire speech_end (end of the user's turn).
    min_silence_ms: int = field(default_factory=lambda: _i("VAD_MIN_SILENCE_MS", 320))
    # Audio kept from before speech_start so the first syllable isn't cut off.
    pre_roll_ms: int = field(default_factory=lambda: _i("VAD_PRE_ROLL_MS", 256))
    # Force-end very long utterances.
    max_utterance_s: float = field(default_factory=lambda: _f("VAD_MAX_UTTERANCE_S", 30.0))


@dataclass(frozen=True)
class Settings:
    sample_rate: int = 16000
    frame_samples: int = 512                     # 32 ms at 16 kHz (Silero's frame size)
    vad_model_path: Path = field(
        default_factory=lambda: Path(os.getenv("VAD_MODEL_PATH", ROOT / "server" / "models" / "silero_vad.onnx")))
    log_dir: Path = field(default_factory=lambda: Path(os.getenv("LOG_DIR", ROOT / "logs")))
    client_dir: Path = ROOT / "client"
    audio_queue_max: int = field(default_factory=lambda: _i("AUDIO_QUEUE_MAX", 256))   # ~8 s of audio
    out_queue_max: int = field(default_factory=lambda: _i("OUT_QUEUE_MAX", 512))
    vad_prob_every_n_frames: int = 3             # send VAD probability to the UI ~10x/second
    stats_interval_s: float = 1.0
    vad: VADConfig = field(default_factory=VADConfig)


settings = Settings()
