"""CPU-only VAD and interpretable energy comparison; independent channel state."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from .audio import RATE, Recording

FRAME = 512
CONTEXT = 64
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "silero_vad_16k_op15.onnx"
MODEL_SHA256 = "7ed98ddbad84ccac4cd0aeb3099049280713df825c610a8ed34543318f1b2c49"


@lru_cache(maxsize=1)
def model_session():
    import onnxruntime as ort

    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != MODEL_SHA256:
        raise RuntimeError("Silero ONNX artifact checksum mismatch.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
    )


def neural_probabilities(recording: Recording) -> np.ndarray:
    """One recurrent state per channel and analysis; cached model only, never inputs."""
    audio = recording.samples
    channels, n = audio.shape
    nframes = (n + FRAME - 1) // FRAME
    audio = np.pad(audio, ((0, 0), (0, nframes * FRAME - n)))
    context = np.zeros((channels, CONTEXT), dtype=np.float32)
    state = np.zeros((2, channels, 128), dtype=np.float32)
    result = np.empty((nframes, channels), dtype=np.float32)
    session = model_session()
    for i in range(nframes):
        block = audio[:, i * FRAME : (i + 1) * FRAME]
        combined = np.concatenate((context, block), axis=1)
        output, state = session.run(
            None,
            {"input": combined, "state": state, "sr": np.array(RATE, dtype=np.int64)},
        )
        result[i, :] = output[:, 0]
        context = combined[:, -CONTEXT:]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise RuntimeError("Invalid model probabilities.")
    return result


def energy_dbfs(recording: Recording) -> np.ndarray:
    """Interpretable baseline, not a speech classifier: loud non-speech may trigger it."""
    audio = recording.samples
    nframes = (audio.shape[1] + FRAME - 1) // FRAME
    padded = np.pad(audio, ((0, 0), (0, nframes * FRAME - audio.shape[1])))
    blocks = padded.reshape(recording.channels, nframes, FRAME)
    rms = np.sqrt(np.mean(blocks**2, axis=2))
    return (20 * np.log10(np.maximum(rms, 1e-8))).T


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    label: str


def timeline(active: np.ndarray, samples: int) -> list[Segment]:
    """Join identical frame states. Last segment ends at real sample duration."""
    if active.ndim != 2 or active.shape[1] not in (1, 2):
        raise ValueError("Expected one or two per-frame channel activity columns.")
    if samples < 1 or len(active) != (samples + FRAME - 1) // FRAME:
        raise ValueError("Activity count does not match audio length.")
    mono = ("Silence", "Speech")
    stereo = ("Silence", "Channel A", "Channel B", "Overlap")
    codes = active[:, 0].astype(int)
    if active.shape[1] == 2:
        codes += 2 * active[:, 1].astype(int)
    labels = mono if active.shape[1] == 1 else stereo
    boundaries = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1, len(codes)]
    return [
        Segment(
            start_s=int(start) * FRAME / RATE,
            end_s=min(int(end) * FRAME, samples) / RATE,
            label=labels[codes[start]],
        )
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]


def analyze(
    recording: Recording, threshold: float = 0.5
) -> tuple[np.ndarray, list[Segment]]:
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Threshold must be between zero and one.")
    probs = neural_probabilities(recording)
    return probs, timeline(probs >= threshold, recording.samples.shape[1])
