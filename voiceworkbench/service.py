"""Common zero-persistence analysis orchestration for UI and local API."""

from dataclasses import asdict
from threading import BoundedSemaphore
from time import perf_counter

import numpy as np

from .audio import Recording, decode_wav
from .detection import analyze

GATE = BoundedSemaphore(1)
MODEL_NAME = "Silero VAD 6.2.0 (ONNX, CPU)"


class BusyError(RuntimeError):
    """Single worker admission failed; callers may retry."""


def run_analysis(
    data: bytes,
    *,
    separated: bool = False,
    threshold: float = 0.5,
    acquired: bool = False,
):
    if not acquired and not GATE.acquire(blocking=False):
        raise BusyError("The inference worker is busy. Please try again shortly.")
    try:
        rec = decode_wav(data)
        if rec.channels == 2 and not separated:
            rec = Recording(
                np.mean(rec.samples, axis=0, keepdims=True, dtype=np.float32),
                rec.original_rate,
            )
        start = perf_counter()
        probs, segments = analyze(rec, threshold)
        return {
            "duration": rec.seconds,
            "channels": rec.channels,
            "original_sample_rate": rec.original_rate,
            "threshold": threshold,
            "elapsed_seconds": perf_counter() - start,
            "probabilities": probs,
            "segments": [asdict(s) for s in segments],
            "model": MODEL_NAME,
            "scope": "independent-channel co-activity; not diarization"
            if rec.channels == 2
            else "mono speech activity; overlap not inferred",
            "waveform": rec.samples[:, :: max(1, rec.samples.shape[1] // 1000)].copy(),
        }
    finally:
        if not acquired:
            GATE.release()


def export(result):
    # No per-frame samples, probabilities, or raw recording in exports.
    return {k: v for k, v in result.items() if k not in ("probabilities", "waveform")}
