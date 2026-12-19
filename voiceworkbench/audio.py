"""Bounded, in-memory PCM WAV decoder."""

from dataclasses import dataclass
from io import BytesIO
from math import gcd
import wave

import numpy as np
from scipy.signal import resample_poly

RATE = 16000
MAX_SECONDS = 60
MAX_BYTES = 12 * 1024 * 1024
MAX_SOURCE_RATE = 48000
MIN_SOURCE_RATE = 8000


@dataclass(frozen=True)
class Recording:
    samples: np.ndarray
    original_rate: int

    @property
    def channels(self) -> int:
        return self.samples.shape[0]

    @property
    def seconds(self) -> float:
        return self.samples.shape[1] / RATE


def decode_wav(data: bytes) -> Recording:
    """Accept ordinary 16-bit PCM mono/stereo WAV, never write audio to disk."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Provide a non-empty WAV file no larger than 12 MiB.")
    try:
        with wave.open(BytesIO(data), "rb") as src:
            channels, width, sample_rate, frames = (
                src.getnchannels(),
                src.getsampwidth(),
                src.getframerate(),
                src.getnframes(),
            )
            if channels not in (1, 2) or width != 2 or src.getcomptype() != "NONE":
                raise ValueError(
                    "Use uncompressed 16-bit PCM WAV with one or two channels."
                )
            if not MIN_SOURCE_RATE <= sample_rate <= MAX_SOURCE_RATE:
                raise ValueError("Use a sampling rate between 8 and 48 kHz.")
            if frames < 1 or frames > sample_rate * MAX_SECONDS:
                raise ValueError("Recording must be between one sample and 60 seconds.")
            raw = src.readframes(frames)
    except (wave.Error, EOFError, OSError) as err:
        raise ValueError("Invalid or truncated PCM WAV.") from err
    if len(raw) != frames * channels * width:
        raise ValueError("Truncated WAV audio.")
    samples = (
        np.frombuffer(raw, dtype="<i2").reshape(-1, channels).T.astype(np.float32)
        / 32768
    )
    if sample_rate != RATE:
        divisor = gcd(RATE, sample_rate)
        samples = resample_poly(
            samples, RATE // divisor, sample_rate // divisor, axis=1
        )
        samples = np.clip(samples, -1, 1)
    return Recording(np.ascontiguousarray(samples, dtype=np.float32), sample_rate)
