from io import BytesIO
from pathlib import Path
import wave

import numpy as np
import pytest

from voiceworkbench.audio import RATE, decode_wav
from voiceworkbench.detection import (
    FRAME,
    analyze,
    energy_dbfs,
    neural_probabilities,
    timeline,
)

ROOT = Path(__file__).resolve().parents[1]


def wav(samples, rate=RATE):
    samples = np.asarray(samples, dtype="<i2")
    dest = BytesIO()
    with wave.open(dest, "wb") as out:
        out.setnchannels(samples.shape[1])
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())
    return dest.getvalue()


def test_stereo_remains_separated_and_resampling():
    audio = np.zeros((8000, 2), dtype=np.int16)
    audio[:, 0] = 4096
    rec = decode_wav(wav(audio, 8000))
    assert rec.channels == 2
    assert rec.seconds == 1
    assert rec.samples.shape == (2, RATE)
    assert np.all(rec.samples[1] == 0)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not wav",
        wav(np.zeros((4, 3))),
        wav(np.zeros((4, 1)), 4000),
        wav(np.zeros((RATE * 61, 1))),
    ],
)
def test_invalid_inputs(data):
    with pytest.raises(ValueError):
        decode_wav(data)


def test_truncated():
    data = wav(np.zeros((100, 1)))
    with pytest.raises(ValueError, match="Truncated"):
        decode_wav(data[:-3])


def test_exact_segment_partition():
    rows = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 1]], dtype=bool)
    segments = timeline(rows, 4 * FRAME + 9)
    assert [x.label for x in segments] == [
        "Silence",
        "Channel A",
        "Overlap",
        "Channel B",
    ]
    assert segments[-1].end_s == (4 * FRAME + 9) / RATE
    assert sum(s.end_s - s.start_s for s in segments) == segments[-1].end_s


def test_single_channel_never_implies_overlap():
    x = timeline(np.array([[False], [True]]), 2 * FRAME)
    assert [s.label for s in x] == ["Silence", "Speech"]


def test_real_onnx_silence_and_repeatability():
    rec = decode_wav(wav(np.zeros((RATE, 2))))
    p, segments = analyze(rec)
    assert np.array_equal(p, neural_probabilities(rec))
    assert p.shape == (32, 2)
    assert [s.label for s in segments] == ["Silence"]
    assert np.all(energy_dbfs(rec) < -100)


def test_real_onnx_synthetic_speech_example():
    rec = decode_wav((ROOT / "assets" / "synthetic-separated-demo.wav").read_bytes())
    p, segments = analyze(rec)
    assert np.max(p, axis=0).min() > 0.8
    assert {"Silence", "Channel A", "Channel B", "Overlap"}.issubset(
        {s.label for s in segments}
    )
    assert np.array_equal(p, neural_probabilities(rec))
    assert sum(s.end_s - s.start_s for s in segments) == rec.seconds
