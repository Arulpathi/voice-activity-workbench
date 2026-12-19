"""Create original TTS test audio using FFmpeg/flite; no speaker or employer recording."""

from io import BytesIO
from pathlib import Path
import subprocess
import wave

import numpy as np

from voiceworkbench.audio import RATE

ROOT = Path(__file__).resolve().parents[1]


def synth(text: str, voice: str) -> np.ndarray:
    # Internal fixed fixture text, not user input.
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"flite=text='{text}':voice={voice}",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ]
    )
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


def build() -> None:
    a = synth("The release is ready for review. Please check the summary.", "slt")
    b = synth("I have reviewed the changes. The tests are running now.", "rms")
    # Original, synthetic activity: initial silence, A alone, overlap, B alone, final silence.
    start_a = RATE
    start_b = start_a + int(len(a) * 0.55)
    end = max(start_a + len(a), start_b + len(b)) + RATE
    samples = np.zeros((end, 2), dtype=np.float32)
    samples[start_a : start_a + len(a), 0] = a
    samples[start_b : start_b + len(b), 1] = b
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes())
    (ROOT / "assets" / "synthetic-separated-demo.wav").write_bytes(output.getvalue())


if __name__ == "__main__":
    build()
