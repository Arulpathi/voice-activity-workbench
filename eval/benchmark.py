"""Evaluate speech presence and separated-channel co-activity on constructed recordings.

References are clip-level utterance placement, not manually aligned VAD timestamps.
No threshold tuning is performed; all settings fixed before inspecting this subset.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from voiceworkbench.audio import RATE, Recording
from voiceworkbench.detection import FRAME, energy_dbfs, neural_probabilities

THRESHOLD = 0.5
ENERGY_DBFS = -35.0
MIN_SECONDS = 0.2


def decode_flac(path):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        timeout=30,
    )
    audio = np.frombuffer(data, dtype="<f4").copy()
    if not 0.5 <= len(audio) / RATE <= 60 or not np.isfinite(audio).all():
        raise ValueError("Unexpected duration or invalid audio.")
    return audio


def active_seconds(mask, length):
    sizes = np.minimum(FRAME, length - np.arange(len(mask)) * FRAME)
    return float(np.sum(sizes[mask]) / RATE)


def classify(samples, overlap=False):
    rec = Recording(np.ascontiguousarray(samples, dtype=np.float32), RATE)
    start = perf_counter()
    probs = neural_probabilities(rec)
    elapsed = perf_counter() - start
    nn = probs >= THRESHOLD
    baseline = energy_dbfs(rec) >= ENERGY_DBFS
    if overlap:
        nn, baseline = nn.all(axis=1), baseline.all(axis=1)
    else:
        nn, baseline = nn.any(axis=1), baseline.any(axis=1)
    a, b = (active_seconds(x, samples.shape[1]) for x in (nn, baseline))
    return {
        "neural": a >= MIN_SECONDS,
        "energy": b >= MIN_SECONDS,
        "neural_active_s": round(a, 4),
        "energy_active_s": round(b, 4),
        "duration_s": round(samples.shape[1] / RATE, 4),
        "inference_s": round(elapsed, 6),
    }


def metrics(rows, method):
    tp = sum(r["reference"] and r[method] for r in rows)
    fp = sum(not r["reference"] and r[method] for r in rows)
    tn = sum(not r["reference"] and not r[method] for r in rows)
    fn = sum(r["reference"] and not r[method] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "accuracy": (tp + tn) / len(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    rng = np.random.default_rng(20261219)
    rows, clips, speakers = [], [], []
    for entry in manifest["rows"]:
        path = args.data / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {entry['file']}")
        x = decode_flac(path)
        clips.append(x)
        speakers.append(entry["speaker_id"])
        # Use entire human-read utterance; non-speech controls are independently generated.
        rms = max(float(np.sqrt(np.mean(x**2))), 1e-5)
        white = rng.normal(0, 1, len(x)).astype(np.float32)
        white *= rms / float(np.sqrt(np.mean(white**2)))
        noisy = np.clip(x + white * 10 ** (-10 / 20), -1, 1)
        tone = (
            np.sin(2 * np.pi * 440 * np.arange(len(x)) / RATE) * rms * np.sqrt(2)
        ).astype(np.float32)
        controls = {
            "clean_human": (True, x),
            "human_10db_noise": (True, noisy),
            "digital_silence": (False, np.zeros_like(x)),
            "white_noise_matched_rms": (False, white),
            "tone_matched_rms": (False, tone),
        }
        for kind, (reference, audio) in controls.items():
            result = classify(audio[None, :])
            rows.append(
                {
                    "source_id": entry["id"],
                    "speaker_id": entry["speaker_id"],
                    "case": kind,
                    "reference": reference,
                    **result,
                }
            )

    # Pair two actual distinct readers; known placement provides a coarse clip-level
    # overlap/no-overlap reference, not frame-level speech boundary annotations.
    overlap_rows = []
    for i in range(0, len(clips), 2):
        j = next(
            (k for k in range(i + 1, len(clips)) if speakers[k] != speakers[i]), None
        )
        if j is None:
            j = next(k for k in range(len(clips)) if speakers[k] != speakers[i])
        a, b = clips[i][: 3 * RATE], clips[j][: 3 * RATE]
        for overlap in (False, True):
            start_a = RATE // 2
            start_b = start_a + (RATE // 2 if overlap else len(a) + RATE // 2)
            length = max(start_a + len(a), start_b + len(b)) + RATE // 2
            stereo = np.zeros((2, length), dtype=np.float32)
            stereo[0, start_a : start_a + len(a)] = a
            stereo[1, start_b : start_b + len(b)] = b
            overlap_rows.append(
                {
                    "source_ids": [manifest["rows"][k]["id"] for k in (i, j)],
                    "speaker_ids": [speakers[i], speakers[j]],
                    "reference": overlap,
                    **classify(stereo, overlap=True),
                }
            )
    summary = {
        "source": {k: v for k, v in manifest.items() if k != "rows"},
        "real_utterances": len(clips),
        "distinct_readers": len(set(speakers)),
        "thresholds": {
            "neural": THRESHOLD,
            "energy_dbfs": ENERGY_DBFS,
            "min_activity_seconds": MIN_SECONDS,
        },
        "presence": {
            "cases": len(rows),
            **{m: metrics(rows, m) for m in ("neural", "energy")},
        },
        "separated_overlap": {
            "cases": len(overlap_rows),
            **{m: metrics(overlap_rows, m) for m in ("neural", "energy")},
        },
        "limits": "Small selected English read-speech sample; algorithmic clip-level references, synthetic negatives, noise and channel placements, not frame-annotated boundary or mixed-channel overlap accuracy.",
        "manifest": manifest["rows"],
        "presence_cases": rows,
        "overlap_cases": overlap_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "real_utterances",
                    "distinct_readers",
                    "presence",
                    "separated_overlap",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
