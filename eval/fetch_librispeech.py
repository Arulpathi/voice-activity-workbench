"""Fetch a small fixed CC-BY-4.0 public LibriSpeech test subset; never runs in app."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = "openslr/librispeech_asr"
REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
OFFSETS = list(range(0, 2500, 125))
SERVER = "https://datasets-server.huggingface.co"


def get_bytes(url, maximum):
    with urlopen(url, timeout=30) as response:
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("Public asset exceeds expected bound.")
    return data


def fetch(offset, output):
    query = urlencode(
        dict(dataset=DATASET, config="clean", split="test", offset=offset, length=2)
    )
    response = json.loads(get_bytes(f"{SERVER}/rows?{query}", 128 * 1024))
    rows = []
    for entry in response["rows"]:
        row = entry["row"]
        url = row["audio"][0]["src"]
        if not url.startswith(f"{SERVER}/cached-assets/{DATASET}/--/{REVISION}/"):
            raise ValueError("Unexpected dataset revision or audio source.")
        audio = get_bytes(url, 2 * 1024 * 1024)
        filename = row["id"] + ".flac"
        (output / filename).write_bytes(audio)
        rows.append(
            {
                "row_index": entry["row_idx"],
                "id": row["id"],
                "speaker_id": row["speaker_id"],
                "file": filename,
                "sha256": hashlib.sha256(audio).hexdigest(),
                "bytes": len(audio),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(".evaluation-data/librispeech-test")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [
            row
            for batch in pool.map(lambda offset: fetch(offset, args.output), OFFSETS)
            for row in batch
        ]
    assert len(rows) == len(OFFSETS) * 2
    metadata = {
        "dataset": DATASET,
        "revision": REVISION,
        "split": "clean/test",
        "license": "CC BY 4.0",
        "rows": rows,
    }
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"Retrieved {len(rows)} utterances from {len(set(r['speaker_id'] for r in rows))} speakers."
    )


if __name__ == "__main__":
    main()
