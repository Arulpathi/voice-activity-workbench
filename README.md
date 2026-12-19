# Voice Activity & Overlap Detection Workbench

Independent applied audio ML portfolio project. Analyze speech activity in mono or mixed stereo audio and co-activity of **two independently captured channels** with the pretrained MIT-licensed Silero VAD 6.2.0 ONNX model. This is **not** source separation, speaker diarization, identity recognition, or mixed-audio overlap detection. No Samsung, Caterpillar, employer code, recordings, metrics, or internal materials are used; no affiliation implied.

## Try it

**[Launch Voice Activity Workbench](https://voice-activity-workbench.streamlit.app/)** — deployed on Streamlit Community Cloud Free and independently verified without signing in on 19 December 2026. No LLM account, third-party inference key, database, or paid API is needed.

1. Select **Try an example** (an original computer-generated separated-track dialogue), **Analyze a WAV file**, or **Record microphone**.
2. Before uploading/recording, confirm that the audio is authorized and non-sensitive. Ordinary stereo and microphone recordings are analyzed as mono. Enable independent-channel mode only when each channel truly contains a separate source.
3. Choose a speech score threshold and click **Analyze audio**.
4. Review the activity timeline, waveform, model scores, and timestamped segments; export CSV/JSON. Clear workspace afterward.

## Architecture

```text
Streamlit UI / local FastAPI
        ↓
strict bounded PCM WAV parser (8–48 kHz, mono/stereo, 16-bit)
        ↓
polyphase resampling to 16 kHz
        ↓
single-worker admission → ONNX CPU inference
        ↓
per-request/per-channel recurrent state; fixed 512-sample frames
        ↓
speech threshold → mono speech/silence or separated-channel co-activity
        ↓
timeline / waveform / segment exports (no raw audio in export)
```

The bundled inference model is hash-verified at first load, with CPU thread bounds and no PyTorch or runtime model downloads. Each recording initializes fresh model state. A process-wide one-worker gate returns a retry response when busy; not distributed capacity enforcement.

## Local start

Python 3.12.

```bash
python -m venv .venv
# Activate the virtual environment for your OS
pip install -r requirements.txt
streamlit run app.py
```

To run the private/local API (do not expose publicly without authentication, abuse controls, TLS, and a proper ingress limit):

```bash
uvicorn voiceworkbench.api:app --host 127.0.0.1 --port 8000
curl -f 'http://127.0.0.1:8000/api/v1/analysis?separated=true' \
  -H 'Content-Type: audio/wav' -H 'X-Recording-Authorized: true' \
  --data-binary @assets/synthetic-separated-demo.wav
```

Raw binary body, not multipart. The authorization header is an explicit recording-use attestation, **not login or API authentication**. Threshold range 0.3–0.85; one worker; streamed body capped at 12 MiB, 15-second body deadline, decoded duration max 60 seconds; JSON contains boundaries and metadata only. Docker: `docker build -t voice-workbench . && docker run --rm -p 127.0.0.1:8501:8501 --memory 512m --cpus 1 voice-workbench`.

## Evaluation — 19 December 2026

The included [measured evaluation artifact](eval/results/librispeech-20261219.json) contains actual predictions and confusion counts on a fixed set of 40 English read-speech utterances from 20 distinct LibriSpeech test-clean readers. Source: [OpenSLR SLR12](https://www.openslr.org/12/), CC BY 4.0, Panayotov et al., *LibriSpeech: An ASR corpus based on public domain audio books*, ICASSP 2015. Subset retrieved through the Hugging Face dataset viewer for [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr), revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`, offsets 0, 125, ... 2375, two rows each. Per-asset IDs and SHA-256 included; original recordings not redistributed in this repository. The separate computer-generated demo is original Flite synthesis of written dialogue.

| Task | Cases | Silero VAD | Energy baseline |
| --- | ---: | ---: | ---: |
| Clip-level speech presence | 200 (80 positive, 120 negative) | 200/200, F1 1.000 | 120/200, F1 0.667 |
| Constructed separated-channel co-activity | 40 (20 overlap, 20 non-overlap) | 40/40, F1 1.000 | 40/40, F1 1.000 |

Presence cases: original utterance, 10 dB synthetic white-noise mixture, digital silence, matched-RMS white noise, matched-RMS 440 Hz tone per utterance. Neural fixed threshold 0.5; energy baseline -35 dBFS; positive if at least 0.2 s detected. Overlap cases pair two distinct readers with controlled placement on isolated channels, scoring coarse clip-level co-activity. No threshold tuning on the subset. **These easy constructed controls, a small nonrepresentative English subset, and coarse clip-level labels do not establish universal accuracy, exact speech boundary accuracy, real mixed-channel overlap performance, emotion, or speaker identity.** Both algorithms passed the controlled overlap cases; neural advantage was measured on noise/tone presence negatives. Upstream model training membership is not known.

Reproduce (evaluation-only, requires FFmpeg; data is not part of deploy):

```bash
python -m eval.fetch_librispeech --output .evaluation-data/librispeech-test
python -m eval.benchmark --data .evaluation-data/librispeech-test --output /tmp/reproduced.json
```

Dataset viewer availability and revision must match; the script rejects revision/checksum mismatches. CI checks the frozen confusion counts and reruns real neural inference on original synthetic speech/silence; it does not re-fetch public speech data. Recreate the original demo using `python -m eval.generate_demo` on FFmpeg with libflite.

Initial local core-only performance: 7.605 s synthetic example cold 0.0949 s, median warm 0.0238 s (4 repeats); 60 s silent stereo 0.186 s; peak core-process RSS 119.1 MiB. Indicative development measurements, not a public load or throughput guarantee.

## Privacy and limitations

- PCM WAV only, one or two channels, 8–48 kHz, ≤60 s and ≤12 MiB; no transcription or arbitrary codec execution.
- No user database, external model calls, permanent audio file writes by application, or user audio/filename logging. Streamlit server media/cache and session lifecycle can retain data temporarily; UI clear is not forensic secure deletion. Do not submit confidential, personal, or customer recordings.
- Microphone requires explicit browser permission. No background listening.
- Separate-channel overlap is activity on two tracks, not diarization. Mixed audio is mono downmix; phase cancellation, noise, accents, crosstalk and model errors can affect results.
- Public Streamlit UI is a free-tier research demo. Local FastAPI is not a public authenticated API; process limits and hosting quotas can change.
- Model output is a speech score, not calibrated confidence.

## Model provenance

Silero VAD 6.2.0 from upstream PyPI wheel `silero_vad-6.2.0-py3-none-any.whl`; MIT license preserved at `models/SILERO_LICENSE`. Upstream https://github.com/snakers4/silero-vad. Bundled `silero_vad_16k_op15.onnx` SHA-256 `7ed98ddbad84ccac4cd0aeb3099049280713df825c610a8ed34543318f1b2c49`. Wheel SHA-256 `8a31f1e58e73cdc20820d842f757e678e0ae1b0ee1cb7b8aa50f20f8fd7f7638`. Independently written NumPy inference wrapper uses the documented model input/output contract.

## Tests and deployment

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
python -m pytest -q
```

GitHub Actions runs real ONNX tests, dependency audit, Docker health and local API inference under 512 MiB, and Playwright desktop/mobile sample, upload, mono and separated-channel analysis, actual download and reset. The public deploy uses only Streamlit UI, repository main, `app.py`, Python 3.12, no secrets. Local API stays private.


## Public deployment acceptance — 19 December 2026

Functional release: `77f96d8bcc5f6717be8249763891a7367a3dda03`; [main CI](https://github.com/Arulpathi/voice-activity-workbench/actions/runs/50469753422) passed four jobs. Live public Streamlit testing used only the repository's generated, non-sensitive 7.60525 s, 16 kHz, two-channel WAV (486,780 bytes).

- Public startup and original sample: passed. Independent-channel result: silence 2.42125 s, Channel A only 1.856 s, Channel B only 2.080 s, overlap 1.248 s (3.232–4.480 s); observed model time 0.05994 s. Timeline, waveform and probabilities rendered.
- Actual CSV (168 bytes) and JSON (851 bytes) downloads: passed. Parsed seven matching segment boundaries and labels; JSON contained model/scope/threshold metadata but no waveform or probability arrays. The exports contained no raw audio.
- WAV upload: consent required and analysis disabled before upload; actual test file accepted. Default mono analysis produced 5.184 s speech and 2.42125 s silence, five segments, observed model time 0.049 s. Switching to independent-channel mode invalidated the previous result; reanalysis reproduced the seven original segments, observed model time 0.072 s.
- Clear workspace returned to the example; reopening upload showed unchecked consent, no file and disabled analysis. Switching to microphone mode did not expose the recorder without consent. Physical microphone capture was not tested. UI reset does not establish secure deletion of temporary server data.

These timings are single observed model runs on one short synthetic recording, not network latency or throughput guarantees. Actual concurrent public load, real-device microphone behavior and real mixed-audio overlap are outside this acceptance. No additional infrastructure or paid inference service was provisioned.
