"""Voice Activity Workbench, an independent CPU audio ML application."""

import csv
from io import StringIO
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from voiceworkbench.audio import MAX_BYTES, RATE, decode_wav
from voiceworkbench.detection import FRAME
from voiceworkbench.service import BusyError, export, run_analysis

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "assets" / "synthetic-separated-demo.wav"

st.set_page_config(page_title="Voice Activity Workbench", page_icon="🎧", layout="wide")


def invalidate():
    st.session_state.pop("analysis", None)


def clear_inputs():
    invalidate()
    st.session_state["consent"] = False
    st.session_state["upload_generation"] = (
        st.session_state.get("upload_generation", 0) + 1
    )
    st.session_state["separated"] = False


def clear():
    clear_inputs()
    st.session_state["source"] = "Try an example"


st.title("Voice Activity Workbench")
st.caption("CPU AUDIO INTELLIGENCE · SPEECH ACTIVITY & SEPARATED-CHANNEL OVERLAP")
st.write(
    "Find speech, pauses and simultaneous activity in your audio. Listen, inspect the timeline and export timestamped segments."
)

with st.sidebar:
    st.header("Workspace")
    st.write("No account or external AI key required.")
    source = st.radio(
        "Audio source",
        ["Try an example", "Analyze a WAV file", "Record microphone"],
        key="source",
        on_change=clear_inputs,
    )
    threshold = st.slider(
        "Speech decision threshold",
        0.30,
        0.85,
        0.50,
        0.05,
        on_change=invalidate,
        help="Higher thresholds reduce detections; lower thresholds may capture more speech and false positives.",
    )
    st.button("Clear workspace", on_click=clear, width="stretch", key="reset")
    st.divider()
    st.caption("Model: Silero VAD 6.2.0 · ONNX Runtime · 32 ms frames")
    st.caption(
        "One shared inference worker; 60 s / 12 MiB per recording. No external model API."
    )
    st.markdown(
        "[Source and evaluation](https://github.com/Arulpathi/voice-activity-workbench)"
    )

with st.expander("How it works", expanded=False):
    st.markdown(
        "1. Choose the original generated example, a PCM WAV file, or a short microphone recording.\n"
        "2. Analyze speech activity using the model's frame probabilities.\n"
        "3. Review the timeline and download segments.\n\n"
        "**Overlap is only available for independently captured channels.** Mixed stereo and microphone recordings are analyzed as mono. "
        "The model does not identify speakers, transcribe words, or infer emotion."
    )

with st.container(border=True):
    st.subheader("Audio input")
    data = None
    separated = False
    if source == "Try an example":
        st.caption(
            "Original computer-generated conversation with independent tracks. No employer or personal recordings."
        )
        data = DEMO.read_bytes()
        separated = True
    else:
        st.warning(
            "Only use non-sensitive, authorized audio. Files and microphone recordings are processed on this hosting server, not secure private storage."
        )
        consent = st.checkbox(
            "I am authorized to use this non-sensitive recording.",
            key="consent",
            on_change=invalidate,
        )
        if consent:
            generation = st.session_state.get("upload_generation", 0)
            if source == "Analyze a WAV file":
                f = st.file_uploader(
                    "16-bit PCM WAV · mono or stereo · 60 seconds / 12 MiB",
                    type=["wav"],
                    key=f"upload_{generation}",
                    on_change=invalidate,
                )
                separated = st.checkbox(
                    "One independently captured speech source per stereo channel",
                    key="separated",
                    on_change=invalidate,
                    help="Use only for genuinely separate input tracks; ordinary stereo is not diarization.",
                )
            else:
                f = st.audio_input(
                    "Record up to 60 seconds of your own non-sensitive speech",
                    sample_rate=16000,
                    key=f"mic_{generation}",
                    on_change=invalidate,
                )
                st.caption(
                    "Microphone mode analyzes speech/silence, not overlapping speakers. Network and browser permissions apply."
                )
            if f is not None:
                if f.size > MAX_BYTES:
                    st.error("WAV file exceeds the 12 MiB limit.")
                else:
                    data = f.getvalue()
    if data is not None:
        try:
            recording = decode_wav(data)
        except ValueError as exc:
            st.error(str(exc))
            data = None
        else:
            st.audio(data, format="audio/wav")
            st.caption(
                f"{recording.seconds:.2f} s · {recording.original_rate:,} Hz input · {recording.channels} channel(s)"
            )
    if st.button(
        "Analyze audio",
        type="primary",
        width="stretch",
        key="analyze",
        disabled=data is None,
    ):
        invalidate()
        try:
            with st.spinner("Analyzing speech activity…"):
                st.session_state["analysis"] = run_analysis(
                    data, separated=separated, threshold=threshold
                )
        except (ValueError, BusyError) as exc:
            st.error(str(exc))
        except (RuntimeError, OSError):
            st.error("The speech model is temporarily unavailable.")

result = st.session_state.get("analysis")
if result:
    segments = result["segments"]
    totals = {}
    for segment in segments:
        label = segment["label"]
        totals[label] = totals.get(label, 0.0) + segment["end_s"] - segment["start_s"]
    st.subheader("Activity overview")
    labels = (
        ["Silence", "Speech"]
        if result["channels"] == 1
        else ["Silence", "Channel A", "Channel B", "Overlap"]
    )
    stats = st.columns(len(labels))
    for col, label in zip(stats, labels):
        col.metric(label, f"{totals.get(label, 0):.2f} s")
    st.caption(
        f"{result['duration']:.2f} s analyzed · {result['elapsed_seconds']:.3f} s measured model time · {result['scope']}"
    )
    overview, signals, report = st.tabs(
        ["Activity timeline", "Signal detail", "Export segments"]
    )
    columns = ["Channel A"] if result["channels"] == 1 else ["Channel A", "Channel B"]
    seg_df = pd.DataFrame(segments)
    with overview:
        st.markdown("**Detected speech activity**")
        colors = {
            "Silence": "#94a3b8",
            "Speech": "#0d9488",
            "Channel A": "#2563eb",
            "Channel B": "#0d9488",
            "Overlap": "#d97706",
        }
        chart = (
            alt.Chart(seg_df)
            .mark_bar(size=35)
            .encode(
                x=alt.X(
                    "start_s:Q",
                    title="Seconds",
                    scale=alt.Scale(domain=[0, result["duration"]]),
                ),
                x2="end_s:Q",
                color=alt.Color(
                    "label:N",
                    title="Activity",
                    scale=alt.Scale(domain=labels, range=[colors[x] for x in labels]),
                ),
                tooltip=[
                    alt.Tooltip("label:N"),
                    alt.Tooltip("start_s:Q", format=".3f"),
                    alt.Tooltip("end_s:Q", format=".3f"),
                ],
            )
            .properties(height=90)
        )
        st.altair_chart(chart, width="stretch")
        st.dataframe(seg_df, hide_index=True, width="stretch")
    with signals:
        st.markdown("**Downsampled waveform**")
        waveform = pd.DataFrame(result["waveform"].T, columns=columns)
        waveform.index = np.linspace(
            0, result["duration"], len(waveform), endpoint=False
        )
        waveform.index.name = "Time (seconds)"
        st.line_chart(waveform, x_label="Time (seconds)", y_label="Amplitude")
        st.markdown("**Neural speech probabilities**")
        frame = pd.DataFrame(result["probabilities"], columns=columns)
        frame.index = np.arange(len(frame)) * FRAME / RATE
        frame.index.name = "Time (seconds)"
        st.line_chart(frame, y_label="Model score", x_label="Time (seconds)")
        st.caption(
            "Scores are model outputs, not calibrated confidence or speaker identity."
        )
    with report:
        payload = export(result)
        csv_out = StringIO()
        writer = csv.DictWriter(csv_out, fieldnames=["start_s", "end_s", "label"])
        writer.writeheader()
        writer.writerows(segments)
        a, b = st.columns(2)
        a.download_button(
            "Download segments CSV",
            csv_out.getvalue(),
            "voice-segments.csv",
            "text/csv",
            width="stretch",
        )
        b.download_button(
            "Download analysis JSON",
            json.dumps(payload, indent=2),
            "voice-analysis.json",
            "application/json",
            width="stretch",
        )
        st.caption(
            "Exports include segment boundaries and model metadata, not raw audio or waveforms."
        )
else:
    st.info(
        "Choose audio and select Analyze audio. The example works without a microphone or upload."
    )

st.caption(
    "This is a portfolio research demo, not a production-grade diarization or surveillance system. Clear the workspace after use. In-memory server session/media data may persist until cleanup; no secure-deletion promise. No database stores audio."
)
