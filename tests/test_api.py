from pathlib import Path
from fastapi.testclient import TestClient
from voiceworkbench.api import app
from voiceworkbench.audio import MAX_BYTES
from voiceworkbench.service import GATE

CLIENT = TestClient(app)
WAV = (
    Path(__file__).resolve().parents[1] / "assets/synthetic-separated-demo.wav"
).read_bytes()
HEADERS = {"content-type": "audio/wav", "X-Recording-Authorized": "true"}


def test_api_demo_and_downmix():
    assert CLIENT.get("/health").json() == {"status": "ok"}
    response = CLIENT.post(
        "/api/v1/analysis?separated=true", headers=HEADERS, content=WAV
    )
    assert response.status_code == 200
    report = response.json()
    assert report["channels"] == 2
    assert {"Silence", "Channel A", "Channel B", "Overlap"}.issubset(
        {s["label"] for s in report["segments"]}
    )
    assert not {"waveform", "probabilities", "audio"} & report.keys()
    response = CLIENT.post("/api/v1/analysis", headers=HEADERS, content=WAV)
    assert response.status_code == 200
    assert response.json()["channels"] == 1
    assert {s["label"] for s in response.json()["segments"]} <= {"Speech", "Silence"}


def test_api_authorization_formats_and_limits():
    assert CLIENT.post("/api/v1/analysis", content=WAV).status_code == 403
    assert (
        CLIENT.post(
            "/api/v1/analysis", headers={"X-Recording-Authorized": "true"}, content=WAV
        ).status_code
        == 415
    )
    assert (
        CLIENT.post("/api/v1/analysis", headers=HEADERS, content=b"invalid").status_code
        == 422
    )
    assert (
        CLIENT.post(
            "/api/v1/analysis?threshold=nan", headers=HEADERS, content=WAV
        ).status_code
        == 422
    )
    assert (
        CLIENT.post(
            "/api/v1/analysis",
            headers={**HEADERS, "content-length": str(MAX_BYTES + 1)},
            content=b"x",
        ).status_code
        == 413
    )


def test_api_busy_and_recovery():
    assert GATE.acquire(blocking=False)
    try:
        r = CLIENT.post("/api/v1/analysis", headers=HEADERS, content=WAV)
        assert r.status_code == 429
    finally:
        GATE.release()
    assert (
        CLIENT.post("/api/v1/analysis", headers=HEADERS, content=WAV).status_code == 200
    )
