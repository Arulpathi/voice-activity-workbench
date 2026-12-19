from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_demo_ui_and_reset():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=20
    ).run()
    assert not app.exception
    assert app.title[0].value == "Voice Activity Workbench"
    app.button(key="analyze").click().run()
    assert not app.exception
    assert app.session_state["analysis"]["channels"] == 2
    assert len(app.metric) == 4
    app.button(key="reset").click().run()
    assert not app.exception
    assert len(app.metric) == 0


def test_upload_requires_consent():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=20
    ).run()
    app.radio(key="source").set_value("Analyze a WAV file").run()
    assert not app.exception
    assert len(app.get("file_uploader")) == 0
    app.checkbox(key="consent").check().run()
    assert not app.exception
    assert len(app.get("file_uploader")) == 1


def test_microphone_is_consent_gated():
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=20
    ).run()
    app.radio(key="source").set_value("Record microphone").run()
    assert not app.exception
    assert len(app.get("audio_input")) == 0
    app.checkbox(key="consent").check().run()
    assert not app.exception
    assert len(app.get("audio_input")) == 1
    app.radio(key="source").set_value("Analyze a WAV file").run()
    assert not app.checkbox(key="consent").value
    assert len(app.get("file_uploader")) == 0
