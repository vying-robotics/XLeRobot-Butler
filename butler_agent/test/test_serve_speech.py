"""Speech server's filter for text Whisper made up from noise (scripts/serve_speech.py)."""
import importlib.util
from pathlib import Path

import pytest


def load_server():
    """Import scripts/serve_speech.py; skip where its dependencies (conda env agent) aren't installed."""
    for module in ("faster_whisper", "piper", "fastapi"):
        pytest.importorskip(module)
    spec = importlib.util.spec_from_file_location(
        "serve_speech", Path(__file__).resolve().parents[1] / "scripts" / "serve_speech.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    return server


def test_noise_dropped_speech_kept():
    """Whisper's own rule: no-speech likely and low confidence, or repetitive text, is dropped."""
    server = load_server()
    heard = server.Heard
    spoken = heard(" Lift the tray.", no_speech_prob=0.02, avg_logprob=-0.25, compression_ratio=0.9)
    noise = heard(" Places in the room.", no_speech_prob=0.85, avg_logprob=-1.3, compression_ratio=1.0)
    looped = heard(" thank you thank you thank you thank you", no_speech_prob=0.1, avg_logprob=-0.4,
                   compression_ratio=3.1)
    quiet_but_sure = heard(" Go to the dock.", no_speech_prob=0.7, avg_logprob=-0.3, compression_ratio=1.0)
    assert server.keep_speech([spoken]) == "Lift the tray."
    assert server.keep_speech([noise]) == ""
    assert server.keep_speech([looped]) == ""
    assert server.keep_speech([quiet_but_sure]) == "Go to the dock."          # confident: kept
    assert server.keep_speech([spoken, noise]) == "Lift the tray."
