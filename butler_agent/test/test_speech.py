"""Speech end-pointing on fake array audio, transcription request, word error rate (no microphone, no server)."""
import io
from types import SimpleNamespace
import wave

from butler_agent.evaluate import wer
from butler_agent.speech import CHANNELS, RATE, to_16k, Voice
import numpy as np
import pytest


def capture(segments: list[tuple[float, float]], channel: int = 1) -> bytes:
    """Raw S16_LE stereo as arecord gives it: (seconds, dBFS rms) segments of noise on one channel."""
    rng = np.random.default_rng(0)
    parts = [rng.standard_normal(int(s * RATE)) * 10 ** (db / 20) for s, db in segments]
    x = np.zeros((sum(len(p) for p in parts), CHANNELS))
    x[:, channel] = np.concatenate(parts)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()


class FakeProc:
    def __init__(self, data: bytes):
        self.stdout = io.BytesIO(data)

    def terminate(self) -> None:
        pass

    def wait(self) -> None:
        pass


def voice_on(data: bytes, client=None, wait_s: float = 2.0) -> Voice:
    v = Voice(client, wait_s=wait_s)
    v.open_capture = lambda: FakeProc(data)
    return v


def test_record_stops_at_pause() -> None:
    audio, peak = voice_on(capture([(0.5, -60), (1.0, -35), (1.5, -60), (2.0, -35)])).record()
    assert audio is not None and -36 < peak < -34
    assert abs(len(audio) / RATE - (0.3 + 1.0 + 0.2)) < 0.06          # pre-roll + speech + kept pause; no 2nd burst


def test_record_nobody_speaks_and_room_noise_on_other_channel() -> None:
    assert voice_on(capture([(3.0, -60)])).record()[0] is None
    assert voice_on(capture([(0.5, -60), (1.0, -30), (1.5, -60)], channel=0)).record()[0] is None


def test_noise_doesnt_start_or_count_as_speech() -> None:
    blips = [seg for _ in range(6) for seg in ((0.05, -35), (0.45, -60))]      # single loud frames (room noise)
    assert voice_on(capture(blips)).record()[0] is None
    assert voice_on(capture([(0.5, -60), (0.2, -35), (3.0, -60)])).record()[0] is None      # 0.2 s burst: noise
    audio, _ = voice_on(capture([(0.5, -60), (0.2, -35), (1.2, -60), (1.0, -35), (1.5, -60)]), wait_s=5.0).record()
    assert abs(len(audio) / RATE - (0.3 + 1.0 + 0.2)) < 0.06                    # the utterance after the burst


def test_listen_sends_16k_wav_with_prompt(monkeypatch) -> None:
    sent = {}

    def create(**kw):
        sent.update(kw)
        return SimpleNamespace(text=" Put the spoon in the cup. ")

    client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    v = voice_on(capture([(0.2, -60), (1.0, -40), (1.2, -60)]), client)
    v.prompt = "Items: spoon"
    monkeypatch.setattr("builtins.input", lambda _: "")
    heard = v.listen()
    assert heard.text == "Put the spoon in the cup." and abs(heard.speech_s - 1.4) < 0.06
    _, data, mime = sent["file"]
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getframerate(), w.getnchannels(), mime) == (16000, 1, "audio/wav")
    assert sent["prompt"] == "Items: spoon" and sent["language"] == "en"


def test_resample_keeps_speech_band() -> None:
    t = np.arange(RATE) / RATE
    y = to_16k(np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 12000 * t))   # 12 kHz would alias to 4 kHz
    spectrum = np.abs(np.fft.rfft(y[1000:-1000]))
    f = np.fft.rfftfreq(len(y) - 2000, 1 / 16000)
    assert spectrum[np.argmin(abs(f - 4000))] < 0.01 * spectrum[np.argmin(abs(f - 1000))]


def test_wer() -> None:
    assert wer("Put the orange pen in the cup.", "put the orange pen in the cup") == 0.0
    assert wer("Go to the bedroom.", "Go to the bathroom") == 0.25
    assert wer("Make me a coffee.", "") == 1.0


def test_arms_prompt_needs_explicit_answer() -> None:
    pytest.importorskip("rclpy")                                                # voice_session needs ROS
    from butler_agent.voice_session import CHOICES
    assert "" not in CHOICES and CHOICES["y"] == ("succeeded", True) and CHOICES["n"] == ("succeeded", False)


def test_play_retries_while_device_busy(monkeypatch, capsys) -> None:
    runs = []

    def run(cmd, **kw):
        runs.append(cmd)
        busy = len(runs) < 3
        return SimpleNamespace(returncode=1 if busy else 0, stderr=b"aplay: main:834: audio open error: Device or "
                                                                   b"resource busy" if busy else b"")
    monkeypatch.setattr("butler_agent.speech.subprocess.run", run)
    monkeypatch.setattr("butler_agent.speech.time.sleep", lambda _: None)
    v = Voice(None)
    v.play(b"RIFF")
    assert len(runs) == 3 and runs[0][:2] == ["aplay", "-q"] and capsys.readouterr().out == ""

    runs.clear()
    monkeypatch.setattr("butler_agent.speech.subprocess.run",
                        lambda cmd, **kw: runs.append(cmd) or SimpleNamespace(returncode=1, stderr=b"no such device"))
    v.play(b"RIFF")
    assert len(runs) == 1 and "can't play on plughw:Array,0: no such device" in capsys.readouterr().out

