"""Speech in and out on robot: ReSpeaker XVF3800 array + speech server on workstation (scripts/serve_speech.py).

    in   press Enter, speak: array's channel 1 is recorded until a pause after speech,
         then transcribed by speech server (Whisper), with catalog's words as prompt
    out  text spoken by speech server (Piper), played on speaker at array's 3.5 mm jack

Channel 1, not 0 (runs/mic_check_2026-12-09, barge-in test):
    both are echo-cancelled, but channel 0 gates room out whenever robot plays sound and clips after;
    channel 1 keeps person's voice over robot's own.
End of speech: 50 ms frames, louder than vad_db (default -50 dBFS: room ~-58, voice at 1 m ~-45..-35 on channel 1),
    stop after silence_s quiet once speech started; nobody speaking within wait_s returns no text.
TypedVoice: same interface on keyboard and screen, for desk tests without array.
"""
from dataclasses import dataclass
import io
import subprocess
import time
import wave

import numpy as np

RATE, CHANNELS, FRAME = 48000, 2, 2400                  # array's USB capture format; 50 ms frames


@dataclass
class Heard:
    text: str
    speech_s: float = 0.0       # recorded utterance length
    stt_s: float = 0.0          # transcription round trip
    peak_db: float = -120.0     # loudest frame, dBFS


def to_16k(x: np.ndarray) -> np.ndarray:
    """48 kHz to 16 kHz: windowed-sinc low-pass at 7.5 kHz, then every third sample."""
    n = np.arange(-64, 65)
    h = np.sinc(2 * 7500 / RATE * n) * np.hamming(len(n))
    return np.convolve(x, h / h.sum(), "same")[::3].astype(np.float32)


def wav_bytes(x: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class Voice:
    def __init__(self, client, prompt: str = "", device: str = "hw:Array,0", channel: int = 1,
                 play_device: str = "plughw:Array,0", stt_model: str = "whisper-large-v3-turbo",
                 tts_model: str = "piper", vad_db: float = -50.0, silence_s: float = 1.0, wait_s: float = 8.0,
                 max_s: float = 15.0):
        self.client, self.prompt = client, prompt
        self.device, self.channel, self.play_device = device, channel, play_device
        self.stt_model, self.tts_model = stt_model, tts_model
        self.vad_db, self.silence_s, self.wait_s, self.max_s = vad_db, silence_s, wait_s, max_s

    def listen(self, cue: str = "") -> Heard:
        """Wait for Enter, record one utterance, transcribe it; empty text when nobody spoke."""
        input(f"{cue}[Enter, then speak] ")
        audio, peak = self.record()
        if audio is None:
            print("(heard nothing)")
            return Heard("", peak_db=peak)
        start = time.monotonic()
        x = to_16k(audio)
        x *= 10 ** (-3 / 20) / max(np.abs(x).max(), 1e-6)        # peak to -3 dBFS: channel 1 runs quiet
        wav = ("speech.wav", wav_bytes(x, 16000), "audio/wav")
        r = self.client.audio.transcriptions.create(model=self.stt_model, file=wav, language="en", prompt=self.prompt)
        heard = Heard(r.text.strip(), len(audio) / RATE, time.monotonic() - start, peak)
        print(f"heard: {heard.text!r} ({heard.speech_s:.1f} s, transcribed in {heard.stt_s:.1f} s)")
        return heard

    def record(self) -> tuple[np.ndarray | None, float]:
        """One utterance from array channel: (48 kHz samples incl. 0.3 s before speech, peak dBFS) or (None, peak)."""
        proc = self.open_capture()
        frames, started, quiet, peak = [], None, 0, -120.0
        try:
            while True:
                buf = proc.stdout.read(FRAME * CHANNELS * 2)
                if len(buf) < FRAME * CHANNELS * 2:
                    break
                x = np.frombuffer(buf, np.int16).reshape(-1, CHANNELS)[:, self.channel].astype(np.float32) / 32768
                frames.append(x)
                db = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
                peak = max(peak, db)
                
                if started is None:
                    if db > self.vad_db:
                        started = max(len(frames) - 7, 0)             # keep 0.3 s before the first loud frame
                    elif len(frames) * FRAME / RATE > self.wait_s:
                        return None, peak
                else:
                    quiet = quiet + 1 if db < self.vad_db - 3 else 0
                    if quiet * FRAME / RATE >= self.silence_s or len(frames) * FRAME / RATE > self.max_s:
                        break
        finally:
            proc.terminate()
            proc.wait()
        if started is None:
            return None, peak
        return np.concatenate(frames[started:len(frames) - max(quiet - 4, 0)]), peak   # keep 0.2 s of the pause

    def open_capture(self) -> subprocess.Popen:
        """Start arecord; retry while device is busy (an ssh login's PipeWire probes cards for a moment)."""
        for _ in range(10):
            proc = subprocess.Popen(["arecord", "-q", "-D", self.device, "-c", str(CHANNELS), "-r", str(RATE),
                                     "-f", "S16_LE", "-t", "raw"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            time.sleep(0.1)
            if proc.poll() is None:
                return proc
            time.sleep(0.4)
        raise RuntimeError(f"can't record from {self.device}: {proc.stderr.read().decode().strip()}")

    def say(self, text: str) -> float:
        """Speak text on robot's speaker (blocks until played); returns synthesis round trip in seconds."""
        print(f"robot says: {text}")
        if not text:
            return 0.0
        start = time.monotonic()
        audio = self.client.audio.speech.create(model=self.tts_model, voice="lessac", input=text,
                                                response_format="wav").content
        synth = time.monotonic() - start
        subprocess.run(["aplay", "-q", "-D", self.play_device, "-"], input=audio, check=False)
        return synth


class TypedVoice:
    """Keyboard in, screen out: same interface as Voice, for desk tests."""

    def listen(self, cue: str = "") -> Heard:
        return Heard(input(f"{cue}type> ").strip())

    def say(self, text: str) -> float:
        print(f"robot says: {text}")
        return 0.0
