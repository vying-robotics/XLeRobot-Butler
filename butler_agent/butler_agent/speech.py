"""Speech in and out on robot: ReSpeaker XVF3800 array + speech server on workstation (scripts/serve_speech.py).

    in   press Enter, speak: array's channel 1 is recorded until a pause after speech,
         then transcribed by speech server (Whisper), with catalog's words as prompt
    out  text spoken by speech server (Piper), played on speaker at array's 3.5 mm jack

Channel 1, not 0 (runs/mic_check_2026-12-09, barge-in test):
    both are echo-cancelled, but channel 0 gates room out whenever robot plays sound and clips after;
    channel 1 keeps person's voice over robot's own.
Speech detection on 50 ms frames of channel 1 (room -53..-58 dBFS, voice at 1 m ~-45..-35):
    recording starts after onset_s of frames above vad_db (default -47; one noise frame doesn't start it),
    stops after silence_s below it;
    under min_speech_s of sound in all is noise (cough, chair): dropped, listening goes on.
    Nobody speaking within wait_s returns no text.
push_to_talk=False (conversation mode): listening starts without Enter.
TypedVoice: same interface on keyboard and screen, for desk tests without array.
"""
from dataclasses import dataclass
import io
import subprocess
import sys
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


def read_line(prompt: str) -> str:
    """input(), after dropping keys typed ahead: a stray Enter mustn't answer the next prompt."""
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(prompt)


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
                 tts_model: str = "piper", vad_db: float = -47.0, onset_s: float = 0.15, min_speech_s: float = 0.3,
                 silence_s: float = 1.0, wait_s: float = 8.0, max_s: float = 15.0, push_to_talk: bool = True):
        self.client, self.prompt = client, prompt
        self.device, self.channel, self.play_device = device, channel, play_device
        self.stt_model, self.tts_model = stt_model, tts_model
        self.vad_db, self.onset_s, self.min_speech_s = vad_db, onset_s, min_speech_s
        self.silence_s, self.wait_s, self.max_s, self.push_to_talk = silence_s, wait_s, max_s, push_to_talk

    def listen(self, cue: str = "") -> Heard:
        """Wait for Enter (push_to_talk), record one utterance, transcribe it; empty text when nobody spoke."""
        if self.push_to_talk:
            read_line(f"{cue}[Enter, then speak] ")
        elif cue:
            print(cue, end="", flush=True)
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
        onset = max(1, round(self.onset_s * RATE / FRAME))
        frames, peak = [], -120.0
        started, run, loud, quiet = None, 0, 0, 0
        print("listening...", end="", flush=True)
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
                    run = run + 1 if db > self.vad_db else 0
                    if run >= onset:                                  # keep 0.3 s before first loud frame
                        started, loud, quiet = max(len(frames) - onset - 6, 0), run, 0
                        print(" recording...", end="", flush=True)
                    elif len(frames) * FRAME / RATE > self.wait_s:
                        break
                    continue

                loud += db > self.vad_db
                quiet = quiet + 1 if db < self.vad_db - 3 else 0

                if quiet * FRAME / RATE >= self.silence_s or (len(frames) - started) * FRAME / RATE > self.max_s:
                    if loud * FRAME / RATE >= self.min_speech_s:
                        break
                    started, run = None, 0                            # noise, not speech: keep listening
                    print(" (noise)", end="", flush=True)
        finally:
            proc.terminate()
            proc.wait()
            print()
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
        self.play(audio)
        return synth

    def play(self, audio: bytes) -> None:
        """Play a WAV with aplay; retry while device is busy, as open_capture does.

        Other aplay errors are printed, not raised.
        """
        for _ in range(10):
            done = subprocess.run(["aplay", "-q", "-D", self.play_device, "-"], input=audio, capture_output=True,
                                  check=False)
            if done.returncode == 0:
                return
            if b"busy" not in done.stderr.lower():
                break
            time.sleep(0.5)
        print(f"can't play on {self.play_device}: {done.stderr.decode().strip()}")


class TypedVoice:
    """Keyboard in, screen out: same interface as Voice, for desk tests."""

    def listen(self, cue: str = "") -> Heard:
        return Heard(read_line(f"{cue}type> ").strip())

    def say(self, text: str) -> float:
        print(f"robot says: {text}")
        return 0.0
