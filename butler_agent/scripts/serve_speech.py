#!/usr/bin/env python3
"""Speech server on workstation: Whisper transcription and Piper voice behind OpenAI-compatible audio routes.

    ~/anaconda3/envs/agent/bin/python butler_agent/scripts/serve_speech.py      # http://127.0.0.1:8001/v1
    SPEECH_HOST=0.0.0.0 ... serve_speech.py                                      # reachable from Jetson

Routes, as OpenAI's, so robot (speech.py) uses same client as for planner:
    POST /v1/audio/transcriptions   multipart WAV file (+ language, prompt) -> {"text": ...}
                                    faster-whisper large-v3-turbo
    POST /v1/audio/speech           {"input": ...} -> WAV, 22.05 kHz mono; Piper voice en_US-lessac-medium
Both on CPU:
    faster-whisper's CUDA build wants CUDA 12 libraries (env has 13), and planner keeps half the 5090.
    Seconds of speech transcribe in ~1 s (int8, 8 threads); Piper speaks ~50x faster than real time.
Robot sends end-pointed speech (push-to-talk, recording stops at a pause), so no VAD here:
    Whisper's own VAD trimmed soft starts.
Env: conda env "agent" (faster-whisper 1.2, piper-tts 1.9, fastapi). Voice:
    python -m piper.download_voices en_US-lessac-medium --download-dir ~/.local/share/piper
"""
import argparse
from dataclasses import dataclass
import io
import os
from pathlib import Path
import time
from typing import Annotated
import wave

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import Response
from faster_whisper import WhisperModel
import numpy as np
from piper_tts import PiperVoice
from pydantic import BaseModel, Field
import uvicorn

STT_MODEL, TTS_MODEL = "whisper-large-v3-turbo", "piper"


class SpeechRequest(BaseModel):
    text: str = Field(alias="input")                    # OpenAI's field name; "input" would shadow the builtin
    model: str = TTS_MODEL
    voice: str = ""
    response_format: str = "wav"


def read_wav(data: bytes) -> np.ndarray:
    """16-bit PCM WAV bytes -> first channel as float32 at 16 kHz (linear resampling if another rate)."""
    with wave.open(io.BytesIO(data)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, channels)[:, 0]
    x = x.astype(np.float32) / 32768
    if rate != 16000:
        t = np.arange(int(len(x) * 16000 / rate)) * rate / 16000
        x = np.interp(t, np.arange(len(x)), x).astype(np.float32)
    return x


# Whisper's own rule for "this stretch has no speech" (its no_speech_threshold / logprob_threshold),
#   plus its repetition check: room noise made it write words nobody said
NO_SPEECH_PROB, LOW_LOGPROB, MAX_COMPRESSION = 0.6, -1.0, 2.4


@dataclass
class Heard:
    """One transcribed stretch with Whisper's own confidence values."""

    text: str
    no_speech_prob: float
    avg_logprob: float
    compression_ratio: float

    def made_up(self) -> bool:
        """Probably not speech: no-speech likely and low confidence, or repetitive text."""
        return ((self.no_speech_prob > NO_SPEECH_PROB and self.avg_logprob < LOW_LOGPROB)
                or self.compression_ratio > MAX_COMPRESSION)


def keep_speech(segments: list[Heard]) -> str:
    """Text of the stretches that are probably speech."""
    return " ".join(h.text.strip() for h in segments if not h.made_up()).strip()


def make_app(whisper: WhisperModel, voice: PiperVoice, vad: bool = False) -> FastAPI:
    app = FastAPI(title="butler speech")

    @app.get("/v1/models")
    def models() -> dict:
        return {"object": "list", "data": [{"id": STT_MODEL, "object": "model"}, {"id": TTS_MODEL, "object": "model"}]}

    @app.post("/v1/audio/transcriptions")
    def transcriptions(file: Annotated[UploadFile, File()], model: Annotated[str, Form()] = STT_MODEL,
                       language: Annotated[str, Form()] = "en", prompt: Annotated[str, Form()] = "") -> dict:
        audio = read_wav(file.file.read())
        start = time.monotonic()
        segments, _ = whisper.transcribe(audio, language=language or None, beam_size=5, vad_filter=vad,
                                         condition_on_previous_text=False, initial_prompt=prompt or None)
        heard = [Heard(s.text, s.no_speech_prob, s.avg_logprob, s.compression_ratio) for s in segments]
        text = keep_speech(heard)
        print(f"heard {len(audio) / 16000:.1f} s in {time.monotonic() - start:.2f} s: {text!r}", flush=True)

        for h in heard:   # Whisper's confidence per stretch, tune to thresholds for specific environment
            print(f"    {'DROPPED ' if h.made_up() else ''}{h.text.strip()!r}: no_speech {h.no_speech_prob:.2f}, "
                  f"logprob {h.avg_logprob:.2f}, compression {h.compression_ratio:.2f}", flush=True)
        return {"text": text, "duration": round(len(audio) / 16000, 2)}

    @app.post("/v1/audio/speech")
    def speech(req: SpeechRequest) -> Response:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            voice.synthesize_wav(req.text, w)
        return Response(buf.getvalue(), media_type="audio/wav")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default=os.environ.get("SPEECH_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SPEECH_PORT", "8001")))
    parser.add_argument("--whisper", default="large-v3-turbo", help="faster-whisper model name or path")
    parser.add_argument("--voice", default=str(Path.home() / ".local/share/piper/en_US-lessac-medium.onnx"))
    parser.add_argument("--threads", type=int, default=8, help="CPU threads for Whisper")
    parser.add_argument("--vad", action="store_true", help="Whisper's voice activity filter (Silero) before "
                        "transcribing; off by default (can clip short commands)")
    args = parser.parse_args()

    whisper = WhisperModel(args.whisper, device="cpu", compute_type="int8", cpu_threads=args.threads)
    voice = PiperVoice.load(args.voice)
    uvicorn.run(make_app(whisper, voice, vad=args.vad), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
