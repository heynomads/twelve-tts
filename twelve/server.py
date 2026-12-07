# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""OpenAI-style speech endpoint, so tools that already speak that API (Open WebUI, SillyTavern, scripts) can use
Twelve. One request renders at a time on the GPU.

POST /v1/audio/speech  {"input": text, "voice": a voice name, "response_format": "wav"|"mp3"|"flac",
                        "seed": optional int, "instructions": optional style text}
GET  /v1/audio/voices  the voices `twelve voices` lists
GET  /health
Bind to 127.0.0.1 (the default) unless you put authentication in front of it.
"""
import os
import tempfile
import threading


def build_app(tts):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response
    from pydantic import BaseModel

    from . import voices

    app = FastAPI(title="Twelve")
    lock = threading.Lock()

    class Speech(BaseModel):
        input: str
        voice: str | None = None
        model: str | None = None
        response_format: str = "wav"
        seed: int | None = None
        instructions: str | None = None
        speed: float | None = None          # accepted for compatibility; this model ignores it

    @app.get("/health")
    def health():
        return {"status": "ok", "model": tts.model_id}

    @app.get("/v1/audio/voices")
    def list_voices():
        return {"voices": [{"name": v.name, "description": v.description, "preview": v.preview_url}
                           for v in voices.all_voices()]}

    @app.post("/v1/audio/speech")
    def speech(req: Speech):
        if not req.input.strip():
            raise HTTPException(400, "input is empty")
        if len(req.input) > 20000:
            raise HTTPException(413, "input over 20,000 characters; split it")
        if req.voice and ("/" in req.voice or "\\" in req.voice):
            raise HTTPException(400, "voice must be a voice name; save clips first with `twelve voices save`")
        fmt = req.response_format.lower()
        if fmt not in ("wav", "mp3", "flac"):
            raise HTTPException(400, "response_format: wav, mp3 or flac")
        try:
            with lock:
                r = tts.speak(req.input, voice=req.voice or None, seed=req.seed, instruction=req.instructions)
        except KeyError as e:
            raise HTTPException(404, str(e))
        with tempfile.TemporaryDirectory() as td:
            path = r.save(os.path.join(td, f"out.{fmt}"))
            data = open(path, "rb").read()
        media = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}[fmt]
        return Response(data, media_type=media, headers={"X-Twelve-Passed": str(r.passed).lower(),
                                                         "X-Twelve-Seed": str(r.seed)})

    return app


def run(a):
    import uvicorn
    from .engine import Twelve
    tts = Twelve(model=a.model, device=a.device, check_words=not a.no_check, whisper=a.whisper,
                 fast_decode=not a.low_memory)
    uvicorn.run(build_app(tts), host=a.host, port=a.port)
