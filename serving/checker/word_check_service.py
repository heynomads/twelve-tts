# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses faster-whisper (MIT) with a Whisper small.en CTranslate2 model (MIT); see NOTICE.
# Run: MOSS_CHECKER_MODEL=<path to faster-whisper small.en int8 model dir> uvicorn word_check_service:app --host <bind> --port 8001 --workers 1
# Threads: MOSS_CHECKER_THREADS (default 3) with OMP_NUM_THREADS=3. On 184.6 s of audio, 3 threads took 33.1 s against
# 48.3 s at 6 and 61.6 s at 10, with the same words and timestamps (docs/SERVING.md section 6).
"""Warm CPU word checker beside the MOSS engine; no extra GPU service.

POST /check {"audio_b64": <wav|flac|mp3 bytes, base64>, "text": <script>, "leadin": <optional warm-up words>,
             "verify": <bool: beam 5 instead of 1>, "timestamps": <bool>, "language": "en"}
-> {"recall", "n_ref", "n_hyp", "missing_words", "missing" (runs of >= 3 missing words), "leadin_ok",
    "leadin_end_s", "first_word_start_s", "wall_seconds", ["words": per-word timestamps]}
Recall = word-sequence match (difflib) after normalisation. leadin_ok = >= 60 % of the warm-up words heard
in order AND at least one script word after them; cut the warm-up between leadin_end_s and first_word_start_s.
English only as shipped: norm() keeps ASCII letters, so umlauts and accents break matching (docs/QUALITY_GATES.md,
multilingual pitfalls). Recall does not count insertions; check the ending and the insertion count separately.
"""
import base64
import difflib
import io
import os
import re
import time
from contextlib import asynccontextmanager
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from faster_whisper import WhisperModel
from starlette.concurrency import run_in_threadpool

MODEL = None
SLOTS = BoundedSemaphore(2)
MAX_BYTES = 72 * 1024 * 1024

def norm(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace('’', "'").replace('‘', "'"))

@asynccontextmanager
async def lifespan(app):
    global MODEL
    MODEL = WhisperModel(os.environ['MOSS_CHECKER_MODEL'], device='cpu',
                         compute_type='int8', cpu_threads=int(os.environ.get('MOSS_CHECKER_THREADS', '3')),
                         num_workers=2)
    yield

app = FastAPI(lifespan=lifespan)

@app.get('/health')
def health():
    return {'status': 'healthy' if MODEL is not None else 'loading', 'version': 2, 'device': 'cpu'}

def check(body):
    started = time.monotonic()
    try:
        raw = base64.b64decode(body['audio_b64'], validate=True)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, 'Invalid audio') from e
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, 'Audio too large')
    if body.get('language', 'en') not in ('en', 'ENG', 'English'):
        raise HTTPException(400, 'This checker supports English MOSS voices')
    if not SLOTS.acquire(timeout=20):
        raise HTTPException(503, 'Checker busy')
    try:
        beam = 5 if body.get('verify') else 1
        segments, info = MODEL.transcribe(io.BytesIO(raw), language='en', beam_size=beam,
                                         vad_filter=False, word_timestamps=True)
        if info.duration > 600:
            raise HTTPException(413, 'Audio exceeds ten minutes')
        segments = list(segments)
    finally:
        SLOTS.release()
    words = [{'word': t, 'start': float(w.start), 'end': float(w.end)}
             for s in segments for w in (s.words or []) for t in norm(w.word)]
    ref, hyp = norm(body.get('text', '')), [w['word'] for w in words]
    matcher = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    matched = sum(b.size for b in matcher.get_matching_blocks())
    lead = norm(body.get('leadin', ''))
    n = len(lead)
    lead_hits = sum(b.size for b in difflib.SequenceMatcher(a=lead, b=hyp[:n], autojunk=False).get_matching_blocks())
    result = {'recall': round(matched/max(1, len(ref)), 4), 'n_ref': len(ref), 'n_hyp': len(hyp),
              'missing_words': len(ref)-matched,
              'missing': [' '.join(ref[a:b]) for op,a,b,c,d in matcher.get_opcodes() if op in ('replace','delete') and b-a >= 3][:6],
              'leadin_ok': (len(hyp)>n and lead_hits >= max(1, (n*3+4)//5)) if n else None,
              'leadin_end_s': words[n-1]['end'] if n and len(words)>=n else None,
              'first_word_start_s': words[n]['start'] if n and len(words)>n else None,
              'wall_seconds': time.monotonic()-started}
    if body.get('timestamps'):
        result['words'] = words
    return result

@app.post('/check')
async def endpoint(request: Request):
    if int(request.headers.get('content-length', '0')) > MAX_BYTES*4//3 + 100000:
        raise HTTPException(413, 'Request too large')
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > MAX_BYTES*4//3 + 100000:
            raise HTTPException(413, 'Request too large')
    import json
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeError) as e:
        raise HTTPException(400, 'Invalid JSON') from e
    if not isinstance(body, dict):
        raise HTTPException(400, 'Expected a JSON object')
    return await run_in_threadpool(check, body)
