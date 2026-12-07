# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Route-specific views of the two resident models; never chooses a fallback.

  /ft/v1/audio/speech   the fine-tuned voice ONLY: request voice must equal TWELVE_FT_VOICE and may not
                        carry ref_audio/references (its identity is the pinned reference codes).
  /v1/audio/speech      the base model ONLY: every request must carry its reference inline as a WAV data URI
                        and may not name a registered voice (so a stale fine-tune-style request fails loudly
                        instead of rendering a stranger).
  /v1/audio/coverage    proxied to the word checker (see overlays/checker_proxy.py).

Environment: TWELVE_FT_VOICE [voice_a], TWELVE_FT_PATH [/ck], TWELVE_BASE_PATH [/base],
             TWELVE_MODEL_PORT [18082], TWELVE_GATEWAY_PORT [8000].
"""
import json
import os
import httpx
from fastapi import FastAPI, Request, HTTPException
from starlette.responses import Response, StreamingResponse

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
UPSTREAM = 'http://127.0.0.1:' + os.environ.get('TWELVE_MODEL_PORT', '18082')
FT_VOICE = os.environ.get('TWELVE_FT_VOICE', 'voice_a').casefold()
MODELS = {'base': os.environ.get('TWELVE_BASE_PATH', '/base'), 'ft': os.environ.get('TWELVE_FT_PATH', '/ck')}
STAGES = {'ft_preprocessing', 'tts_engine', 'clone_preprocessing', 'clone_tts_engine', 'vocoder'}


async def ready():
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
            r = await client.get(UPSTREAM + '/health'); r.raise_for_status(); data = r.json()
        if data.get('status') != 'healthy' or not STAGES.issubset(data.get('stages', [])):
            raise ValueError('Invalid dual service')
        return data
    except (httpx.HTTPError, ValueError):
        raise HTTPException(503, 'Dual voice service unavailable') from None


@app.get('/health')
async def health(): return await ready()


@app.get('/v1/models')
async def base_model():
    await ready()
    return {'object': 'list', 'data': [{'id': MODELS['base'], 'root': MODELS['base'], 'object': 'model'}]}


@app.get('/ft/v1/models')
async def ft_model():
    await ready()
    return {'object': 'list', 'data': [{'id': MODELS['ft'], 'root': MODELS['ft'], 'object': 'model'}]}


async def body_bytes(request, limit):
    value = bytearray()
    async for chunk in request.stream():
        value.extend(chunk)
        if len(value) > limit: raise HTTPException(413, 'Request too large')
    return bytes(value)


async def speech(request, role):
    raw = await body_bytes(request, 12 * 1024 * 1024)
    try: body = json.loads(raw)
    except ValueError: raise HTTPException(400, 'Invalid request') from None
    if not isinstance(body, dict): raise HTTPException(400, 'Invalid request')
    if role == 'ft':
        if str(body.get('voice', '')).casefold() != FT_VOICE or body.get('ref_audio') or body.get('references'):
            raise HTTPException(400, 'The fine-tuned route requires its pinned voice identity')
    elif (body.get('voice') or not str(body.get('ref_audio', '')).startswith('data:audio/wav;base64,')
          or body.get('references')):
        raise HTTPException(400, 'Base voices require an inline WAV reference')
    client = httpx.AsyncClient(trust_env=False, follow_redirects=False,
                               timeout=httpx.Timeout(240, connect=5))
    try:
        response = await client.send(client.build_request('POST', UPSTREAM + '/v1/audio/speech', content=raw,
                                     headers={'Content-Type': 'application/json'}), stream=True)
    except httpx.HTTPError:
        await client.aclose(); raise HTTPException(503, 'Voice engine unavailable') from None
    if response.status_code != 200:
        await response.aclose(); await client.aclose()
        raise HTTPException(response.status_code if 400 <= response.status_code < 600 else 502, 'Voice request failed')
    headers = {k: v for k, v in response.headers.items() if k.lower() in
               {'x-sample-rate', 'x-channels', 'x-bit-depth', 'content-type'}}

    async def chunks():
        try:
            async for chunk in response.aiter_bytes(): yield chunk
        finally:
            await response.aclose(); await client.aclose()
    return StreamingResponse(chunks(), headers=headers)


@app.post('/v1/audio/speech')
async def base_speech(request: Request): return await speech(request, 'base')


@app.post('/ft/v1/audio/speech')
async def ft_speech(request: Request): return await speech(request, 'ft')


@app.api_route('/v1/audio/coverage', methods=['GET', 'POST'])
async def coverage(request: Request):
    raw = await body_bytes(request, 97 * 1024 * 1024)
    try:
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=260) as client:
            r = await client.request(request.method, UPSTREAM + '/v1/audio/coverage', content=raw,
                                     headers={'Content-Type': 'application/json'})
        return Response(r.content, status_code=r.status_code, media_type='application/json')
    except httpx.HTTPError: raise HTTPException(503, 'Speech verification unavailable') from None


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=int(os.environ.get('TWELVE_GATEWAY_PORT', '8000')), access_log=False)
