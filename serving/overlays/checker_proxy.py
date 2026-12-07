# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Expose the private word checker (serving/checker/word_check_service.py) through the engine's own API
as /v1/audio/coverage (GET -> checker /health, POST -> checker /check).

Environment: TWELVE_CHECKER_URL, e.g. http://<docker-bridge-gateway>:8001 (the checker runs on the host;
the engine container reaches it over the Docker bridge). Required.
"""
import os
import httpx
from fastapi import Request, HTTPException
from starlette.responses import Response


def install():
    from sglang_omni.serve import openai_api
    original = openai_api.create_app
    checker = os.environ['TWELVE_CHECKER_URL'].rstrip('/')

    def create_app(*args, **kwargs):
        app = original(*args, **kwargs)

        @app.api_route('/v1/audio/coverage', methods=['GET', 'POST'])
        async def coverage(request: Request):
            limit = 97 * 1024 * 1024
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > limit:
                    raise HTTPException(413, 'Audio too large')
            path = '/health' if request.method == 'GET' else '/check'
            try:
                # The client scales its read budget up to 240 s with take length. A fixed 70 s proxy
                # timeout cut those checks off and could leave an abandoned recognition job running.
                timeout = 5 if request.method == 'GET' else 260
                async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=2),
                                             trust_env=False, follow_redirects=False) as client:
                    result = await client.request(request.method, checker + path, content=bytes(body),
                                                  headers={'Content-Type': 'application/json'})
                if len(result.content) > 2_000_000:
                    raise HTTPException(503, 'Checker response too large')
                return Response(result.content, status_code=result.status_code,
                                media_type='application/json')
            except httpx.HTTPError:
                raise HTTPException(503, 'Word checker unavailable') from None

        return app

    openai_api.create_app = create_app
