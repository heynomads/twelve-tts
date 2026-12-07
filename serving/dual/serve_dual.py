# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Supervise the qualified dual-model service (fine-tune + base) and its loopback gateway.

Boot sequence, all fail-closed:
  1. verify every file listed in <root>/manifest.json by SHA-256 (refuse to start on any change);
  2. run the pinned `docker run` command stored in <root>/launch.json (SGLang-Omni + overlays);
  3. wait for /health, register the fine-tuned voice's name (its conditioning comes from pinned
     reference codes, see overlays/shared_pipeline.py; the upload only creates the name);
  4. render <root>/warmup-request.json twice; the SECOND render must match manifest.warm_control_sha256
     byte for byte, which proves the fine-tuned voice sounds exactly as qualified;
  5. start the gateway inside the container and wait for its /health.

Usage: python3 serve_dual.py <serving_root>
Environment (defaults in brackets):
  TWELVE_CONTAINER     container name, must match launch.json             [twelve-dual]
  TWELVE_MODEL_PORT    SGLang-Omni port inside the host network            [18082]
  TWELVE_GATEWAY_PORT  gateway port                                        [8000]
  TWELVE_FT_VOICE      registered name of the fine-tuned voice             [voice_a]
  TWELVE_FT_VOICE_REF  reference WAV path INSIDE the container (name only) [/research/refs/voice_a_reference.wav]
  TWELVE_CONTAINER_PY  python inside the container                         [/opt/sglang/bin/python]
"""
import hashlib, json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(sys.argv[1]).resolve()
NAME = os.environ.get('TWELVE_CONTAINER', 'twelve-dual')
MODEL_PORT = int(os.environ.get('TWELVE_MODEL_PORT', '18082'))
GATEWAY_PORT = int(os.environ.get('TWELVE_GATEWAY_PORT', '8000'))
VOICE = os.environ.get('TWELVE_FT_VOICE', 'voice_a')
VOICE_REF = os.environ.get('TWELVE_FT_VOICE_REF', '/research/refs/voice_a_reference.wav')
CPY = os.environ.get('TWELVE_CONTAINER_PY', '/opt/sglang/bin/python')
LOOPBACK = '127.0.0.1'
stopping = False


def stop(*_):
    global stopping
    stopping = True


signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)


def health(port):
    return json.load(urllib.request.urlopen(f'http://{LOOPBACK}:{port}/health', timeout=5))


def docker(args, **kwargs):
    return subprocess.run(['sudo', '-n', 'docker'] + args, check=True, capture_output=True, **kwargs)


manifest = json.loads((ROOT / 'manifest.json').read_text())
for name, digest in manifest['hashes'].items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, 'Qualified serving file changed'
command = json.loads((ROOT / 'launch.json').read_text())
assert command[:4] == ['sudo', '-n', 'docker', 'run']
proc = None; gateway = None
try:
    proc = subprocess.Popen(command)
    end = time.monotonic() + 900
    while True:
        if stopping or proc.poll() is not None: raise RuntimeError('Model service stopped during startup')
        try:
            h = health(MODEL_PORT)
            if h.get('status') == 'healthy': break
        except Exception: pass
        if time.monotonic() > end: raise RuntimeError('Model startup deadline')
        time.sleep(2)
    registration = (
        "import requests;f=open(%r,'rb');"
        "r=requests.post('http://%s:%d/v1/audio/voices',data={'name':%r,'consent':'true'},"
        "files={'audio_sample':('reference.wav',f,'audio/wav')},timeout=30);r.raise_for_status()"
        % (VOICE_REF, LOOPBACK, MODEL_PORT, VOICE))
    docker(['exec', NAME, CPY, '-I', '-c', registration], timeout=45)
    control = json.loads((ROOT / 'warmup-request.json').read_text())
    for index in range(2):
        req = urllib.request.Request(f'http://{LOOPBACK}:{MODEL_PORT}/v1/audio/speech', data=json.dumps(control).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=90) as response:
            data = response.read(2_000_000)
        if index == 1:
            # The first render warms the prefill path; only the second is comparable byte for byte.
            assert hashlib.sha256(data).hexdigest() == manifest['warm_control_sha256'], 'Fine-tune warm control changed'
    gateway = subprocess.Popen(['sudo', '-n', 'docker', 'exec', NAME, CPY, '-I', '/research/gateway.py'])
    end = time.monotonic() + 30
    while True:
        if stopping or gateway.poll() is not None: raise RuntimeError('Gateway stopped during startup')
        try:
            if health(GATEWAY_PORT).get('status') == 'healthy': break
        except Exception: pass
        if time.monotonic() > end: raise RuntimeError('Gateway startup deadline')
        time.sleep(1)
    (ROOT / 'READY.json').write_text(json.dumps({'at': time.time(), 'ft_control_matched': True, 'healthy': True}))
    print('TWELVE_DUAL_READY fine-tune warm control matched; base inline references isolated', flush=True)
    while not stopping:
        if proc.poll() is not None or gateway.poll() is not None: raise RuntimeError('Voice service process exited')
        time.sleep(2)
finally:
    subprocess.run(['sudo', '-n', 'docker', 'stop', '--time', '20', NAME], capture_output=True, timeout=45)
    if gateway is not None:
        try: gateway.wait(timeout=10)
        except subprocess.TimeoutExpired: gateway.terminate()
    if proc is not None:
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired: proc.terminate()
    (ROOT / 'READY.json').unlink(missing_ok=True)
