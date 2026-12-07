# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Optional NVIDIA MPS scheduling with an original-engine circuit breaker.

The serving supervisor (serve_dual.py) still checks both models and the exact fine-tune warm control.
This wrapper adds no request, recognition or model operation. A failed MPS process disables MPS
persistently (writes MPS_DISABLED.json in the candidate root), then starts the original, non-MPS root.
All model clients stop before the dedicated MPS daemon is asked to quit.

Usage: python3 mps_supervisor.py <candidate_root_with_mps> <original_root_without_mps>
Environment: TWELVE_MPS_PIPE [/run/twelve-mps] (systemd RuntimeDirectory), TWELVE_CONTAINER [twelve-dual],
             TWELVE_MODEL_PORT [18082].
"""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

STOPPING = False
CONTROL = '/usr/bin/nvidia-cuda-mps-control'
PIPE = os.environ.get('TWELVE_MPS_PIPE', '/run/twelve-mps')
CONTAINER = os.environ.get('TWELVE_CONTAINER', 'twelve-dual')
MODEL_PORT = int(os.environ.get('TWELVE_MODEL_PORT', '18082'))


def stopping(*_):
    global STOPPING
    STOPPING = True


def save(path, value):
    temporary = path.with_suffix('.new')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def mps_command(*args):
    return ['sudo', '-n', '/usr/bin/env', 'CUDA_MPS_PIPE_DIRECTORY=' + PIPE, CONTROL, *args]


def stop_engine(engine):
    if engine is None:
        return
    if engine.poll() is None:
        engine.terminate()
        # serve_dual stops its container and gateway before it exits.
        # No SIGKILL and no MPS shutdown while that cleanup is incomplete.
        engine.wait(timeout=70)
    # The Python supervisor could have crashed before its finally block.
    # Docker's container is outside this process tree: verify it explicitly.
    query = ['sudo', '-n', 'docker', 'ps', '--all', '--filter',
             f'name=^/{CONTAINER}$', '--format', '{{.State}}']
    result = subprocess.run(query, check=True, capture_output=True, text=True, timeout=15)
    if result.stdout.strip() in ('running', 'paused', 'restarting'):
        subprocess.run(['sudo', '-n', 'docker', 'stop', '--time', '20', CONTAINER],
                       check=True, capture_output=True, timeout=35)
        result = subprocess.run(query, check=True, capture_output=True, text=True, timeout=15)
        if result.stdout.strip() in ('running', 'paused', 'restarting'):
            raise RuntimeError('Model clients have not stopped')


def stop_daemon(daemon):
    if daemon is None or daemon.poll() is not None:
        return
    reply = subprocess.run(mps_command(), input='quit\n', text=True,
                           capture_output=True, timeout=20)
    if reply.returncode:
        raise RuntimeError('Dedicated MPS daemon did not accept shutdown')
    daemon.wait(timeout=15)


def engine_process(root):
    return subprocess.Popen(['/usr/bin/python3', str(root / 'serve_dual.py'), str(root)])


def wait_model_port():
    # The strict launcher probes a fresh bind before enabling reuse.
    # A just-closed request can leave TIME_WAIT after every client has stopped.
    deadline = time.monotonic() + 100
    while not STOPPING:
        try:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', MODEL_PORT))
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise RuntimeError('Previous model port has not cleared')
            time.sleep(2)


def monitor(engine, daemon=None):
    while not STOPPING:
        if engine.poll() is not None:
            return 'engine_exit'
        if daemon is not None and daemon.poll() is not None:
            return 'daemon_exit'
        time.sleep(1)
    return 'requested_stop'


def supervise(candidate, original):
    disabled = candidate / 'MPS_DISABLED.json'
    engine = daemon = None
    wait_model_port()
    if STOPPING:
        return 0
    if not disabled.exists():
        reason = None
        try:
            # Never attach to or shut down an unrelated MPS daemon.
            # Linux comm is limited to 15 characters; '-x' against the
            # 23-character daemon name reports no match even while it runs.
            # Match argv's executable instead, anchored so unrelated commands
            # mentioning the daemon (including this probe) are not mistaken for it.
            check = subprocess.run(['pgrep', '-f',
                r'^(/[^[:space:]]*/)?nvidia-cuda-mps-control([[:space:]]|$)'],
                capture_output=True, timeout=10)
            if check.returncode != 1:
                raise RuntimeError('Another MPS daemon exists or cannot be checked')
            logs = candidate / 'mps-logs'
            logs.mkdir(mode=0o700, exist_ok=True)
            command = mps_command('-f')
            command.insert(-2, 'CUDA_MPS_LOG_DIRECTORY=' + str(logs))
            daemon = subprocess.Popen(command)
            time.sleep(2)
            if daemon.poll() is not None:
                raise RuntimeError('MPS daemon did not start')
            engine = engine_process(candidate)
            reason = monitor(engine, daemon)
        except Exception as exc:
            reason = type(exc).__name__
        finally:
            # If stopping the engine fails, propagate without quitting MPS or
            # launching a second engine over clients that might still exist.
            stop_engine(engine)
            stop_daemon(daemon)
        if STOPPING or reason == 'requested_stop':
            return 0
        save(disabled, {'at': time.time(), 'reason': reason,
                        'original_engine_selected': True})
        print('TWELVE_MPS_DISABLED original engine selected: ' + str(reason), flush=True)
    if STOPPING:
        return 0
    wait_model_port()
    if STOPPING:
        return 0
    try:
        engine = engine_process(original)
        reason = monitor(engine)
        return 0 if reason == 'requested_stop' else 1
    finally:
        stop_engine(engine)


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Expected candidate and original serving directories')
    candidate, original = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
    if candidate == original or not Path(PIPE).is_dir():
        raise SystemExit('Separate verified roots and dedicated pipe directory required')
    for root in [candidate, original]:
        if not (root / 'serve_dual.py').is_file() or not (root / 'manifest.json').is_file():
            raise SystemExit('Incomplete serving root')
    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    raise SystemExit(supervise(candidate, original))


if __name__ == '__main__':
    main()
