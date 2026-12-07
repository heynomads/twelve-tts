# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Container entrypoint: launch SGLang-Omni with per-model token pools from overlays/shared_pipeline.py.

Do not pass a global --max-total-tokens here: it replaces both stage-specific allocations and can
silently serialize two fine-tune requests despite two free request slots.

Environment: TWELVE_FT_PATH (checkpoint dir inside the container, default /ck),
             TWELVE_MODEL_PORT (default 18082), TWELVE_MEM_FRACTION_STATIC (default 0.24).
"""
import os
import subprocess


def command():
    return ['/opt/sglang/bin/sgl-omni', 'serve',
            '--model-path', os.environ.get('TWELVE_FT_PATH', '/ck'),
            '--host', '127.0.0.1', '--port', os.environ.get('TWELVE_MODEL_PORT', '18082'),
            '--mem-fraction-static', os.environ.get('TWELVE_MEM_FRACTION_STATIC', '0.24')]


def main():
    process = subprocess.Popen(command(), stdin=subprocess.PIPE)
    try:
        # sgl-omni asks interactive yes/no questions at startup (e.g. remote-code trust); answer them.
        process.stdin.write(b'y\n' * 32)
        process.stdin.close()
    except BrokenPipeError:
        pass
    return process.wait()


if __name__ == '__main__':
    raise SystemExit(main())
