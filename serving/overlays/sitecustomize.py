# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Loaded automatically by Python because PYTHONPATH points at this folder (see dual/launch.example.json).
# Installs the runtime overlays on SGLang-Omni before the engine is built; any failure exits with 78
# so systemd sees a hard configuration error instead of a half-patched engine.
import os
try:
 from mps_memory import install as mps_accounting
 mps_accounting()
 from banked_vocoder import install as banks
 banks()
 from shared_pipeline import install as dual
 dual()
 from checker_proxy import install as checker
 checker()
except Exception:
 import traceback
 traceback.print_exc()
 os._exit(78)
