# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Request-local calibration state for the adaptive reference-retention correction (flashinfer_retention.py).

Per pool row: meta = [reference_begin, reference_end, prompt_length, protect_text]; state[layer, row, head] =
[sum of sampled reference mass, sample count, current gain]. Reset on row reuse.

Environment:
  MOSS_REFERENCE_RETENTION_VOICES   comma-separated voice names that opt in (e.g. "voice_a")
  TWELVE_RETENTION_TEXTSAFE_ALIAS   optional experimental alias whose requests rebalance the reference
                                    against generated history ONLY, keeping the prompt text's share fixed
                                    (a "text-protected" variant; it did not establish a reliability fix)
"""
import os
import torch


class RetentionState:
    def __init__(self, pool):
        self.pool = pool; self.rows = pool.num_rows; self.layers = len(pool.model.model.layers)
        self.heads = 32; self.enabled = True
        self.meta = torch.zeros(self.rows, 4, dtype=torch.int32, device=pool.device)
        self.state = torch.zeros(self.layers, self.rows, 32, 3, device=pool.device, dtype=torch.float32)
        self.state[:, :, :, 2] = 1.
        self.routes = torch.full((self.rows,), pool.padding_row, dtype=torch.int64, device=pool.device)
        self.initialized = set()
        self.active_rids = set()

    def clear(self, row):
        self.meta[row].zero_(); self.state[:, row].zero_(); self.state[:, row, :, 2] = 1.

    @staticmethod
    def enabled_for(sched):
        payload = sched.data.stage_payload
        metadata = payload.request.metadata or {}
        params = metadata.get('tts_params') or {}
        voice = str(params.get('uploaded_voice_name', '')).casefold()
        allowed = {x.strip().casefold() for x in os.environ['MOSS_REFERENCE_RETENTION_VOICES'].split(',') if x.strip()}
        return voice in allowed

    def configure(self, sched):
        pool = self.pool; data = sched.data; row = pool.acquire_row(sched.request_id)
        ids = data.prompt_rows[:, 0].detach().cpu()
        positions = (ids == int(pool.model.config.audio_user_slot_token_id)).nonzero().flatten()
        enabled = self.enabled_for(sched)
        if enabled: self.active_rids.add(sched.request_id)
        if enabled and positions.numel():
            begin = int(positions[0]); end = int(positions[-1]) + 1
            if end - begin != positions.numel():
                raise RuntimeError('Reference retention requires one contiguous reference span')
        else: begin = end = 0
        params = (data.stage_payload.request.metadata or {}).get('tts_params') or {}
        # The experimental alias keeps the already-qualified path unchanged.
        textsafe = os.environ.get('TWELVE_RETENTION_TEXTSAFE_ALIAS', '').strip().casefold()
        protect = bool(textsafe) and str(params.get('uploaded_voice_name', '')).casefold() == textsafe
        self.meta[row].copy_(torch.tensor([begin, end, len(ids), int(protect)], device=pool.device, dtype=torch.int32))
        self.initialized.add(sched.request_id)
