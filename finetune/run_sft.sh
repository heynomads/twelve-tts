#!/usr/bin/env bash
# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Reproduce the best Twelve recipe with the UPSTREAM MOSS-TTS trainer (not vendored here).
#
#   MOSS_TTS_DIR   checkout of https://github.com/OpenMOSS/MOSS-TTS at commit 934d6826 (trainer pinned)
#   DATA_DIR       holds rows.jsonl (see rows.example.jsonl) and receives train_codes.jsonl
#   OUTPUT_DIR     checkpoints (save every 2 epochs; we served epoch 4)
#
# Hardware: one 80 GB H100 or A100 (stitched 90-s rows may OOM a 40 GB card). ~1,568 optimizer steps,
# roughly $4-6 of rented GPU time per run. Expect loss to move very little (~3.6 -> ~3.57): judge the run by
# listening and by behavioural checks (docs/FINETUNE.md), never by loss alone.
set -euo pipefail
: "${MOSS_TTS_DIR:?set MOSS_TTS_DIR}" "${DATA_DIR:?set DATA_DIR}" "${OUTPUT_DIR:?set OUTPUT_DIR}"
FT="$MOSS_TTS_DIR/moss_tts_local_v1.5/finetuning"
test "$(git -C "$MOSS_TTS_DIR" rev-parse --short=8 HEAD)" = "934d6826" || echo "WARNING: trainer is not at 934d6826" >&2

# 1) Encode audio to codec tokens with the upstream preparer. Its flags are defined upstream: check
#    `python $FT/prepare_data.py --help` at the pinned commit. Input rows: {"audio","text","ref_audio","language"}.
python "$FT/prepare_data.py" --help >/dev/null
echo "Run $FT/prepare_data.py on $DATA_DIR/rows.jsonl -> $DATA_DIR/train_codes.jsonl (see its --help), then re-run with SKIP_PREP=1" >&2
[ "${SKIP_PREP:-0}" = "1" ] || exit 2

# 2) Supervised fine-tune with the recipe of the best checkpoint (finetune_args.best.json).
accelerate launch "$FT/sft.py" \
  --model-path OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 \
  --codec-path OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 \
  --train-jsonl "$DATA_DIR/train_codes.jsonl" \
  --output-dir "$OUTPUT_DIR" \
  --per-device-batch-size 1 --gradient-accumulation-steps 8 \
  --learning-rate 5e-6 --lr-scheduler-type cosine --warmup-ratio 0.05 \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-4 --max-grad-norm 1.0 \
  --num-epochs 4 --save-every-epochs 2 \
  --mixed-precision bf16 --gradient-checkpointing \
  --channelwise-loss-weight 1,32 --codec-compute-dtype bf16 \
  --seed 42
