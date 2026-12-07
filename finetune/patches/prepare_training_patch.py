# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Writes a patched copy of the UPSTREAM MOSS-TTS Local v1.5 trainer (sft.py, OpenMOSS, Apache-2.0; see NOTICE).
# The upstream file is not vendored here. Usage (docs/FINETUNE.md section 4):
#   python finetune/patches/prepare_training_patch.py $FT/sft.py $FT/sft_frames.py
"""Create an opt-in frame-weighted trainer patch against the audited upstream file.
Does not modify a live repository or launch training. Run with the upstream sft.py
and a new output path; copy the result beside its original training dependencies.
"""
import argparse
import hashlib
from pathlib import Path

AUDITED_SHA = '2c4a4db4cb004a5c59f3853ef6147a316236ca749b2165987c732e2edb205544'


def patch(source):
    if hashlib.sha256(source.encode()).hexdigest() != AUDITED_SHA:
        raise ValueError('Trainer differs from audited revision; review it before patching.')
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Patch anchor is not unique')
        source = source.replace(old, new)

    replace('    parser.add_argument(\n        "--channelwise-loss-weight",', '''    parser.add_argument(
        "--loss-weighting", choices=("rows", "frames"), default="rows",
        help="frames: weight each single-row microbatch by target frames / corpus mean."
    )
    parser.add_argument(
        "--require-target-seconds", type=float, default=0,
        help="Fail before model loading unless a target recording reaches this duration."
    )
    parser.add_argument(
        "--channelwise-loss-weight",''')
    # Inspect data before allocating a model. Frame weighting is intentionally
    # limited to the audited single-row, unsharded training setup.
    anchor='    need_audio_tokenizer = processor_needs_audio_tokenizer(records)'
    at=source.index(anchor)
    source=source[:at]+'''    if args.require_target_seconds < 0:
        raise ValueError("require-target-seconds must be nonnegative")
    frame_counts = [len(record["audio_codes"]) for record in records]
    if not frame_counts or min(frame_counts) <= 0:
        raise ValueError("Training requires nonempty target audio codes")
    if max(frame_counts) / 12.5 < args.require_target_seconds:
        raise ValueError("No target reaches the required duration; do not label this a long-context repair")
    if args.loss_weighting == "frames" and (args.per_device_batch_size != 1 or using_pre_sharded_files):
        raise ValueError("Frame weighting currently requires batch size 1 and unsharded input")
    mean_target_frames = sum(frame_counts) / len(frame_counts)
    accelerator.print(f"Target frames: mean={mean_target_frames:.2f}, max={max(frame_counts)}, "
                      f"rows_after_180s={sum(n > 2250 for n in frame_counts)}, "
                      f"loss_weighting={args.loss_weighting}")

'''+source[at:]
    replace('                if not is_finite_scalar(loss):', '''                if args.loss_weighting == "frames":
                    # Audio labels exclude reference, padding and stop-only text.
                    target_frames = (batch["labels"][..., 1] != -100).sum()
                    loss = loss * target_frames.to(dtype=loss.dtype) / mean_target_frames
                if not is_finite_scalar(loss):''')
    return source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists():
        p.error('Output exists; refusing to overwrite')
    a.output.write_text(patch(a.source.read_text()))

if __name__=='__main__': main()
