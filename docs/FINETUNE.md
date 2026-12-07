# Fine-tuning MOSS-TTS Local v1.5 for one voice

**The short way:** `twelve finetune prepare`, `train`, `check` do all of this for one voice from your recordings
(README, "A real clone"). This document is the recipe behind those commands, and everything we learned on the way.

This is the recipe behind voice A, a single-speaker fine-tune (about 3 h of speech) that has served long-form
sessions in production. It also covers every variant that failed and what each one taught. The trainer is the
upstream one, unchanged. What Twelve adds is the data rules, the recipe, and the checks that tell you whether a run
actually worked. Dates below are 2026.

## 1. Pin everything

| Component | Pin |
|---|---|
| Base model | `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`, revision `be7766a6735b98bd793f7c79fb720b4d0f5d13b8` (about 4.13B parameters on a Qwen3-4B backbone, 12 audio codebooks at 12.5 frames/s) |
| Codec | `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2` |
| Trainer | upstream `moss_tts_local_v1.5/finetuning/prepare_data.py` and `sft.py` at commit `934d6826`. Our copy of `sft.py` is byte-identical to upstream (SHA-256 `2c4a4db4cb004a5c59f3853ef6147a316236ca749b2165987c732e2edb205544`), so it is referenced, not vendored |
| Licence | model and codec are Apache-2.0 (Hugging Face model cards) |

Caveat on provenance: the training run did not record which base-model Hub revision it pulled. The revision above
is the one we serve and use for all base-model controls. The checkpoint's arguments and archive structure match the
recipe below, but we have not re-hashed every tensor against an independent rebuild. If you reproduce, pin the
revision yourself.

Three model classes look alike and behave very differently. Check `config.json` **and** the bundled
`modeling_moss_tts.py` before you do anything:

- **v1.5 class** (`model_type: "moss_tts_local"`, `MossTTSLocalModel`, 12 codebooks, MOSS-Audio-Tokenizer-v2,
  48 kHz). Train and serve this one.
- **v1 Local class.** Our early fine-tunes (late August) used the older MOSS-TTS v1 Local code: 32 codebooks,
  24 kHz, the v1 audio tokenizer, a Qwen3 backbone with hidden size 2048 and 28 layers. Their `config.json`
  declares `model_type: "moss_tts_delay"` / `MossTTSDelayModel`, while the bundled `modeling_moss_tts.py` is the v1
  `moss_tts_local` code. SGLang-Omni 0.1.3 therefore loads them as its Delay model, with the wrong pipeline and
  codec: every request runs to the token cap and returns stationary noise (identity 0.09, 0.15 dB of dynamics),
  byte-identical across different checkpoints. Do not serve this class under SGLang-Omni. It works on the
  transformers path (`SPEED.md`, Track F).
- **The public MOSS-TTS v1.5 Delay model** (8.49B parameters) is a different, larger model and has nothing to do
  with that failure. Under SGLang-Omni it served normally (11 Sep, one A100-40GB: first audible PCM 0.72 s warm,
  27.7 GiB peak memory, a 12,288-token context for a 714-word request). We stopped it for other reasons: its first
  streaming decoder path had a state defect (`SERVING.md` §7), it ran below 5× raw, and after the decoder fix a
  listener still heard it rushing within phrases.

## 2. Data

### 2.1 The corpus

- One speaker, **about 3 h**: 2,832 clips, 187 minutes, **median 3.7 s** (mean about 4 s). Only 67 clips are 8 s
  or longer; the longest is 28 s.
- The clips are consecutive sentences of 34 long passages (median 571 words each, 20,310 words in total), stored
  in reading order with their transcripts. That ordering is what makes the long rows in §2.3 possible.
- The corpus pace is about 115 words per minute. The fine-tune learns that pace. Slow delivery later comes from
  the reference clip, not from the weights.
- **Check the clip edges.** 41 % of our original corpus clips had exact-zero samples at their edges (up to 0.88 s
  leading), and the training reference contained three exact-zero runs. Strip them (§2.3).

If you generate a corpus synthetically (for a voice you invented, see `VOICE_CREATION.md`), use **one constant
seed and one fixed reference for the whole corpus**, on the base model. A new seed per line draws a new speaker
per line, and the fine-tune learns a blend. Then check the corpus with ECAPA before training. It should be clearly
one voice.

If you cut a corpus from long recordings with a recognizer: clamp cut points to the file length and drop any clip
under 2 s (a recognizer can report a segment end beyond the file end, which writes an empty clip that crashes data
preparation). Do not merge across long silences: clips with up to 2 s of internal silence taught one clone to drop
random silences into speech.

### 2.2 Clip-length rules

- Short clips (2–8 s) teach the voice: timbre, articulation, room.
- They do not teach minutes-long delivery. A fine-tune on 4-second clips has never seen a 3-minute take. Its
  prosody is anchored by the reference at the start of a take and drifts toward an average as the take gets longer.
  Listeners heard it as strong at the start and flatter after 2–3 minutes.
- So add long rows (§2.3), but only **mixed with** the short rows, never instead of them (§6.2).
- Keep derived clips and rows from the same source passage on the same side of any train/eval split.

### 2.3 Stitched long rows, joined with room tone

The long rows are built from the short ones:

1. Walk each passage in reading order. Concatenate consecutive clips into segments of **30–90 s**. Never cross a
   passage boundary or start a segment in the middle of a thought.
2. The row transcript is the clips' transcripts joined with spaces, in order.
3. **Join clips with room tone, never digital silence.** Fill each 0.5–1.0 s gap with the clip's own room tone
   (or an inaudible noise floor around −66 dBFS) and crossfade the edges (we used 15 ms). Strip exact-zero runs
   at clip edges.
4. Before training, assert that the data contains **zero runs of exactly-zero samples ≥ 50 ms**.
5. Use each long row **twice** per epoch.

Our mix: 2,832 short rows + 150 distinct long rows × 2 = **3,132 rows per epoch**. The longest target was about
89.9 s.

The original builder script was not recovered; `tools/build_long_rows.py` rebuilds it from the steps above (CPU
tested, including step 4; not yet re-run through a full fine-tune on a public voice). Step 4 is the one that matters
most (§6.1).

### 2.4 Row format and conditioning

Input rows for the upstream `prepare_data.py` (see `finetune/rows.example.jsonl`):

```json
{"id": "short_000001", "audio": "clips/short_000001.wav", "text": "...", "ref_audio": "reference/voice_a_reference.wav", "language": "English"}
```

- Every row is conditioned on a **reference clip of the same voice** (rules in §2.5).
- The trainer masks the prompt. The loss covers only the target audio and its stop decision, so the reference
  is context, not a target.
- For a single-voice model, send **no instruction tag**, in training and at inference.
- The trainer also accepts `instruction`, `tokens`, `quality`, `sound_event` and `ambient_sound` fields.

### 2.5 The reference clip (training and rendering)

- **Slow, clean and speech-dense.** The reference sets the pace reliably.
- **Build it from the corpus: chain the three slowest clean clips to about 25 s.** With such a reference, pace held
  within ±1 % across seeds (99.7 and 98.3 wpm). A reference chosen by clip *length* skewed fast (about 100 wpm
  against 80 wpm for the slow chain).
- A reference that is too slow can itself cause trouble: on a second internal voice a 47-wpm chain caused a
  runaway; a 61-wpm chain worked.
- **Cap it at 29.5 s.** SGLang-Omni rejects uploads over 30.0 s.
- **Pass the voice's own reference on long takes** (§7).

## 3. The recipe of the best checkpoint

From the `finetune_args.json` saved next to the checkpoint (`finetune/finetune_args.best.json`):

| Setting | Value |
|---|---|
| Learning rate | 5e-6, cosine schedule, 5 % warm-up (79 steps) |
| Epochs | 4 (checkpoint every 2; epoch 4 is the one we serve) |
| Batch | 1 per device × 8 gradient accumulation = 8 |
| Optimizer | AdamW, weight decay 0.1, betas 0.9 / 0.95, eps 1e-4, grad-norm clip 1.0 |
| Precision | bf16 (this also sets the **weight storage** to bf16, §3.1); codec weights fp32, codec compute bf16 |
| Loss weights | `channelwise_loss_weight 1,32`: text head 1.0, the 32 spread evenly over the 12 audio heads (2.667 each) |
| Memory | gradient checkpointing on the global (Qwen3) stack, module wrapper, non-reentrant |
| Steps | 392 optimizer steps per epoch, **1,568** in total |
| Seed | 42 |
| Hardware and cost | one 80 GB H100 or A100; about **$4–6** per run on rented GPUs |

Run it with `finetune/run_sft.sh`, which calls the upstream trainer with these flags.

**An earlier recipe, kept for comparison:** LR 2e-5 constant, no warm-up, 3 epochs, short rows only (about 1,060
steps). It produced the voice's best single takes, but its long takes faded (§2.2). The public demo voice uses this
earlier, proven recipe.

### 3.1 The BF16 weight-storage trap

Upstream `sft.py` loads the model in the dtype of `--mixed-precision`
(`model_dtype = resolve_torch_dtype(args.mixed_precision)`, about line 933 at the pinned commit). With `bf16`, the
weights themselves are stored in BF16, not only the activations, and AdamW applies its updates to BF16 weights.
Updates smaller than BF16's resolution round away.

Measured in a selective run (mid-September: the base backbone frozen, voice A's 76M-parameter local acoustic
transformer trained on a curated 1,933-clip subset of its corpus, LR 1e-5 cosine, 484 updates, held-out set of
196 clips):

| Weight storage | Trained weights that changed at all (seen after casting to BF16 for inference) | Relative L2 update | Held-out English loss after epoch 2 (untrained: 3.697) |
|---|---|---|---|
| BF16 (upstream behaviour) | **0.83 %** | 0.0009–0.0010 | 3.675 |
| FP32 master weights + BF16 autocast | **41.65 %** (epoch 1), **45.79 %** (epoch 2) | 0.0030–0.0034 | 3.485 |

What it means here:

- Both full fine-tunes in this document ran with BF16 storage. The 2e-5 constant recipe still produced our best
  voice, so the recipe is proven as it stands, and the public demo keeps it.
- How much of each full run's update was lost was not measured. No audible effect has been shown either way. The
  trap grows as the learning rate falls, so the 5e-6 cosine recipe is likely more exposed (untested).
- **Optional FP32-master variant (untested on the full model):** keep `--mixed-precision bf16` so the accelerator
  still autocasts the forward pass in BF16, but load the model in FP32 (set `model_dtype = torch.float32` at that
  line). AdamW in FP32 on about 4.13B parameters needs about 66 GB (4 + 4 + 8 bytes per parameter) before
  activations and the codec, so it may not fit one 80 GB card without a sharded optimizer. Attention then resolves
  to SDPA (FlashAttention 2 needs half precision); our runs resolved to SDPA anyway.

## 4. Optional: frame-weighted loss (patch included)

The upstream objective averages token losses within each row, then rows contribute equally through accumulation.
A 90-second row therefore counts as much as a 3-second row. The 300 long-row instances made up **9.58 % of row
coefficients**, not the roughly 40 % their duration would suggest.

The patch in `finetune/patches/` adds two opt-in trainer flags:

- `--loss-weighting frames` weights each single-row loss by its supervised audio-frame count divided by the corpus
  mean. Reference/prompt frames, padding and stop-only text positions do not raise the multiplier. It rejects batch
  sizes above 1 and pre-sharded data, so the normaliser stays valid. `rows` stays the default and keeps the
  upstream objective.
- `--require-target-seconds N` refuses to train, before loading the model, unless at least one target reaches N
  seconds. Our corpus (longest target 89.9 s) fails `210` by design: it has no minutes-long targets.

Files:

| File | What it is |
|---|---|
| `training.patch` | the diff against upstream `sft.py` at the pinned commit (about 30 added lines) |
| `prepare_training_patch.py` | writes a patched copy (`sft.py` in, a new file out); refuses unless the input matches the audited SHA-256 above |
| `test_training_patch.py` | six CPU tests: objective and gradient equal direct frame pooling, ignored positions, the default mode is unchanged, the duration guard, unsupported batch/shard settings, unreviewed sources rejected |

```bash
FT=$MOSS_TTS_DIR/moss_tts_local_v1.5/finetuning
python finetune/patches/prepare_training_patch.py $FT/sft.py $FT/sft_frames.py   # then run sft_frames.py in place of sft.py
MOSS_TTS_DIR=$MOSS_TTS_DIR python -m unittest discover -s finetune/patches -p 'test_*.py'
```

Status: implemented and unit-tested; **no model has been trained with it.** A later base-model control showed the
late-take flattening on the unmodified base model too, so fine-tuning is not its only cause, and the patch stays a
candidate. A fair test changes only the weighting and holds base revision, optimizer budget, reference and
held-out passages fixed.

## 5. Using the fine-tune

- **Always pass the voice's own reference clip on long takes** (§7). With SGLang-Omni, upload the reference once
  (`POST /v1/audio/voices`, 30 s maximum) or pin its codes (`SERVING.md`).
- **Take length.** In single-take tests, ≥ 300 words was reliable; 400 words passed one voice and failed another;
  500 was unreliable for both. Production used a 150-word first take then 350-word takes (5 Sep), briefly ≤ 130-word
  takes on the retrained checkpoint (8 Sep), and finally about 330 words per take. Join takes only inside real
  pauses of 30 s or more: every new `generate()` call is a fresh style draw.
- **`audio_temperature` controls pace as a side effect.** Lower is slower, and too low runs away. On the
  transformers path (late August, v1-class fine-tunes), the same few sentences took 23.1 s at 1.0, 34.8 s at 0.7,
  and ran away to the 3,072-token cap (245.8 s) at 0.5 on one voice. Set pace with the reference, not with
  temperature.

### 5.1 Sampling: what changed, in order

| Date | Checkpoint | Setting | Result |
|---|---|---|---|
| 3–6 Sep | earlier recipe (2e-5) | cooler temperature and top-k with the server's tight top-p 0.8 | never-stop runaways; the sampling track was closed |
| 7 Sep | earlier recipe | **0.85 / top-p 0.95 / top-k 50**, request-level | golden pace (89 wpm against 138 at the server defaults; the favourite take ran 83); recall 0.97, identity 0.92, no runaway in the 14-render sweep (longest 217 s against a 480-s cap). **The nucleus was the missing number**: cooling temperature with top-p left at 0.8 over-sharpens the distribution |
| 8 Sep | retrained (5e-6, long rows) | 0.85 / 0.95 / 50 | collapsed into silence in 70 % of draws (§6.1); 1.0 / 0.95 / 50 gave 0 collapses in 24 draws |
| 10 Sep | retrained | request-level 1.0 / 0.95 / 50 forced onto **both** channels | real omissions (one take: recall 0.47); the shared override was the actionable defect. Fixed by sending no request-level sampling, so the model's native split defaults apply: text 1.0 / 1.0 / 50, audio 1.7 / 0.8 / 25. 21 diagnostic recordings then passed, lowest recall 0.9905 |
| 13 Sep | retrained | native defaults + **greedy stop** (`text_top_k = 1`) | native stop sampling occasionally ended a take early (matched seed: 46.8 s, recall 0.26); the greedy stop completed it (197.7 s, recall 0.99). 6 of 6 cases passed against 5 of 6; nine qualification streams passed |

Production setting: the native split defaults plus a greedy stop decision (`serving/overlays/stop_sampling.py`).
The stop decision is made on the text channel; changing it also changes the later audio draws, so a shared seed
does not isolate a stop-only change.

## 6. What each failed variant taught

### 6.1 Digital-silence joins create a loop and mid-take collapse

The first mixed retrain joined clips with `np.zeros` gaps of 0.5–1.0 s, which put about 2,500 mid-utterance
exact-zero runs into every epoch.

- The codec maps digital zero to one repeated token pattern. The model learned it as normal mid-utterance content
  and looped in it instead of emitting end-of-speech.
- Collapsed takes were about 35 s of speech, then **100 % exactly-zero samples** until the token cap.
- Collapse rate: 27 % of draws with a slow reference, 79 % with a more expressive reference, and 4 of 4 with a
  chained reference. The original fine-tune, which had never seen such gaps, had 0 runaways in 30 renders.

The fix (room-tone joins, §2.3) is **necessary but was not sufficient** at calm sampling. At temperature 0.85, the
room-tone retrain still collapsed in 70 % of draws with the expressive reference (11 % with the slow one), and so
did a short-rows-only retrain at the same learning-rate schedule (7 of 14). So part of the attractor comes from the
retrain itself: LR 5e-6 cosine × 4 epochs with a fresh trainer checkout, against the original 2e-5 constant × 3.
At temperature 1.0 the collapse disappears (0 of 24). Lessons:

- never put exact-zero runs inside a training utterance;
- measure the collapse rate per checkpoint from draw logs before shipping it;
- diagnose a runaway by its tail: RMS per window (catch `-inf`), exact-zero fraction, ASR word count, identity.

### 6.2 Long rows alone make the loss rise

A retrain on only the 154 stitched long rows ran 3 epochs at LR 2e-5 constant, no warm-up: 60 optimizer steps,
about $0.50.

- The loss rose: 2.84 → 2.82 → 2.89 → **3.03**.
- Its renders missed the pace gate (77–90 wpm against the original's 75–83).
- One long take collapsed (139 of 275 words, identity 0.61).
- It was a perturbation, not learning.

The working version mixes long rows into the full short set, at a 4× lower LR with warm-up and 26× more steps.

A related surprise: the stitched rows contain no sustained prosodic arc. Their pitch centre is flat with 2.6 Hz
jitter, because each clip resets to its own opening prosody. The mixed training loss barely moved (3.589 → 3.566).
Yet the mixed retrain **removed the within-take pitch rise** (+4.0 Hz → +0.1 Hz) while keeping melodic movement
(travel 213 → 213). Judge a retrain by its behavioural signature, never by loss, and never by a prediction.

### 6.3 LoRA adapters came out flat

- Setup: rank 64 on every linear layer of both stacks, LR 1e-4, 3 epochs, 539 MB per voice, about 80 min on an H100.
- Epochs 1 and 2 stopped speaking mid-script (120 and 95 of 326 words). Epoch 3 completed the text, with identity
  0.85 against the full fine-tune's 0.90.
- Listeners heard it as a bit fast and monotone. It had the lowest pitch variation of any clip measured: F0 std
  1.73 semitones, against 2.69 for the reference take.
- SGLang-Omni 0.1.3 has no adapter support in the speech path, so serving one means merging it into a full
  checkpoint anyway. Closed.

### 6.4 A speaker tag does not select the speaker

Two multi-speaker attempts.

1. **Two voices in one checkpoint.** 4,911 rows (2,832 + 2,079), each row conditioned on its own voice's 25-s
   reference, same hyperparameters as the single-voice runs. It trained cleanly (1,842 steps, 55 min on an H100
   PCIe), but listeners heard it as **monotone**. Rejected.
2. **Tag on every row and at inference.** A speaker tag in the `instruction` field ("Voice: A." / "Voice: B."),
   the second voice's corpus curated to its most melodic 60 %, 5,326 rows, 1,998 steps.
   - With the tag and **no reference**, identity to the intended voice was **0.28 / 0.25**, and chunk-to-chunk
     cosine was 0.09 / 0.07: a different speaker in nearly every chunk.
   - With the tag and the voice's reference: 0.83 / 0.89.
   - **The reference selects the speaker; the tag only styles it.**
   - By ear, voice A from this checkpoint passed and briefly became the launch candidate; the second voice changed
     style too often within sessions. Speaker stability over full 10-minute sessions stayed below the single-voice
     checkpoint, and production moved to single-voice checkpoints.

### 6.5 Other dead ends worth knowing

- **Reference clips on someone else's fine-tune.** Every voice rendered with its reference on voice A's checkpoint
  was pulled toward voice A: too close to it, or noticeably deeper. One checkpoint per fine-tuned voice;
  reference-cloned voices belong on the base model.
- **Three separate model processes on one 80 GB GPU** (5 Sep, H100 PCIe, each process with its own vocoder and a
  0.17 engine share): all loaded, but under concurrent load every fine-tune request failed with
  `CUBLAS_STATUS_ALLOC_FAILED`. Mid-September, three full BF16 models did fit on one 48 GB A6000 inside **one**
  pipeline with a shared vocoder under MPS (`SERVING.md` §3). The difference is the shared pipeline, not the card.
- **A selective acoustic-only fine-tune** (freeze the backbone, embeddings and stop head; train only the 76M local
  transformer; hash the frozen tensors at every checkpoint) trained cleanly, but its checkpoints need the exact
  base to run and are not standalone models. Its aim was German and Spanish: lower English loss did not reliably
  improve foreign-language generation (one FP32 Spanish checkpoint omitted much of its script). It is where the
  BF16 trap (§3.1) surfaced.

## 7. Known limits of the fine-tune

- **Pass its reference clip on long takes.**
  - A single-voice v1.5 fine-tune with no reference mostly speaks its own voice: identity 0.92 on short chunks,
    0.775–0.89 on short probes under SGLang (close to the voice, but not locked).
  - A long take with no reference ran away and lost the voice (identity 0.17).
  - The older v1-class fine-tune with no reference spoke an unrelated voice on the transformers path (0.12 against
    its gold take; 0.956 with its own reference).
- **It adds about 4.5 dB of hiss.** Measured as 6–12 kHz energy minus 0.3–3 kHz energy in voiced frames
  (`tools/hiss_flicker_scan.py`):
  - the base model with the same reference: −7.3 dB, matching the reference itself (−7.1);
  - the fine-tune: −2.8 dB.
  - A codec encode/decode round trip is transparent, so the texture is in the generated tokens.
  - Cooling the fine codebooks did not help. Output de-crackling was rejected by ear.
  - A DeepFilterNet3-cleaned **reference** lowered generated hiss by about 2 dB over 6 seeds, but pace varied more.
    The last serving release pinned a DeepFilterNet3-cleaned reference for the fine-tune, approved by ear.
  - Do not generalise that: on base-model clones of a real recording, every reference cleaner we tried changed who
    the clone sounded like in blind tests. There, denoise the output instead (`QUALITY_GATES.md`).
  - The draw dominates: two seeds of the same request measured −0.8 and −11.6 dB.
  - The likely real fix is a retrain on a denoised corpus (untested).
- **It renders about 2 dB quieter** than base-model clones (−20.1 to −20.8 LUFS against −18.7 to −19.4), with
  softer peaks. Early September we matched takes with one constant gain per session (peak-limited, capped at
  +6 dB, no dynamics). Mid-September phone tests replaced that as the delivery rule: see the mastering section of
  `QUALITY_GATES.md`.
- **Long takes still drift.** Pitch range falls about −0.60·ln(1 + t/21 s) semitones over a take: −0.5 st by
  20–40 s, −1.4 st after 3 min.
  - The **base model drifts too**: a log-slope of −0.47 against −0.68 for the fine-tune. Most of the drift is the
    model's own context drift; fine-tuning adds roughly a third.
  - A fresh take restores about +1.1 st of range.
  - Retraining on long-form data can at best remove the fine-tune's extra share.
  - Inference-side levers we tried are listed in `FINDINGS.md`.
- **It inherits the corpus pace** (about 115 wpm). Slow reading comes from a slow reference, and the pause plan has
  to account for it (`QUALITY_GATES.md`, WPM calibration).

## 8. How to judge a run

Loss will hardly move. Use these instead:

1. **Collapse rate per draw** at your production sampling, with the expressive reference, the slow reference, and
   several seeds. A failed draw hits the token cap (duration = cap) or ends in exact zeros.
2. **Identity** against the voice's gold take (`gates/identity_gate.py`), with and without the reference.
3. **Within-take signature**: pitch rise and range narrowing per take (`gates/melody.py --window 30`). Compare
   against the previous checkpoint on the same script, reference and seed.
4. **Words and pace**: whole-take ASR recall ≥ 0.98 **and** an insertion count (recall alone passes a take that
   reads the text and then keeps talking, `QUALITY_GATES.md`); words per minute within ±10 % of the target.
5. **The ear**, blind, against the current production checkpoint. Machine metrics tracked the ear on identity and
   garbage. They did not track "soul": pitch statistics called renders golden-level that listeners heard as
   monotone.
