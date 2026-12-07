# Speed: every lever, measured one at a time

Speed is reported as **× realtime**: seconds of audio produced per second of wall time. 45× means a 5-minute
session renders in about 7 s. The conventional real-time factor (RTF = wall / audio) is the inverse: 45× is an RTF
of 0.022. Costs use the hourly GPU price paid at the time and assume the GPU is busy. An idle GPU still bills.

**What was measured on what.** Numbers marked **†** were measured on an internal voice: voice A (a single-speaker
fine-tune of about 3 h of speech) or an internal designed reference voice. They are **to re-measure on the public
demo voice**. Speed depends mostly on the model class, the GPU and the request shape, not on the voice, but that
has not been re-checked on a public voice yet. Unmarked numbers come from the stock public model. All dates are 2026.

## 0. Headline numbers, labelled

| What | GPU | Result | Date | Voice |
|---|---|---|---|---|
| Stock MOSS-TTS-Local-Transformer v1.5 under SGLang-Omni; 15.6 s of audio per request; 1 / 4 / 8 / 16 / 32 concurrent requests | 1× H100 SXM5 80 GB ($4.29/h) | **9.5 / 21.4 / 46.8 / 82.0 / 79.3×** aggregate realtime (single request: 1.6 s wall). About **0.44 ¢** per 5-minute session at full use | 29 Aug | stock model, no reference |
| A fine-tune, one 5-minute session sent as 28 parallel chunks, SGLang-Omni bf16 | 1× A100-SXM4 40 GB ($1.99/h) | **about 7 s** per session (6.9–7.1 s, ≈ 45×); 4.7 s on an H100 SXM5 | 3 Sep | voice A † |
| Live streaming path: one listener, long takes, word checks, pacing, progressive streaming | 1× A100-SXM4 40 GB | raw **4.9–5.2×** for one request; about 4.4× each when two requests share the GPU | 10–12 Sep | voice A † |
| Same live path | 1× RTX A6000 48 GB ($1.09/h) | raw **3.4–3.5×** for one request; about 3.2× each when two share the GPU | 13–15 Sep | voice A † |

- The H100 sweep used the stock checkpoint with no reference. Requests all succeeded, but their output lengths
  were not audited the way later runs were.
- "Raw" means generated speech divided by model request time. Inserted rests do not count. Dividing a finished
  meditation (rests included) by its render time gives a bigger number: the same A6000 40-minute session that ran
  3.4× raw came out at 5.2× that way. That is a different measure and is never quoted as speed here.
- **The live path is not "5× everywhere".** It is about 5× on an A100-40GB and about 3.4× on an A6000, per
  request.

## How we measured

- **One lever per arm.** Same script (a fixed 28-chunk, roughly 5-minute session), same reference, same seed, same
  batching. Only one thing changes, so every delta is attributable. The harnesses are in `speed/`.
- **Time the whole path.** The first pass wrapped only `generate()` + decode and missed the reference re-encode
  entirely, because it lives in prompt building. Prompt build is now timed as `prep_s`.
- **Dump after every arm.** A late crash (out of memory during a compile warm-up) once ended a run. The per-arm
  partial JSON kept the earlier arms.
- **Check the output, not just the clock.** Every arm reports audio length and ASR coverage. An arm whose audio is
  more than 10 % shorter than baseline is flagged: a "faster" arm that truncates is a bug.
- **Exactness decides the gate.** A lever that yields the same tokens (reference cache, decode chunking) needs no
  listening test. A lever that changes numerics (KV cache, fp8) needs a blind listening test against a
  stock-vs-stock control pair.

## A. The transformers path

There are two lever sets, because there are two code paths. Check the checkpoint's `config.json` and the bundled
`modeling_moss_tts.py` first:

- **Track P**, base v1.5 plus a reference clip. The painter (the small local transformer that emits the 12
  codebooks per frame) already has a KV cache upstream.
- **Track F**, fine-tunes that bundle the older v1 Local code. There the painter cache is forcibly disabled
  (`use_cache = False; assert not use_cache`). Each of the 33 per-frame steps recomputes the whole growing prefix:
  561 token computations per frame where 33 would do.

### A.1 Track P (base v1.5 + an internal designed reference †), A10G 24 GB, 28 chunks in 2 batches of 14 (2 Sep)

| Arm | prep s | gen s | decode s | total s | vs A | verdict |
|---|---|---|---|---|---|---|
| A baseline | 6.48 | 28.56 | 7.50 | 42.54 | 1.00× | reference (307.2 s of audio, 4.99 ms per frame) |
| B reference encoded once | **0.02** | 28.85 | 7.47 | 36.35 | **0.85×** | **−15 %**: the processor re-encoded the reference through a ~0.8B encoder for every chunk, 6.5 s per session |
| C full-sequence decode | 5.99 | 28.81 | **4.11** | 38.91 | **0.91×** | **−8 %**: the processor hard-codes `chunk_duration=8`; decode −46 % with `chunk_duration=None` |
| D codec decode in bf16 | 6.01 | 28.88 | 7.48 | 42.37 | 1.00× | dead on its own |
| E calibrated caps + 2 length buckets | 6.03 | 36.21 | 7.53 | 49.76 | 1.17× | not a speed lever: batch re-composition changes the random stream, so a single run is variance-confounded |
| **B + C stacked** (re-run) | 0.02 | 28.25 | 3.94 | **32.21** (A: 42.06) | **0.77×** | **−23.4 %, same tokens, same 307.2 s of audio**. About 9.5× realtime, about 1.15¢ per 5-minute session at $1.29/h |

Compile on Track P is **unresolved** on a 24 GB card. Batch 14 plus compile ran out of memory (21.6 GB during the
full-shape warm-up), and the batch-7 baseline lost its comparison to a runaway draw (§A.4). The expected gain is
small: the v1.5 painter runs 12 codebook steps per frame, not 33. A CUDA-graph compile (`mode="reduce-overhead"`)
crashed the stepwise loop ("output of CUDAGraphs overwritten") and was removed.

### A.2 Track F (voice A's v1-class fine-tune †), A10G, one 28-chunk batch, about 4.4 minutes of audio (2 Sep)

| Arm | gen s | decode s | total s | vs A | ASR coverage | VRAM |
|---|---|---|---|---|---|---|
| A as shipped (painter cache disabled) | 42.85 | 4.54 | 47.4 | 1.00× | 0.947 | 15.8 GB |
| B painter KV cache re-enabled | 28.78 | 3.95 | 32.7 | **0.69×** | 0.937 | 15.8 |
| C `torch.compile(local_transformer)` (steady; first 55.6) | 37.18 | 3.91 | 41.1 | 0.87× | n/a | 15.8 |
| **D cache + compile** (steady; first 33.7) | **21.09** | 4.23 | **25.3** | **0.53×** | 0.947 | 15.8 |

Generation is 2.03× faster with both, about 1.7¢ → 0.9¢ per session at $1.29/h. The cache comes from three runtime
patches (`speed/moss_speed_patches.py`):

- cache-aware attention with `is_causal = (q_len > 1)`. A 1-token decode must see all cached keys; SDPA's
  top-left causal mask with `q_len = 1` would show it only key 0;
- a cache-threading local-transformer forward;
- a per-frame wrapper that decodes only the newest position.

No retraining, no file edits.

**But it is not exact, so it did not ship.** A greedy exactness test showed the cached painter's bf16 rounding
flips a discrete token 0.36–1.66 s into each chunk. The render then follows a different, equally valid path, with
identity unchanged. In a listening A/B, stock was preferred in most sentences (arm D sounded slightly less
natural and sometimes too high). One stock render against one cached render cannot separate a real effect from
sampling variance. The proper test, blind with a stock-vs-stock control, was set up but not concluded. **Compile alone is the safe
fallback lever** (§A.3).

A cache result is specific to its implementation and its GPU. An earlier, different cache wrapper (28 Aug, H100,
same model class) failed the greedy token-match check (0.17 agreement) and ran *slower* than baseline (9.0× against
9.7×): this 4-layer painter is tiny, so on an H100 it is bound by kernel launches, not by recomputation.

Packaging smoke test (`speed/patch_smoke.py`, 4 chunks): all patches on gave 17.5 s against 28.6 s reverted
(1.63×), audio-length ratio 1.06, ASR coverage 0.90. Reverting restores the stock path.

### A.3 First audit on an H100 († an internal v1-class fine-tune, one 5-minute session, batch 28, 28 Aug)

| Arm | Gen time | Note |
|---|---|---|
| Baseline, 32 codebooks decoded | 25.1 s | |
| "Bitrate dial" `n_vq_for_inference` 16 | 23.2 s (−8 %) | |
| Dial at 8 | 23.2 s | **no further gain**: the 3B backbone, not the painter loop, is the bottleneck |
| **Compile the painter loop** | **14.5 s (−42 %)** | same output reported on this audit (checked by word recall, not re-verified bit for bit); first render 27.8 s pays the compile; decode was only 2.7 s of 25 s |
| Second run: free levers only (reference cached, unused embedding dropped, TF32) | 23.3 s (9.0×) | |
| Second run: + compile the painter | 13.7 s (14.5×) | |
| Second run: + compile the backbone too | **10.9 s (17×)** | word gate 99.8 %; the first render pays about 90 s of compile |

- This is `torch.compile` of the painter module (and then the backbone) on the transformers path. **SGLang-Omni's
  server-side `--torch-compile on` is a different lever**, and it made sentence onsets worse (§B.1).
- The compile win is much smaller on the A10G (−13 %): a smaller GPU is less launch-overhead-bound.

### A.4 Runaway compute: what length caps are really for († Track P, 2 Sep)

With a flat `max_new_tokens=3072`, one batch of 7 hit the doubling failure: 315 s of generation and 533 s of audio
for a 307-s script, about 5× a normal session's compute. Output guards catch the bad audio, not the wasted GPU.

- **Calibrate the cap from measured frames per character:** `cap = max_chars × fpc × 1.35 + 8`, where fpc was
  2.73 for slow speech on v1.5.
- A generic 0.87 tokens/char constant **truncated** slow speech (243 s of audio instead of 307 s).
- Calibrated caps are not a speed lever on healthy draws. They bound the worst case: about 30 s instead of about
  250 s.
- Under SGLang the equivalent is `max_new_tokens ≈ chars × 3.2 + 32` (for 65-wpm reading; slower voices need more,
  see `QUALITY_GATES.md`). The server default of 4096 audio tokens is a 325-second runaway at 12.5 frames/s.

## B. SGLang-Omni serving (the production path)

SGLang-Omni is the upstream-supported accelerated backend for MOSS-TTS Local (`hongccc/sglang-omni`, pinned by
digest; sglang 0.5.16, sglang-omni 0.1.3, torch 2.11.0, flashinfer-python 0.6.14).

### B.1 v1.5-class fine-tune (voice A †), A100-SXM4 40 GB ($1.99/h), 28-chunk session sent concurrently (3 Sep)

| Arm | single stream (8 chunks) | one 5-min session | aggregate at 1 / 8 / 16 / 32 concurrent | identity | onsets (first-word confidence / weak of 28) |
|---|---|---|---|---|---|
| **bf16** | 5.5× (about 2.2 s per chunk) | **7.1 s (45.7×)** | 5.6 / 31.7 / 52.0 / **54.7×** | 0.952 | 0.718 / 6 |
| fp8 (`--quantization fp8`; weight-only on Ampere) | 6.6× (1.8 s) | 6.2 s (53.6×) | 6.7 / 37.3 / **60.4** / 59.8× | 0.944 | **0.534 / 14** |
| torch-compile (`--torch-compile on`) | 6.0× (2.1 s) | 6.6 s (49.5×) | 5.9 / 34.0 / 57.5 / 53.6× | 0.939 | 0.653 / 9 |

ASR recall was 0.99 in all three, with zero runaway chunks.

- **fp8 is out.** It is 13 % faster, but it broke sentence onsets. Listeners heard 4 of the first 5 sentence
  starts as broken; the onset metric showed half of all first words weak.
- **Server-side compile is out** for the same reason (smaller gain, worse onsets). Both also add 3–5 minutes of
  cold start.
- **Production setting: bf16.**

### B.2 Same session, bf16, by GPU (voice A †, 3 Sep)

| GPU | 5-min session | × realtime | $/h | ¢ per session at full use |
|---|---|---|---|---|
| H100 SXM5 | 4.7 s | 70× | 4.29 | 0.56 |
| **A100-SXM4 40 GB** | 7.1 s | 46× | 1.99 | **0.39** (cheapest) |
| H100 PCIe | 9.0 s | 37× | 3.29 | 0.82 |
| RTX A6000 48 GB | 11–12 s | about 26× | n/a | about 1.4× slower than the A100-40GB, all clean |
| A10 24 GB | n/a | n/a | n/a | **cannot serve**: vocoder (about 9.7 GB) + preprocessing (about 3.5 GB) + engine (≥ 6 GB) + headroom do not fit |

**A correction.** An earlier summary of 29 Aug (H100 PCIe 80 GB) reported 72–81× aggregate for split sessions and
6.6–7.5× single stream. Do not reuse those numbers. Part of that day's measurements served a v1-class checkpoint
that returned stationary noise for every request, so its "throughput" was frame rate on garbage (§D). The sane run
that day, a v1.5-class fine-tune, reached **54×** aggregate at 16 concurrent requests on the H100 PCIe, and the
controlled card comparison above measured that card at **37×** for one session.

### B.3 Levers that cost or gained nothing under SGLang († voice A, 3–5 Sep)

- **Repetition penalty.** Any `audio_repetition_penalty ≠ 1` routes the batch to the eager frame decoder instead of
  the CUDA-graphed sampler: about 2.2× the wall time (15.6 s against 7.1 s per session). It is structural in 0.1.3.
- **First vocoder chunk size** (`initial_codec_chunk_frames` 5 / 12 / 25): no wall-time cost and no effect on
  onsets. Non-streaming requests use the packed whole-utterance decoder anyway.
- **Chunk length.** 14 two-sentence chunks against 28 one-sentence chunks: same wall time (6.4–7.1 s), half as
  many cold starts, and +0.16–0.25 first-word confidence. It is the cheapest onset lever we found.
- **Instructions** (a free-text style prompt) cost a few dozen prompt tokens and no measurable time. They also did
  not change pace measurably (`FINDINGS.md`).
- **`seed`** per request is free.

## C. Long-form streaming: the honest production number († voice A)

The 45–70× figures are for short chunks rendered as one concurrent batch. Long-form quality needs **long single
takes** instead: every new `generate()` call is an audible fresh style draw (`FINETUNE.md`, `FINDINGS.md`). The
shipped path generates about 330-word takes one after another, streams verified audio as it goes, and admits two
model requests at once. Measured on it:

- **A100-SXM4 40 GB (10–12 Sep):** raw 4.93–5.18× for one request; 4.39–4.46× each with two concurrent requests.
  Four overnight sessions of 10/20/30/40 minutes ran at 4.97–5.06× raw.
- **RTX A6000 48 GB (13–15 Sep):** raw 3.39–3.46× for one request; 3.17–3.20× each in concurrent pairs. A final
  40-minute session: 876 s of raw speech in 256 s of model time (3.43×), six takes.
- A 40-minute session is six to eight takes and roughly 15–21 minutes of raw speech; authored rests make up the rest.
- The native transformers path runs at about 1.0–1.1× raw. We used it for offline diagnostics only.
- Base model + inline reference (user and catalogue clones): **about 2×**, because the reference is encoded per
  request.
- **First audio**, measured several ways (keep them apart):
  - first checked publication, including script writing, in the four overnight sessions (A100, 10 Sep):
    **13.7–17.3 s**;
  - first verified server audio, excluding writing: about 7.1 s on the A100 after a startup fix (12 Sep);
    9.8–13.9 s on the A6000;
  - **spoken start** through the normal app flow (simulator with the native player, A6000, 13–14 Sep): 19.8 s and
    23.4 s for 5-minute sessions; **24.4, 27.1, 28.1 and 28.6 s for 40-minute sessions**. Three of the four
    40-minute runs missed a 25-s target;
  - before a startup accounting fix (12 Sep), one 7-minute session took about 31 s.
- Adaptive reference retention ("C", `SERVING.md`) costs **+5.0 %** generation time per audio minute (one matched
  comparison).
- Deterministic-inference mode was rejected: about 41 s → 104 s on a representative replay.
- **Cold start**: 224 s on an A100-40GB (a box restored from backup); 262–269 s on the A6000.
- An always-on A100-40GB costs **$1,432.80 per 30 days**; an A6000 at $1.09/h about $785. Sub-cent per-session
  figures hold only at high utilization.

**The cost metric to watch** is audio tokens generated per minute of delivered audio, not wall-clock. Five minutes
of speech is about 3,750 audio tokens at 12.5 frames/s, whatever the take length. Re-draws, extra candidates and
discarded warm-ups are the waste. We set a ceiling of 1.15 generated per delivered (target ≤ 1.05); a lab render
that kept two candidates per take ran at 3.25.

## D. Dead ends (each verified in code or by measurement)

- **The upstream realtime server cannot load these voices.** It is a different architecture (16 against 32
  detail layers, different vocabulary, an externally fed text channel). Its techniques port; its weights do not.
- **The GGUF / llama.cpp export targets the delay variant only.** Tensor names do not match, it runs a single
  sequence (losing batching), and the vendor's own table shows WER 1.79 → 3.2 at Q8.
- **vLLM-Omni** did not support this architecture when we checked (August 2026).
- **v1-class checkpoints under SGLang-Omni** run every request to the token cap and return stationary noise,
  byte-identical across different checkpoints (`FINETUNE.md` §1). The "~196× aggregate" such a run reports is
  frame throughput on garbage.
- **The public MOSS-TTS v1.5 Delay model (8.49B)** under SGLang-Omni streaming, one request on an A100-40GB (11 Sep,
  with an internal reference †): 4.37× raw after a decoder fix, 4.72× with CUDA graphs on the head and feedback
  embedding (speech codes byte-identical). A combined graph failed the equivalence check. Below our 5× bar, and
  rejected by ear for pacing; stopped.
- **The bitrate dial** saturates at −8 % in batched serving (§A.3).
- **Codec bf16 on its own** gave nothing; length bucketing was noisy; CUDA-graph compile of the painter crashed.
- **The painter KV-cache patch** applies to the v1 code path only. v1.5 already caches the painter.
- **LoRA** has no serving path in sglang-omni 0.1.3 (`FINETUNE.md` §6.3).
- **One-sentence chunks** were slower than two-sentence chunks on the compiled transformers path († 28 Aug, H100:
  27 s for a 50-chunk session, against 13–22 s for the two-sentence arms of the same run): shorter chunks mean new
  compile shapes and bigger batches.

## E. Not yet measured

- true FP8 on Hopper with an onset gate;
- static cache or CUDA graphs on the 3B backbone outside SGLang (a plain `torch.compile` of the backbone was
  measured, §A.3);
- speculative decoding (the audio is predictable);
- distilling the backbone (the structural 2–3×);
- generating short pauses and stretching them in post. Silence between takes is free; silence inside a take costs
  full backbone steps, and splitting a take re-draws its style.
- Small levers found by reading the code, each estimated at 1.02–1.15×:
  - an unused embedding table of about 1 GB in the v1 code;
  - a sort over the full 155,648-entry vocabulary every frame that has no effect;
  - CPU–GPU syncs from progress and status checks;
  - hidden states kept for every layer when only the last is used.
- Pin the attention implementation (FlashAttention 2 or SDPA; the vendor's own apps disable the cuDNN SDPA
  backend). Keep the painter on SDPA: FlashAttention 2 there breaks the compile lever in the vendor's code.
- `n_vq_for_inference` fills unused codebooks with zeros that the decoder would read as real indices. Slice the
  output to the used depth before decoding.
- The codec supports incremental streaming decode (10-s causal context). The vocoder can also run eager
  (`--cuda-graph false`, about 4.7 GB) instead of raising its memory share.
- The vendor's smaller tiers (for example a 100M "Nano" model) are different checkpoints: switching means
  retraining every voice and re-running every gate.
