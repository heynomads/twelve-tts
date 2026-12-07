# Serving: SGLang-Omni, two models on one GPU, progressive streaming

All addresses here are placeholders. Nothing in this repo points at a real host. Dates are 2026. Speed and timing
numbers here were measured on voice A (an internal fine-tune) and are to be re-measured on the public demo voice.

Two serving shapes ran in production, one after the other:

| When | GPU | Shape |
|---|---|---|
| 10–12 Sep | one A100-SXM4 40 GB | one fine-tune, one `sgl-omni serve` (§2) |
| from 13 Sep (this repo's release: late September) | one RTX A6000 48 GB | the fine-tune and the public base model in one pipeline under NVIDIA MPS (§3) |

## 1. The stack

```
client ──HTTPS──> your backend (<BACKEND_HOST>)
                    │  long-form session = sequential ~330-word takes, progressively verified, streamed as HLS
                    ▼
                  SSH tunnel as a restricted user (no shell, only the forwarded ports, pinned host key)
                    ▼
GPU box (<GPU_HOST>, one 48 GB RTX A6000), everything on loopback:
  :8000   gateway.py           route-specific views, never falls back (serving/dual/gateway.py)
  :18082  sgl-omni serve        ONE pipeline, two resident BF16 models + one shared vocoder (overlays/)
  :8001   word_check_service    Whisper small.en on CPU, reached via /v1/audio/coverage (serving/checker/)
  systemd: twelve-dual.service -> mps_supervisor.py -> serve_dual.py -> docker run (launch.json)
```

The engine is the upstream image `hongccc/sglang-omni`, the one SGLang-Omni's own installation guide pulls
(sgl-project/sglang-omni `docs/get_started/installation.md`), **pulled by digest**
(`sha256:ebe4239e29a764ee3a2806385c061c5fd438a26f01458e503d3822dcba5790df`; SGLang-Omni's cookbook validated the
same digest). The `dev` tag is mutable. The overlays
were validated on sglang 0.5.16, sglang-omni 0.1.3, torch 2.11.0, transformers 5.12.1 and flashinfer-python 0.6.14.
The overlays hook FlashInfer internals, so any version change can break the start or change the voice. The warm-up
hash check in §4 is the test. No SGLang or SGLang-Omni code is vendored: everything in `serving/overlays/` patches
the installed package at import time via `sitecustomize.py`. A base image with a different torch (one we checked
shipped PyTorch 2.13) is not an equivalent serving environment: restore the exact runtime.

## 2. The simplest shape: one model

`serving/systemd/twelve-base.service` serves one checkpoint with `sgl-omni serve`. The memory split is what matters:

- SGLang-Omni's colocated pipeline gives each stage a fixed share of **total** GPU memory, enforced per process.
  The defaults are preprocessing 0.15, tts_engine 0.67, vocoder 0.18. `--mem-fraction-static` only sets the AR
  stage's KV/weights fraction.
- **On 40 GB the default vocoder share (7.2 GB) is too small.** It needs about 8.8 GB while capturing batch-16 CUDA
  graphs, so the server fails at load. On 29 Aug we concluded the stack needed an 80 GB card; on 3 Sep, overriding
  the share made 40 GB work. Override any pipeline field as a CLI pair by dotted path:
  `--stages.vocoder.runtime.resources.total_gpu_memory_fraction 0.30` and so on. Unknown `--flag value` pairs
  become config overrides; a bare `--flag` with no value is an error. (`--cuda-graph false`, an eager vocoder of
  about 4.7 GB, is the other way out; we did not use it.)
- **The qualified 40–48 GB split:** `--mem-fraction-static 0.42`, preprocessing 0.15, tts_engine 0.45, vocoder
  0.40, with `--stages.vocoder.factory_args.max_batch_size 1 ... stream_slots 3 ... stream_chunk_frames 100 ...
  coalesce_floor_frames 100`.
  - It came from a real failure in the unmodified baseline. Two concurrent long requests made the vocoder ask for
    about 1 GiB with 322 MiB free (HTTP 500). The effective KV pool was preprocessing 0.15 + tts 0.55 = 0.70 shared
    (107,576 tokens, 14.77 GiB) despite `mem-fraction-static 0.42`.
  - The corrected split leaves about 78,449 tokens (10.77 GiB) of KV and roughly 4 GiB more for decoding.
  - Before that fix, a 40 GB card ran out of vocoder memory after roughly two three-minute takes back to back.
- 24 GB cards cannot serve this stack (`SPEED.md` §B.2).
- **Cold start**: 224 s on an A100-40GB, 262–269 s on the A6000 (about 2 minutes of it is graph capture). Keep one
  server warm.
- Container flags: the single-model A100 box ran with `--shm-size 32g --ipc host`; the later dual-model release runs
  with `--shm-size 8g` (`serving/dual/launch.example.json`). Both were validated in their own shape.

### Requests (`POST /v1/audio/speech`)

| Field | Meaning |
|---|---|
| `input` | the text |
| `voice` | a voice registered via `POST /v1/audio/voices` (multipart `audio_sample`, `consent`, `name`; **at most 30.0 s** of audio) |
| `ref_audio` / `references` | an inline reference (data URI or path within `--allowed-local-media-dir`); `references[0]` replaces the registered voice for that request |
| `instructions` | free-text style; it styles, it does not select the speaker, and it did not change pace measurably |
| `language` | language tag |
| `seed` | per-request seed; free, and one seed per session sounds like one recording |
| `max_new_tokens` | **always send it** (`chars × 3.2 + 32` for 65-wpm reading); the default of 4096 audio tokens is a 325-s runaway |
| `stream`, `response_format: "pcm"` | streamed 48 kHz mono 16-bit PCM, with `X-Sample-Rate` / `X-Channels` / `X-Bit-Depth` headers |
| `token_count` | a duration target (about 12.5 tokens/s). It sets pace precisely, but at ≥ 1.5× slower than natural pace it pads with garbage |

`speed` is ignored by this model. Registered voices live in server memory, so re-register them on every restart
(`serving/sbin/twelve-register`), or pin codes as in §4.

### Sampling

The model card's defaults are split by channel: audio temperature 1.7 / top-p 0.8 / top-k 25, text 1.0 / 1.0 / 50.
The text channel emits the stop decision.

- Request-level `temperature`/`top_p`/`top_k` in 0.1.3 set **both** channels; `audio_temperature` and friends are
  dropped by the HTTP layer. Cooling both channels made half the chunks never stop (12 of 28). Forcing 1.0 / 0.95 /
  50 onto both channels caused real omissions in long takes (10 Sep; `FINETUNE.md` §5.1). Send no request-level
  sampling.
- Even cooling the audio channel alone (via a server-side patch) left 9 of 28 never stopping without a repetition
  penalty. A penalty fixes that but costs about 2.2× in wall time.
- **The stop decision needs to be greedy.** With native stop sampling, one matched seed ended a take after 46.8 s
  (585 frames, recall 0.26, 234 words missing) against a 5,722-frame budget. With `text_top_k = 1` the same case
  ran 197.7 s with recall 0.99. Across twelve exact-reference comparisons, native passed 5 of 6 cases and greedy
  stop 6 of 6; nine qualification streams then passed (13 Sep).
- **How to send it.** The speech API ignores a top-level `text_top_k`. It carries `stage_params` but does not apply
  them in 0.1.3, so `serving/overlays/stop_sampling.py` maps exactly `stage_params.tts_engine.text_top_k = 1`, for
  the fine-tuned voice only. Without the overlay, the `/generate` endpoint accepts it inside
  `metadata.tts_params` (whole-WAV responses; we used it as a probe, not for streaming).
- The production choice is the **native defaults plus a greedy stop decision**. For base-model clones, the model's
  own defaults (text 1 / 1 / 50, audio 1.7 / 0.8 / 25, repetition penalty 1) also worked best.

## 3. Two models on one GPU (`serving/dual/`, `serving/overlays/shared_pipeline.py`)

One SGLang-Omni pipeline holds both models, each in its own processes, and shares one vocoder:

| Route | Model | Conditioning | Guard |
|---|---|---|---|
| `/ft/v1/audio/speech` | the fine-tune (`/ck`) | **pinned reference codes** from `reference-bank.json`; runtime encoding refused | request `voice` must be the fine-tune alias, no inline reference |
| `/v1/audio/speech` | the public base (`/base`) | an **inline** WAV reference on every request | no registered voice allowed; reference and prefix caches off (`cache_privacy.py`) |

- Stage graph: `preprocessing` (selector) → `ft_preprocessing` / `clone_preprocessing` → `tts_engine` /
  `clone_tts_engine` → `vocoder`.
- Qualified split in this release, on a 48 GB A6000: fine-tune AR 0.30 (static 0.28), base AR 0.26 (static 0.24),
  vocoder 0.26, `max_total_tokens` 16,384 per model, two running requests and CUDA graphs for batch 1–2 on the base
  route. A single global `--max-total-tokens` would replace both per-model pools and silently serialize requests,
  so `serve.py` never passes one.
- The vocoder uses `banked_vocoder.py`: several small codec state banks share one immutable codec and graph pool.

**How many models fit, by date:**

- 5 Sep, H100 PCIe 80 GB: three **separate** `sgl-omni` processes (each with its own vocoder) all loaded, but under
  concurrent load every fine-tune request failed with `CUBLAS_STATUS_ALLOC_FAILED`; the base server ran about 3×
  slower than alone. Two separate processes fit.
- Mid-September, A6000 48 GB: **three full BF16 models** (two fine-tunes and the base) fit in **one** pipeline with a
  shared vocoder under MPS: about 39.7 GiB at start, about 41.4 GiB under mixed work, no quantization. The fine-tune
  ran four active requests with decode graphs for batches 2 and 4 and a 28,672-token KV reservation (the other two
  models kept 8,192 each). A 32,768-token reservation failed the 3,000 MiB post-control headroom check. A new
  base-model reference was enrolled after startup without restarting the models.
- **Concurrency changes delivery.** The same inputs rendered concurrently came out −16.8 % to +1.4 % in duration
  against earlier solo takes. All passed the word and ending checks, but equivalence of quality needs ears.

The models share one GPU through **NVIDIA MPS** (`mps_supervisor.py`, `overlays/mps_memory.py`). Under MPS,
NVML's process list is empty for client processes, so the per-stage memory check would read 0 bytes. The overlay
switches that one call to the MPS variant.

The supervisor is a circuit breaker:

- it never attaches to or stops an unrelated MPS daemon;
- it stops all model clients before asking its own daemon to quit;
- after any MPS failure it writes `MPS_DISABLED.json` and starts the original non-MPS root instead.

Caveat: that fallback root must carry the **same** reference codes, or the voice silently changes when MPS fails.

Other ways to serve several voices: `POST /update_weights_from_disk` exists end to end in sglang-omni 0.1.3, so one
process could swap checkpoints from local disk on demand. We did not measure swap time or pilot it.

## 4. Pinning a voice so it cannot drift (`serve_dual.py`, `capture_reference.py`)

- **Capture the codes the production encoder actually produces.** `capture_reference.py` observes the real
  preprocessing inside a fully initialized SGLang process (float32 matmul precision "highest", 1 thread) and writes
  `<alias>.reference.pt` plus a `reference-bank.json` entry with its SHA-256.
  - A CPU re-encode does not necessarily reproduce them: in one case 1,625 of 3,888 codes differed.
  - The native processor (FP32 weights, SDPA) and the serving loader (BF16, FlashAttention 2) agreed on only
    75.69 % of the codes for the same 26-s reference (97.53 % in the first codebook).
  - Never run a GPU capture next to live traffic on a nearly full card.
- **Boot refuses on any change:**
  1. every file in `manifest.json` (code, overlays, reference codes, launch command) must match its SHA-256;
  2. the voice name is registered;
  3. `warmup-request.json` is rendered **twice**, and the second render must match `warm_control_sha256` byte for
     byte. The first render warms the prefill path, and cold-versus-warm prefill changes the waveform.

  That second render proves the voice is exactly the qualified one. Boot to ready takes several minutes (§2).
- **Warm the reference before you report ready.** On one model the first request after start carried 21.75 s of
  extra cold work (reference encoding and other first use). Health showed "ready" before that.
- Re-uploading the voice at runtime changes nothing: the fine-tune route reads only the pinned codes.

Bit-identical output across arbitrary batching histories is **not** guaranteed. Solo controls repeated byte for byte,
but two identical requests in a different serving history came out 5.28 s apart in duration. Compare duration,
recall and the ear when hashes cannot match.

## 5. Adaptive reference retention ("C") (`overlays/flashinfer_overlay.py`, `flashinfer_retention.py`, `retention_state.py`)

Over a long take, the model's attention to the original reference audio decays: a mean reference mass of about
0.033 early fell to about 0.011 late. C restores it **inside** the attention, without re-recording, restarting
context or editing pitch. Per layer and head:

- **Calibrate.** Average the unmodified reference probability between frames 750 and 1500 (60–120 s at
  12.5 frames/s), sampled every 16 frames.
- **Ramp.** After frame 1500, ramp over 375 frames (30 s, smoothstep) toward the odds gain that restores that early
  mass. Gain is bounded to [1, 4].
- **Skip.** Heads whose early mass is below 0.005 are left alone. Prompt text, full history and end-of-speech are
  never altered.

It runs as a Triton kernel after FlashInfer decode attention. With the native output `O`, the reference-only
output `Or`, the original reference probability `p` and gain `g`:

```
O_corrected = (O + (g − 1) · p · Or) / (1 + (g − 1) · p)
```

This is algebraically identical to adding `log g` to the reference logits. FlashInfer's log-sum-exp is base 2;
treating it as natural log gives wrong probabilities.

Requests opt in by voice name (`MOSS_REFERENCE_RETENTION_VOICES`). Validated on one GPU only: BF16, 32 query heads,
8 KV heads, head dim 128, page size 1. Numerical checks covered neutral exact output, non-contiguous cache
positions, multiple rows, padding and reuse.

C cannot survive a KV **retraction**, which would change the calibrated history. So admission reserves full
remaining capacity (new-token ratio 1, no decay, a reservation estimate ≥ the 8,192-token context), the overlay
asserts it, and a retracted request fails loudly instead of resuming wrongly. The release runs a fixed two-row
decode graph, two running requests and prefill coalescing of one.

Evidence:

- On the transformers path, the first 1,501 generated frames (all 12 codebooks) and the first 110 s of float audio
  were identical with and without C, as designed.
- A precursor (a fixed ×2 reference gain after 120 s) was preferred by the listener in matched late passages.
- Listening on C itself was mixed: preferred in one matched pair around minute six, but C *off* was preferred on
  another excerpt (11 Sep). C shipped as part of a release that was accepted as a whole. Treat it as a modest,
  unproven lever.
- Cost: +5.0 % generation time per audio minute in one matched comparison.
- It does **not** cure late-take monotony (`FINDINGS.md`).

A rejected sibling experiment, attenuating old generated history instead, is kept in
`serving/experiments/history_attenuation/` as a negative result.

## 6. The word checker (`serving/checker/word_check_service.py`)

- Whisper small.en (CTranslate2 int8) on CPU, two slots, served through the engine as `/v1/audio/coverage`.
- **Threads: 3 CPU threads, 2 workers, `OMP_NUM_THREADS=3`.** On 184.6 s of audio this took 33.1 s, against 48.3 s
  at 6 threads and 61.6 s at 10, with the same words and timestamps. (The service and its unit now default to 3.)
- It returns recall (difflib word-sequence match), missing runs, per-word timestamps, and the warm-up alignment
  (`leadin_ok`, `leadin_end_s`, `first_word_start_s`).
- The client cuts the warm-up **between** the last warm-up word and the first script word, and re-draws when the
  warm-up was not heard. If the checker is unreachable, the take is rendered without a warm-up. A missing checker is
  **never** a pass.
- It is **English-only** as shipped: the matcher keeps ASCII letters only, so umlauts and accents break matching.
  See the multilingual pitfalls in `QUALITY_GATES.md`.
- Later production additions (not in this file): a stronger recognizer for the opening while less than 8 s has been
  emitted; bounded re-recognition windows for apparent omissions; checker priority by how close each listener is to
  running out of verified audio (a short-window-only priority starved ongoing listeners).
- Do not let a GPU engine unit `Requires=` the checker: restarting the checker then restarted the engine and cost a
  four-minute cold start. Use `Wants=` + `After=` (as `twelve-base.service` does).

## 7. Progressive long-form streaming (client design)

The client lived in the application backend and is not part of this repo. The design is reusable:

**Generation**
- One uninterrupted model request per authored take, about 330 words. Takes are generated **sequentially**, and
  the next one overlaps checking of the previous, with at most two buffered.
- Frame ceiling per request: `min(6144, round(len(text) × 3.2) + 32)`, plus a 500-s raw-byte guard. Reaching a cap
  is not proof of complete speech.

**Progressive verification**
- **Opening (final form, 13 Sep):** check the first **16 s** of raw audio, then grow in bounded **8-s** steps until
  **30 s** of paced audio has been emitted, then return to the larger throughput-oriented strides. A take that was
  already fully prefetched gets a bounded **32-s** opening check.
  - Why: the first form (8 s, then about every 20 s, then every 60 s after 64 s) let generation run ahead while one
    prefix was being checked; the next check received a much larger prefix and outlasted the player's opening buffer.
- **Warm-up word accounting.** Discarded warm-up words must neither consume the narration's tolerance nor inflate
  its recall. Before this fix, the recognizer dropping the warm-up's first word plus one differently spelled name
  used up the single-word tolerance, every opening check was deferred, and one 7-minute session took about 31 s to
  start.
- A 2-s uncommitted edge stops timing changes near a snapshot boundary from altering published audio.
- Only **immutable checked prefixes** are published.
- **Local timestamp re-checks.** Long-prefix word timestamps can land inside real silence. Allow up to three bounded
  5–24-s local re-checks per take, once per affected boundary; the same eight-word context must appear uniquely, only
  timestamps may move (by at most 3 s), and an unresolved boundary fails instead of silently skipping a rest.
- A zero-duration word timestamp, or one stretched across an omission, must hold publication until verified.

**Rests**
- Authored rests are inserted at aligned quiet gaps: −55 dB RMS for at least 300 ms in 10-ms frames, a fixed
  threshold (a percentile shifts as silence accumulates). Rest metadata comes from actual sample positions.
- The first form spliced at the gap's midpoint. The later form cuts at the lowest-energy point inside the verified
  gap, with cosine fades of up to 160 ms per side and a 20-ms margin from the gap edges, and holds the whole gap
  before publishing (a word timestamp can extend into a breath that the fade needs).
- Pauses are placed by position in the script, not by gap length (`FINDINGS.md`).

**Acceptance**
- Reject when final recall < 0.98 **and** at least two reference words are unmatched, after a beam-5 re-check of
  the same audio.
- Reject more than 8 s of unverified ending, and substantial repeated or excess transcription. The final expected
  word must be verified with nothing recognized after it (`QUALITY_GATES.md`).
- Recognition retries re-check the **same** audio. They never generate a replacement take.

**Fail closed**
- Once any audio may have been heard, a failure stops playback through an explicit error path. It never swaps in
  a different take.
- Keep the raw PCM and seed of every failed take. One failed session could not be reconstructed because the worker
  was not configured to save them.

**Format and encoding**
- 48 kHz 16-bit mono PCM from the engine, 16 kHz FLAC to the checker, AAC HLS in about 1-s segments (3 initial), and
  an MP3 for the finished file.
- **Start the encoder with `-probesize 32 -analyzeduration 0` before the `f32le` input.** The format, rate and
  channel count are already given; without these flags ffmpeg kept probing and held a short verified block back.
  With 3.5- and 4-s initial blocks the old settings did not publish within the observation window; the new settings
  published in 0.29 s and 0.19 s, with byte-identical output.
- AAC bitrate: 128 kbit/s at first. A later candidate moved to **192 kbit/s**, which removed rare encoder overshoots
  seen in two 128-kbit sources, and archived the finished file by **copying the stream's AAC frames** instead of
  encoding a second time.
- Loudness: at first a fixed +1.5 dB gain and a limiter at about −1.5 dBFS, so nothing waits for whole-file
  normalization. The accepted mastering chain came later (`QUALITY_GATES.md`, mastering).

**Apple playback**
- A growing EVENT media playlist downloaded fine but **never prepared** in Apple's native player. A master playlist
  that declares the AAC codec and bitrate (`index.m3u8` → `media.m3u8`) fixed it.
- Native playback must start at 0, or the live edge skips the opening.

**Measure startup in separate steps:** first verified server audio, native playback progress, the waveform onset,
and the spoken start (the later of the first recognized word and clear waveform energy). They differ by seconds,
and only the last is what a listener hears (`SPEED.md` §C).

Why streaming was necessary: the first real application-path check finished a 10-minute session in 121 s, too
slow to start. Streaming then delivered HLS at 16.8 s and native playback after about 19 s. The same check exposed
two integration failures:

- the checkers returned 404/502 with null recall, while a "no bad takes" flag still read green;
- the playback length ran 29 % long (12:56 for a 10-minute session).

### 7.1 A streaming-decoder state defect (found on the public Delay model's path)

While qualifying the public MOSS-TTS v1.5 Delay model under SGLang-Omni (11 Sep), the streamed audio sounded like a
voice switching between radio frequencies. The cause was the decoder, not the model:

- The installed streaming vocoder decoded each 8 new frames with 8 old frames of context in a **freshly created**
  decoder state. The accepted whole-file decode uses 100-frame (8-s) blocks inside one **persistent** causal state.
- On identical saved codes, the 8-frame reset windows correlated only 0.77 and 0.74 with the accepted waveform
  (relative RMS error 0.65–0.69). Persistent state with the native 100-frame schedule matched exactly. Keeping the
  state but switching to 25-frame steps still diverged (0.99): **both the state and the schedule matter.**
- Replaying the old policy on the captured codes recreated the rejected recording (correlation 0.99999999).
- The fix is a per-request codec session that keeps the module's streaming state, attaches it only during a decode
  call, decodes each frame once in 100-frame steps, and closes it on completion, abort or shutdown. Interleaved
  sessions produced identical independent output.
- It was also faster: full decode of a 654.72-s control fell from 66.1 s (reset windows) to 7.4 s.

The Local model's streaming vocoder in this release already keeps a persistent state per stream
(`banked_vocoder.py` asserts that every bank carries one). Check yours with the same replay test: decode saved codes
through the streaming path and through a whole-file decode, and compare.

### 7.2 CUDA graphs: clone sampled rows outside the graph

Capturing the Delay model's head and feedback embedding as separate CUDA graphs preserved every speech code and
every output byte (4.37× → 4.72× raw). A combined graph of heads, sampling and feedback passed its first-step check
but then changed the speech (one response grew from 61 s to 197 s, with full-scale samples). The likely cause is
graph output-storage reuse: the native code clones the sampled rows **outside** the captured graph; the candidate
cloned them inside. Gate every graph change with a byte-equivalence check on complete responses, not on the first
step.

## 8. Operations lessons

- **`pkill sgl-omni` does not free the GPU.** The LM stage worker survived, and the next arms ran out of memory on
  a polluted card. Kill every Python process in the container and wait until `nvidia-smi` drains.
- **A second `sgl-omni serve` silently binds a random port** if :8000 is still held after a `pkill` inside the
  container (we saw 40839). Between shapes use `docker restart`, and assert the `Uvicorn running on
  http://0.0.0.0:8000` log line before proceeding. Set `SGLANG_OMNI_STRICT_PORT=1` (as `launch.example.json` does).
- **A launcher read old errors from an append-only log** and declared a healthy start failed. Record the log offset
  at launch and read only new output.
- **`sgl-omni` asks interactive questions at startup**; `serve.py` answers them.
- **Every wait loop needs an explicit failure branch.** One serve loop fell through after its timeout, uploaded a
  voice to a dead port, and rendered every take against "Connection refused", silently, for 25 minutes.
- **A wedged Docker daemon** can complete every layer of a pull and then hang without registering the image. Pull in
  a retry loop with `systemctl restart docker` between attempts.
- **Health timers must watch the live unit.** Ours once watched retired units. systemd restarts an engine that
  exits, but a hung engine that keeps running needs its own probe (`twelve-base-watchdog`).
- **Running containers keep the environment they started with.** After a host move, several services still used
  old endpoints although the shared `.env` was correct. Inspect live container environments, then recreate.
- **No persistent disk on rented boxes.** The only durable copies are your backups:
  - checkpoint parts with SHA-256 sums;
  - the overlay release;
  - the image digest;
  - a part list for the runtime.

  Rehearse the restore and compare a fixed-seed render before you need it. Ours restored onto a fresh A100: same
  hashes, cold start 224 s, smoke render recall 1.0.
- **Never widen `IFS` for a loop that calls other functions** in a health-wait script: it declared every server
  "TIMEOUT" after 10 s.
- **Make sure the build context is readable.** Files left `0600` by a root rsync shipped as **empty** files inside a
  container image and crash-looped a deploy. Abort the build on any unreadable file.
- **Firewall.** Drop WAN ingress to the engine port (`twelve-firewall`). The tunnel is the only way in. Stock cloud
  images may ship their own admin paths (for example a notebook server); audit them.
