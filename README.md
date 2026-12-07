# Twelve

**Self-hosted long-form speech in any voice: describe it, clone it, or invent it in 31 languages. Open weights,
every take checked, cents per hour of audio.**

Twelve is a Python tool around the open MOSS-TTS Local v1.5 model (OpenMOSS, Apache-2.0). The model clones a voice
from a short clip, or invents a new voice when you give it none. On long texts it can skip words, stop early, run
away, or drift to another voice. Twelve splits the text, checks every take with speech recognition, redraws the
takes that fail, and keeps one voice from the first word to the last. It also designs a voice from a typed
description, invents new voices in any of the 31 languages MOSS-TTS speaks, and checks every new voice for memorised
recordings and for likeness to real people before you use it.

**Listen:** [20 invented voices with previews](https://huggingface.co/datasets/heynomads/twelve-voices) ·
[a fine-tuned demo voice](https://huggingface.co/heynomads/twelve-demo-voice)

```bash
pip install twelve-tts                       # NVIDIA GPU, 24 GB+ recommended; the first run downloads about 9 GB
twelve say story.txt -v harbor -o story.mp3  # a library voice (see `twelve voices`)
twelve clone me.wav "Any text, or a whole chapter in a .txt file." -o out.wav   # a 10-30 s clip you may use
twelve design "a retired ferry captain, warm, deep and slow" --save captain   # a voice from a description
twelve say story.txt -v captain -o story.wav # ... read a whole text in it
twelve invent -n 4 --language Hindi          # new native voices in any of 31 languages, each checked
twelve say "Hello there." -o new.wav         # no voice: the model invents one and keeps it for the whole text
twelve finetune prepare recordings/ --out myvoice/   # a real clone from 1-3 h of one voice (then train, check)
twelve serve                                 # OpenAI-style /v1/audio/speech on 127.0.0.1:8000
```

```python
from twelve import Twelve
tts = Twelve()
result = tts.speak(open("chapter.txt").read(), voice="harbor")
result.save("chapter.wav"); print(result.summary())
```

## Measured: an 8-minute story in 5 voices

Same voice clips, same seeds, one NVIDIA L40S 48 GB with nothing else running on it, 7 Dec 2026. Details and raw
data: [docs/BENCHMARK.md](docs/BENCHMARK.md).

| | words heard | voice match, last 30 s | length | generation speed |
|---|---|---|---|---|
| MOSS's own example code (one call) | 77.3 % | 0.75 | cut at 5 min 28 s, every time | 1.4x real time |
| a hand-written loop, one call per paragraph | 98.9 % | 0.87 | complete | 1.5x real time |
| **Twelve** (`twelve say story.txt -v clip.wav`) | **98.8 %** | 0.85 | complete | **11.4x real time** |

Twelve hears as many words as a careful per-paragraph loop, without you writing it, adds the checks, and renders
about 8x faster because it sends many takes to the GPU at once. In this test every one of its 70 takes passed on
the first draw; in our earlier production use about 3 % of cloned chunks ran away, and the checks are there for those.

## What it costs

| one hour of finished speech | cost |
|---|---|
| ElevenLabs API, v4 / v3 / Multilingual v2 (list price $0.08 per 1,000 characters, checked 7 Dec 2026) | about **$4.74** |
| `twelve` on one rented NVIDIA L40S (RunPod list price $1.09/h, 7 Dec 2026; the whole command, every take checked, 6.8x real time: an hour of speech in about 9 minutes) | about **$0.16** |
| the open model under SGLang-Omni on one H100 SXM5 ($4.29/h), 16 requests at once, 82x real time ([docs/SERVING.md](docs/SERVING.md)) | about **$0.05** |

An hour of speech is about 59,000 characters (measured on our 8-minute story). GPU prices are on-demand rental
prices. We measured the speed on a dedicated L40S at AWS (on-demand $2.327/h, where the same run costs about $0.35);
the same card rents for less elsewhere. The SGLang-Omni figure is the stock model at full load. Quality is a separate question: listen first.

## Your voice: describe it, invent it, or clone it

| | how | languages |
|---|---|---|
| **Describe it** | `twelve design "a calm young doctor, clear and kind"`: MOSS-VoiceGenerator designs it from your words; Twelve draws 8 and keeps those that pass every check | English, Chinese |
| **Invent it** | `twelve invent --language Hindi`: the model invents a new speaker while speaking that language, so it sounds native | all 31 |
| **Clone it** | `twelve clone clip.wav "..."`: a 10-30 s clip you have the right to use | all 31 |
| **Pick one** | 20 screened voices in the library (`twelve voices`) | English |
| **Train it** | `twelve finetune`: a real clone from 1-3 hours of one voice ([below](#a-real-clone-fine-tune-on-one-voice)) | all 31 |

Every new voice is checked before you get it: its words heard back in its own language, studio-band sound (draws
that sound like a phone line are dropped), no music or tonal hum in the pauses, and likeness against 6,692 real
people in 17 languages: audiobook narrators (LibriTTS-R, Multilingual LibriSpeech) and public speakers from the
European Parliament (VoxPopuli), the voices a speech model most likely learned from (0.60 or closer is dropped; the
same person usually scores above 0.70). They ship as voiceprints only, no audio.

Measured on 7 Dec 2026 (one NVIDIA L4, a functional test; raw data in `docs/VOICE_CREATION.md`):
- **Describe:** six briefs, six draws each; every English and Chinese brief gave 1 to 4 voices that passed, from a
  deep 71-118 Hz (a ferry captain, a Chinese teacher) to a high 200-366 Hz (a radio host, a sports commentator).
  Six candidates take about 10 s. The designed ferry captain then read the whole 8-minute story: 14 takes, 1 redraw,
  and the same voice to the end (0.84 to the designed clip in the first 30 s, 0.78 in the last).
- **Invent:** two voices in each of the 31 languages, then a second round for the six that missed: every language
  produced at least one voice that passed every check. The closest any came to a real public speaker was 0.53. The
  checks dropped what they should: one Spanish draw had real music under it, two Polish and one Cantonese draw a
  tonal hum in the pauses.
- **How strict the word check is depends on the language**, because it can only be as good as the recogniser
  (Whisper large-v3 on the GPU outside English): 95 % of the words in English, 92 % in most languages, 80 % in
  Arabic, Hindi, Hebrew and Persian; in Swahili, Tagalog and Macedonian, where Whisper itself is weak, it catches
  skipped phrases only (docs/QUALITY_GATES.md).
- A voice designed in English can read other languages too, with an English accent; for a native voice, invent it
  in that language. VoiceGenerator itself only speaks English and Chinese (German and Spanish briefs: 21-94 % of
  the words), so `twelve design` says so instead of guessing.

## A real clone: fine-tune on one voice

A 10-30 s clip gives a clone in seconds, and it is only as good as that clip. A fine-tune learns the voice itself
from 1-3 hours of recordings: its timbre, its room, the way it reads. Our public demo voice was made this way
([listen](https://huggingface.co/heynomads/twelve-demo-voice)): 3.5 hours of one LibriVox reader, 52 minutes and
about $5 on one rented H100; 99.7 % of the words heard with its reference clip, against 98.9 % for the base model
cloning the same clip ([demo/README.md](demo/README.md)).

Only use a voice you have the right to use: your own, or one whose owner agreed in writing.

1. **Collect 1-3 hours of one speaker** (our fine-tunes used 2.5-3.5 h). Any format and any length per file
   (ffmpeg reads mp3 and m4a): audiobook chapters, a solo podcast, your own reading. One voice, no music, no second
   speaker (Twelve drops clips that sound like another voice, but fewer is better). A quiet room matters more than an
   expensive microphone: the fine-tune learns the room too.
2. **Prepare**, on any computer (a GPU makes it faster):
   ```bash
   twelve finetune prepare recordings/ --out myvoice/
   ```
   It transcribes everything with word timings, cuts 2-20 s sentence clips at real pauses, drops clips with an
   unsure transcript, a cut word, distortion or another voice, and chains the voice's slowest clean sentences into a
   25-29.5 s reference clip (the reference sets the pace). `myvoice/report.json` lists what was kept and why the rest
   was dropped.
3. **Train**, on one 80 GB NVIDIA GPU (H100 or A100-80GB; copy the folder there):
   ```bash
   twelve finetune train myvoice/
   ```
   It installs OpenMOSS's own trainer at a pinned commit in an environment of its own, encodes the clips and trains
   with the demo voice's recipe (LR 2e-5 constant, 3 epochs): about an hour for 3.5 hours of speech.
   `--recipe long-form` uses the recipe our production voice ran on instead (stitched 30-90 s rows joined with room
   tone, every row conditioned on the reference, LR 5e-6 cosine, 4 epochs); it has not been re-run end to end on a
   public voice yet.
4. **Check it, then use it:**
   ```bash
   twelve finetune check myvoice/model     # the same texts: fine-tune vs. the base model cloning the same clip
   twelve say story.txt --model myvoice/model -v myvoice/model/reference.wav -o story.wav
   ```
   Pass the reference clip on long texts: without it a fine-tune can lose its voice on long takes. Everything else
   still applies: every take checked, and redrawn when it fails.

The full recipe, every variant that failed, and the measured limits (a fine-tune adds some hiss and takes on the
pace of its recordings): [docs/FINETUNE.md](docs/FINETUNE.md).

## What to expect

- **Hardware:** an NVIDIA GPU. With 16 takes at once (the default on a 40 GB+ card) the peak was 17.0 GB on an
  L40S; 24 GB cards render 8 at once, smaller cards 4, and Twelve halves that by itself if memory runs out. One take
  at a time needed 13.1 GB on a 24 GB A10 (27 Nov). CPU and Apple silicon are not supported yet.
- **Speed:** on an L40S the model generates at about 11x real time; the whole `twelve say` command, with every take
  checked, turned the 8-minute story (6.6 minutes of speech in this voice) into a file in 68 s, loading included. The first call after a machine starts also reads the 9 GB model from disk
  (126 s on a default AWS volume). The file is written when the whole text is done.
- **Languages:** all 31 that MOSS-TTS Local v1.5 speaks (`--language Hindi`); new voices were invented and checked in
  every one of them (7 Dec 2026). The benchmark numbers above are English.
- **The voice:** a cloned voice is as good as its clip (10-30 s, clean, one speaker). An invented voice is a new draw
  every time unless you keep it (`twelve voices save`). Every voice in our benchmark is a volunteer LibriVox reader
  recorded at home. A clean studio clip of a voice you have the right to use, or a fine-tune on a few hours of one
  ([docs/FINETUNE.md](docs/FINETUNE.md)), is where the model sounds its best; we keep the benchmark to public voices
  so anyone can check it.
- **What every take must pass:** no skipped phrase, no missing "not", "no", "never" or number, at least 95 % of
  its words heard (one misheard word never fails a take), no repeated text, nothing spoken after the last word, a
  sane length. A failing take is heard again more carefully, then redrawn, up to 5 draws. Speech recognition is not perfect, so
  `Result.passed` tells you if a take kept its best draw without passing.
- **Pauses:** write `[pause]` or `[pause 2s]` in the text; Twelve inserts the silence and never sends the tag to the
  model (it would read it aloud).
- **Style:** `--instruction "slow, warm and calm"` passes a style hint to the model, exactly as MOSS takes it. With a
  library or cloned voice the clip decides the style and the hint only nudges it (7 Dec: one voice, one text, no
  hint / whisper / excited / sad: 172-189 words a minute, median pitch 83-87 Hz). For a style you can hear, put it in
  the voice's description: `twelve design "an excited sports commentator"` came out higher and faster (228-366 Hz),
  and Twelve keeps it for the whole text.
- **Audio:** MOSS-TTS v1.5's own 48 kHz stereo; Twelve only sets one constant loudness (-16 LUFS) and fades the
  joins. Its output and the plain model's match within about 1.5 dB in every band from 8 to 24 kHz. A cloned voice
  is as clean as its clip: the model copies the room and the noise too.

## Voices from scratch, screened

With no clip, the model invents a speaker. Speech models can also reproduce their training data: a real narrator,
sometimes with the music that was playing behind them. Twelve's voice library was built to avoid that:

- **200 voices drawn**, each checked by a trained music detector (PANNs, AudioSet "Music") and a pause rule:
  3 were flagged and dropped.
- **Likeness:** each compared with 394 real, publicly licensed speakers (LibriTTS-R, Hi-Fi TTS) using ECAPA speaker
  embeddings. Anything at 0.60 or above was dropped (the same person usually scores above 0.70). The closest of the
  200 draws reached 0.65; the closest kept voice is at 0.49.
- **Locked in:** each kept voice had to sound like itself again on a second text (ECAPA 0.70 or above).
- **Kept:** 20 voices, 10 lower and 10 higher, released under CC BY 4.0.
  [Listen and read each voice's record](https://huggingface.co/datasets/heynomads/twelve-voices).

`twelve invent` and `twelve screen` run the same screens on your own draws. No screen proves that a voice belongs to
no one: these catch memorised music and likeness to the speakers in the pool, nothing else.

## What we found on the way

Notes from running this model in production for a voice app, written up with the evidence in [docs/](docs/):

- **Early endings come from the stop decision, not the audio.** Sampling the model's text/stop channel ended one take
  after 46.8 s with 234 words unsaid. Making only that channel greedy (`text_top_k=1`), with the audio sampling
  unchanged, fixed it: the same seed then read the whole text (99 % of words). Twelve ships with it.
- **A fine-tuning trap:** under the upstream trainer's `--mixed-precision bf16`, weights are stored in bf16, and
  small updates vanish. In a selective run only 0.83 % of the trained weights changed, against 41–46 % with fp32
  master weights. ([docs/FINETUNE.md](docs/FINETUNE.md))
- **Long single takes fade.** Pitch range narrows by about 1.4 semitones over 3 minutes, on the base model too; the
  fade is in the generated tokens, not the codec. Shorter takes with a fixed voice clip avoid it.
- **A streaming-decoder defect** in a serving path for MOSS produced a "radio" sound; keeping the decoder's state
  between chunks made it bit-exact and decoding about 9x faster. ([docs/SERVING.md](docs/SERVING.md))
- **Invented voices can carry memorised material.** In an earlier internal round of 330 invented voices in English,
  German and Spanish (different prompts), a pause rule flagged 17 % for music under the speech, 29 % in Spanish.
  That script was lost and the number has not been reproduced. With today's screens, 3 of 200 English draws were
  flagged. ([docs/VOICE_CREATION.md](docs/VOICE_CREATION.md))

## Use it responsibly

- Clone only voices you have the right to use, and never to impersonate someone.
- Tell listeners when speech is synthetic.
- Before you publish anything made with an invented voice, screen it (`twelve screen clip.wav`; add `--pool <dir>` to
  compare it with speakers of your own).

## For engineers: fine-tuning, speed, serving, gates

Everything below comes from months of running this model in production. Numbers measured on internal voices that
cannot be published are marked **†**.

### What's measured on what

- **The stock public model** (no fine-tune): the H100 SGLang-Omni throughput sweep and all voice-invention screens
  (330 discovery voices on the base model; MOSS-VoiceGenerator draws).
- **Voice A**, an internal single-speaker fine-tune of about 3 h of speech (its corpus and weights are not public):
  the fine-tune results, the serving and streaming numbers, and most gate thresholds. Other internal voices (a
  designed reference voice, a second fine-tune) were used for some benchmarks. In `docs/SPEED.md` these numbers
  are marked **†**: to re-measure on the public demo voice.
- **Mostly calm, unhurried, long-form English**, with some German and Spanish. The methods and tools are general;
  numbers for fast or conversational speech have not been measured.
- All dates are 2026.

### 1. The voice-creation pipeline in full ([docs/VOICE_CREATION.md](docs/VOICE_CREATION.md))

With no reference clip, the public base model invents a new speaker on every call; MOSS-VoiceGenerator designs one
from a typed description. A fine-tune is not a generator: it mostly speaks its own voice. Twelve turns that into a
pipeline:

1. **invent** on the public base: persona-driven discovery takes, or typed-description voice design;
2. **screen for memorization**: music bleed and near-duplicates;
3. **screen for likeness**: ECAPA against a pool of public speakers, with bands ≥ 0.70 same speaker, 0.55–0.70
   review, < 0.55 clear;
4. **blind human check**: "sounds different";
5. **lock it in**: a reference take on the base model, a lineup from one model, or a fine-tune.

The screens matter:

- Of **330** invented voices (an internal round, three languages), a pause rule flagged **17 %** for music bleed
  (29 % in Spanish). That script was lost; the number has not been reproduced (today's screens: 3 of 200 English
  draws).
- Against a pool of about 32,500 reference clips, three invented voices matched real narrators at **0.72–0.76**,
  the same-speaker range. The library was built against a 394-speaker pool; re-checked on 7 Dec 2026 against the
  6,692-speaker pool that ships with Twelve, all 20 stay below 0.60, the closest at 0.58.
- No discovery voice is provably original. The model licence covers the model, not the outputs.

### 2. A fine-tune recipe with data rules that hold up ([docs/FINETUNE.md](docs/FINETUNE.md))

- A single-speaker fine-tune from about 3 h of speech.
- Short clips (median 3.7 s), plus stitched 30–90 s rows **joined with room tone, never digital silence**. Zero gaps
  taught the model a silence loop. `tools/build_long_rows.py` builds those rows (a rebuild of the lost original from
  its specification).
- LR 5e-6, cosine schedule, 5 % warm-up, 4 epochs, batch 1×8, bf16: about **$4–6** a run on one rented H100/A100.
  The earlier LR 2e-5 constant recipe made the best single takes, and the public demo uses it.
- A trap to know: the upstream trainer **stores the weights in BF16** under `--mixed-precision bf16`. In a selective
  run only 0.83 % of the trained weights changed at LR 1e-5, against 41–46 % with FP32 master weights.
- An optional frame-weighted loss, as a patch with six CPU tests ([finetune/patches/](finetune/patches/)).
- Every failed variant is written up with what it taught: zero-sample joins, long-rows-only training, LoRA,
  speaker tags.

### 3. Speed: every lever measured one at a time ([docs/SPEED.md](docs/SPEED.md))

| What | GPU | Result | Date | Voice |
|---|---|---|---|---|
| **The unmodified base model under SGLang-Omni**, 1 / 4 / 8 / 16 / 32 concurrent requests | H100 SXM5 80 GB | **9.5 / 21.4 / 46.8 / 82.0 / 79.3×** aggregate realtime, about **0.44 ¢** per 5-minute session at full use | 29 Aug | stock, no reference |
| A fine-tune, one 5-minute session as 28 parallel chunks, SGLang-Omni bf16 | A100-SXM4 40 GB | **about 7 s** per session (≈ 45×); 4.7 s on an H100 SXM5 | 3 Sep | internal voice † |
| Live streaming path for one listener: long takes, word checks, pacing, streaming | A100-SXM4 40 GB | raw **4.9–5.2×** | 10–12 Sep | internal voice † |
| Same live path | RTX A6000 48 GB | raw **3.4–3.5×** | 13–15 Sep | internal voice † |
| Transformers path: reference encoded once + full-sequence codec decode | A10G | **42.1 s → 32.2 s** per 5-minute session (−23 %), same tokens | 2 Sep | internal reference † |
| Transformers path: compile the per-frame audio decoder (an early fine-tune) | H100 | **−42 %**; with the backbone compiled too, about 17× | 28 Aug | internal † |
| Per-frame audio decoder: KV cache + compile (early fine-tunes) | A10G | **−47 %** (47.4 s → 25.3 s), not bit-exact, so not shipped | 2 Sep | internal voice † |

"Raw" counts generated speech only, not inserted rests. The live path is about 5× per request on an A100-40GB and
about 3.4× on an A6000, not 5× everywhere.

Also measured: what did **not** help. SGLang-Omni's fp8 and its server-side `--torch-compile` broke sentence
onsets. The bitrate dial saturates at −8 %. A repetition penalty doubles wall time. 24 GB cards cannot serve this
stack.

### 4. Production serving ([docs/SERVING.md](docs/SERVING.md))

- **Engine:** SGLang-Omni, pinned by image digest.
- **Two models on one GPU** (the late-September release): a fine-tune and the public base, sharing one 48 GB GPU
  through NVIDIA MPS, with a circuit breaker. A mid-September run also fit three full BF16 models with a shared
  vocoder. (Before that, 10–12 Sep: one fine-tune on one A100-40GB.)
- **Pinned voices:** reference codes captured from the production encoder, plus a boot that refuses to start unless
  a warm-up render matches a stored hash byte for byte.
- **Adaptive reference retention:** a FlashInfer + Triton attention correction for long takes.
- **Progressive HLS streaming:** only verified audio reaches the listener. Includes a streaming-decoder state defect
  we found and fixed, and the stop-decision evidence.
- **Operations:** a CPU word checker, watchdogs, firewall and systemd units.

### 5. Quality gates ([docs/QUALITY_GATES.md](docs/QUALITY_GATES.md))

Each gate targets one failure: runaway or collapse, skipped, repeated or appended text, garbage segments, broken
first words (onset confidence), wrong speaker (identity), mid-session drift, melody regressions, hiss, speech-band
level, pace calibration, and voice likeness. Each has a threshold measured against real failures.

### Results in production, honestly

Scope of the evidence: see "What's measured on what" above.

**What worked**

- The fine-tuned voice rendered long-form sessions in production: raw generation about 5× realtime on an
  A100-40GB and about 3.4× on an A6000.
- First audio, measured honestly:
  - first checked publication, script writing included, was 13.7–17.3 s in four overnight 10–40-minute sessions
    (A100, 10 Sep);
  - the spoken start through the normal app flow (A6000, 13–14 Sep) was 19.8 s and 23.4 s for 5-minute sessions;
  - 40-minute sessions started speaking at 24.4 s in one run and at about 27–29 s in the other three, which missed
    a 25-s target.
- In the SGLang-Omni serving validation, identity against the voice's gold take was 0.94–0.95 (earlier-recipe
  checkpoint). The retrained checkpoint scored 0.82–0.89 against the same take.
- Whole-session word recall was ≥ 0.98, enforced per take.
- In early-September tests, fine-tuned voices had 0 runaway chunks in about 600, against 2.9 % for reference
  clones. That is an observation, not a promise: later long-take tests did expose content failures.

**What failed or is still open** (all written up):

- **fp8 and server-side torch-compile under SGLang-Omni** were faster but broke sentence onsets: 14 of 28 first
  words weak with fp8 and 9 with compile, against 6 of 28 for bf16. They stayed out.
- **The per-frame audio decoder's KV-cache patch** saves 31 % but is not bit-exact. One listening pair slightly preferred stock, and
  the blind test was never concluded. It stays out.
- **LoRA** came out flat, and SGLang-Omni cannot serve adapters.
- **A speaker tag** does not select a speaker: identity 0.28 without a reference.
- **Long rows alone** made the loss rise.
- **Zero-sample joins** made a retrained model collapse into digital silence in up to 79 % of draws. Room-tone joins
  were necessary, but calm sampling still collapsed retrained checkpoints. Forcing one sampling setting onto both
  channels caused omissions; the shipped setting is the native split defaults plus a greedy stop decision.
- **Late-take drift is mitigated, not cured.** Pitch range narrows about 1.4 semitones over 3 minutes, and the base
  model drifts too. The fade is in the generated tokens, not the codec. Inference levers were mostly rejected by ear.
- **Hour-long single takes** were not achievable on this 4B model: 60–72 % recall on 1,500–1,800-word texts.
- **The fine-tune adds about 4.5 dB of hiss**, and it needs its reference clip on long takes: without one, a long
  take ran away and lost the voice (identity 0.17).
- **Reference clones are weaker in German** than in English (recall 0.86–0.96).
- **The original music-bleed screen script was lost** (its rule is documented). `twelve screen` re-implements the
  pause rule and adds a trained music detector. The frame-weighted loss is included as a tested patch but has never
  been trained.

### Quick start for the gates, benchmarks, fine-tuning and serving

```bash
# 0. Requirements: Python 3.12, ffmpeg on PATH. The gates run on CPU or one CUDA GPU; benches use Modal (optional).
pip install -r requirements.txt

# 1. Gate audio you already have
python gates/onset_check.py   --script chunks.txt --out onsets.json take.wav          # first-word quality
python gates/session_screen.py --text script.txt --refs refs/ --out screen.json take.wav # garbage / drift / recall / identity
python gates/screen_verdict.py screen.json
python tools/hiss_flicker_scan.py hiss.json take.wav reference.wav

# 2. Measure the speed levers (Modal, about $1-2 on an A10G)
modal run --detach speed/speedbench_base.py --ref reference.wav

# 3. Fine-tune with the upstream trainer at the pinned commit
git clone https://github.com/OpenMOSS/MOSS-TTS && git -C MOSS-TTS checkout 934d6826
MOSS_TTS_DIR=$PWD/MOSS-TTS DATA_DIR=data OUTPUT_DIR=out bash finetune/run_sft.sh
#    Optional frame-weighted loss: see docs/FINETUNE.md section 4 and finetune/patches/

# 4. Serve: start with serving/systemd/twelve-base.service (one model).
#    For the dual-model service, copy serving/dual/*.example.json to their real names, fill the placeholders,
#    hash every file into manifest.json, and install twelve-dual.service.
```

## Repository map

```
README.md  LICENSE  NOTICE  requirements.txt  pyproject.toml
twelve/     the `twelve` package: engine (load, speak, redraw), text (takes, budgets), check (length, words),
            voices (library + saved), screen (music bleed, likeness), cli, server (OpenAI-style API)
tests/      test_package.py (CPU only: python -m pytest tests/)
docs/
  VOICE_CREATION.md   invent (base model, VoiceGenerator) -> screen (memorization, likeness, blind ear) -> lock in; rights
  FINETUNE.md         recipe, data rules, BF16 trap, sampling history, failed variants, known limits, how to judge a run
  SPEED.md            labelled headline numbers, every lever measured one at a time
  SERVING.md          SGLang-Omni, dual-model GPU sharing, pinned voices, adaptive reference retention, streaming, decoder state, operations
  QUALITY_GATES.md    gates, thresholds, endpoint and insertion checks, denoising, mastering, likeness-audit method
  FINDINGS.md         reusable lessons
finetune/   finetune_args.best.json (exact recipe), rows.example.jsonl, run_sft.sh (calls the upstream trainer)
  patches/    training.patch, prepare_training_patch.py, test_training_patch.py (optional frame-weighted loss)
speed/      moss_speed_patches.py (reversible runtime patches), speedbench_base.py, speedbench_ft.py, patch_smoke.py
serving/
  dual/         serve_dual.py, serve.py, gateway.py, mps_supervisor.py, *.example.json
  overlays/     sitecustomize, shared_pipeline, flashinfer_overlay/_retention, retention_state, stop_sampling,
                cache_privacy, checker_proxy, banked_vocoder, mps_memory, capture_reference
  experiments/  history_attenuation/ (rejected; kept as a negative result)
  checker/      word_check_service.py
  systemd/      twelve-dual (+ MPS drop-in), twelve-base, twelve-word-check, twelve-base-watchdog
  sbin/         twelve-firewall, twelve-register, twelve-base-check, twelve-base-watchdog
gates/      onset_check, session_screen, screen_verdict, session_score, identity_gate, melody, trim_leadin, voice_wpm
audit/      likeness_audit.py (sharded ECAPA audit), build_report.py
tools/      hiss_flicker_scan.py
```

## Credits

- Twelve fine-tunes and serves MOSS-TTS (OpenMOSS, Apache-2.0).
- Audio codec: MOSS-Audio-Tokenizer-v2 (OpenMOSS, Apache-2.0).
- Serving: SGLang-Omni and SGLang (sgl-project), with FlashInfer attention.
- Speech recognition in the gates: Whisper (OpenAI, MIT) via faster-whisper and CTranslate2 (MIT).
- Speaker embeddings: SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`, Apache-2.0).
- Pitch analysis: librosa and Praat via parselmouth.

See [NOTICE](NOTICE) for the attributions and licences. No upstream code is vendored. Runtime patches that mirror
upstream code say so in their headers; `finetune/patches/training.patch` carries upstream context lines.

By [Marvin Salimi](https://github.com/heynomads) ([@Marvin__dario](https://x.com/Marvin__dario)).

Built at ELYND.

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).
