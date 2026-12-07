# Twelve vs the plain model: GPU benchmarks

## 7 Dec 2026: the current engine, one dedicated L40S

**Twelve hears as many words as a careful hand-written loop and renders 7-8x faster.** On an original 8-minute
story in five voices, MOSS's own example code stops at 5 min 28 s every time and loses almost a quarter of the words.
Twelve reads the whole story with 98.8 % of the words heard, at 11.4x real time (8.2-14.3x by voice), where the
per-paragraph loop runs at 1.5x. All 70 takes passed their checks on the first draw.

Raw data: [`tests/results/2026-12-07/`](../tests/results/2026-12-07/). Script: [`tests/gpu_check.py`](../tests/gpu_check.py)
(`prep`, `run --modes twelve_short,raw_whole,raw_paragraphs --skip-checks`, `score`, `summary`).

- **GPU:** one NVIDIA L40S 48 GB (AWS g6e.xlarge, 4 vCPU, eu-central-1, on-demand $2.327/h), nothing else running
  on it. torch 2.9.1+cu128, transformers 5.0.0. twelve-tts at the commit of this release; 16 takes per model call
  (the default on a 40 GB+ card).
- **Model, voices, scoring:** as on 27 Nov below (stock MOSS-TTS Local v1.5 `be7766a6`; Hi-Fi TTS readers 92, 9017,
  11614, 11697, 12787; words by faster-whisper `medium.en` beam 5, which is not Twelve's own checker; voice match =
  ECAPA cosine to the reference clip).

| 1,296-word story, 5 voices | words heard | voice match, last 30 s | length | speed (model time) | peak GPU memory |
|---|---|---|---|---|---|
| MOSS card example (one call) | **77.3 %** (67.1-87.0) | 0.745 | 327.7 s, **cut every time** | 1.44x | 16.6 GB |
| MOSS per paragraph (your own loop) | 98.9 % | 0.868 | complete | 1.48x | 13.1 GB |
| **Twelve** (`twelve say story.txt -v clip.wav`) | **98.8 %** | 0.847 | complete | **11.4x** | 17.0 GB |

- **Cost:** at 11.4x generation speed on a $2.327/h L40S, one hour of speech takes about $0.20 of GPU generation
  time; the whole command with every take checked ran at 6.8x once loaded (57.8 s for 394.8 s), about **$0.35** per
  hour of speech. The same card rented from RunPod (list price $1.09/h, 7 Dec 2026): about **$0.16** per hour
  of speech at the measured speed.
- **A whole command:** `twelve say` on the same story, one voice: 394.8 s of audio in about 68 s wall clock, loading
  and word checks included (5.8x real time end to end; 48-50 s of model time). The very first call after a machine
  starts also reads the 9 GB of weights from disk: on the AWS gp3 volume (125 MB/s baseline) that took 126 s once,
  then 4 s from the cache (raw logs: two fresh `twelve say` processes back to back, 204.7 s then 68.2 s wall). For
  many texts, keep one process (`twelve serve` or the Python API) so the model loads once.
- **Voice match:** Twelve's takes match the reference slightly less than the per-paragraph loop at the end (0.847
  vs 0.868, as on 27 Nov: 0.831 vs 0.857); both are far above the single call (0.745).
- **Pause tags and invented voices:** a text with `[pause 3s]` and `[pause]` came out with 3.04 s and 1.50 s
  silences, never spoken; with no voice given, the first take's voice was kept to the end; all takes passed.

---

## 27 Nov 2026: first GPU benchmark (earlier engine: one take per call, A10)

**What Twelve adds, measured:** on an 8-minute text, MOSS's own example code stops at 5 min 28 s, loses a fifth of
the words, and its voice drifts away from the reference by the end. Twelve reads the whole text, keeps the voice,
and needs 3.5 GB less GPU memory. Against a careful hand-written paragraph loop, Twelve is equal on these tests:
its checks and redraws are insurance, and in 289 generations nothing failed that they had to catch.

Raw data: [`tests/results/2026-11-27/`](../tests/results/2026-11-27/). Script: [`tests/gpu_check.py`](../tests/gpu_check.py).

### Setup

- **GPU:** one NVIDIA A10, 24 GB (Lambda), torch 2.9.1+cu128, transformers 5.0.0.
- **Model:** MOSS-TTS Local v1.5 at `be7766a6`, codec MOSS-Audio-Tokenizer-v2 at `f6e20e54`, both unchanged.
- **Voices:** five Hi-Fi TTS readers (NVIDIA, CC BY 4.0): 92 and 9017 from the clean set; 11614, 11697 and 12787
  from the "other" set. Each reference is 18–20 s from the test split.
- **Texts:** original texts written for this test, in [`tests/long_texts/`](../tests/long_texts/) and
  [`tests/long_texts_xl/`](../tests/long_texts_xl/).
- **Scoring:**
  - Words heard: faster-whisper `medium.en`, beam 5. Twelve's own check uses `small.en`, so Twelve is not graded
    by the tool it redraws against. Recall = the share of script words heard, in order.
  - Voice match: ECAPA cosine to the reference clip over the first 60 s, plus every 30-s window.
- **Modes, same voice clip and seed:**
  - **MOSS card example:** one `generate()` call for the whole text, `max_new_tokens=4096`, card sampling.
  - **MOSS per paragraph:** the card's settings, one call per paragraph, joined. You write this loop yourself.
  - **Twelve:** `Twelve().speak(text, voice=clip)`.

### Long text: an original 1,296-word story, 5 voices

| | words heard | missing words (5 renders) | voice match | weakest 30 s | last 30 s | length | peak GPU memory |
|---|---|---|---|---|---|---|---|
| MOSS card example | **80.9 %** (71.6–95.3) | **1,236** | 0.803 | **0.670** | **0.680** | 328 s, **cut every time** | **16.6 GB** |
| MOSS per paragraph | 98.9 % | 69 | 0.872 | 0.807 | 0.857 | 411 s | 13.1 GB |
| Twelve, 330-word takes | 98.7 % | 82 | 0.850 | 0.781 | 0.837 | 418 s | 13.6 GB |
| **Twelve, 120-word takes (default)** | **98.8 %** | 75 | **0.873** | 0.788 | 0.831 | 410 s | 13.1 GB |

- The card example's 4096-frame budget is 327.7 s of audio. Every render of the 8-minute story stopped there,
  mid-story. The missing words are its last third.
- Its voice match fell from 0.80 to 0.68 by the last 30 s: one long call drifts away from the reference.
- 120-word takes held the voice better than 330-word takes (0.873 vs 0.850) at the same word accuracy, so 120 is the
  default from this run on.

## Short texts: two ~340-word texts, 2 voices (an earlier round, Twelve at 330-word takes)

| | words heard | voice match | last 30 s | peak GPU memory |
|---|---|---|---|---|
| MOSS card example | 98.2 % | 0.857 | 0.815 | 14.2 GB |
| MOSS per paragraph | 98.7 % | 0.895 | 0.898 | 13.0 GB |
| Twelve, 330-word takes | 98.4 % | 0.848 | 0.861 | 13.5 GB |

- On texts this short (about 2 minutes), the card example fits inside its budget and does fine.
- Twelve's long takes matched the voice less well than per-paragraph calls. That finding led to the 120-word default.

## Failures caught

- **No runaway and no early stop** in any of 113 Twelve takes or 176 plain-model calls, across both rounds.
- Twelve's redraw path therefore never fired. The card example's cuts come from its frame budget, not from runaways.
- Earlier production tests saw runaways in 2.9 % of reference-clone chunks
  ([`QUALITY_GATES.md`](QUALITY_GATES.md)). Showing the safety net at work needs a larger sample than this one.

## Other measurements

- **Memory:** 12.6 GB right after loading. Peak 13.1–13.6 GB while Twelve renders, against 16.6 GB for the card
  example's single long call. 16 GB cards should fit Twelve; not yet tested on one.
- **Speed:** about 1.55× real time on the A10 in every mode (the card example 1.31× on long texts). The model loads
  in 5.5 s once downloaded.
- **Full-sequence codec decode vs the processor's 8-s chunks:** the same audio for practical purposes (correlation
  0.99995, SNR 39.6 dB, same length), decoded in 0.52 s instead of 1.17 s for 56 s of audio.
- **Loading example:** the old form (hub id plus `revision`) fails with "Unrecognized model in
  OpenMOSS-Team/MOSS-Audio-Tokenizer-v2". The pinned-local-folder form Twelve uses loads.
- **Dependencies:** the card's path-based reference makes MOSS read the clip with torchaudio, which needs torchcodec
  and FFmpeg libraries. Twelve reads clips with soundfile and does not need either.

## Not tested yet

- A real 16 GB or 24 GB consumer card, Apple silicon, and non-English text.
- A blind listening test.

A correction: commit "Default takes of about 120 words" says 98 takes. The long round had 105 Twelve takes and
150 plain-model calls.
