# Quality gates

Autoregressive TTS fails in specific, repeatable ways: it runs away, collapses into silence, skips text, repeats
text, keeps talking after the script ends, switches speaker, breaks the first word of a sentence, flattens over
minutes, and adds hiss. Each gate below targets one of those failures and has a threshold we measured against real
failures. None of them replaces a listening test. They decide what a human listens to, and what never reaches a
listener. Thresholds were set on voice A and other internal voices, mostly calm long-form English; dates are 2026.

**Built into the `twelve` tool (every take, automatically):** length cap 3.2 frames per character and a runaway
above 0.20 s of audio per character (`--slow`: 4.0 and 0.27); a skipped phrase (3 or more script words missing in
a row) fails, and so does recall under 95 % (healthy takes read 0.96-0.99 on small.en and medium.en alike, every miss
an isolated word: benchmark of 7 Dec 2026; the production 0.98 line assumes its own checker and a near-reading
tolerance), one misheard word never fails a take, and a failing take is re-heard at beam 5 with a voice-activity
filter before it is failed; a missing meaning word (not, no, never, without, numbers, left/right, inhale/exhale)
always fails; the check runs on the GPU when there is one; more than 1.35x the script's words heard
(at least 3 extra) fails; more than 2 words heard after the script's last word fails (a word-level ending check, not
production's audio-level one); five draws per take, the best kept if none passes (`Result.passed` says so); a later
take 1.25x faster than the one before it (and at least 150 wpm) gets one rival draw; every take is faded in and out;
pause tags become silence. The other gates in the table are separate tools for screening finished sessions.

**By language.** The word check can only be as strict as the recogniser is good in that language. Outside English it
runs Whisper large-v3 on the GPU (small heard healthy Hindi at 0.79-0.82, large-v3 at 0.95-0.98). Calibrated on
7 Dec 2026 on voices the model invented in each of the 31 languages (2 per language, a second round for 6):

| languages | recall floor | a skipped phrase is | healthy takes read |
|---|---|---|---|
| English | 95 % | 3 words in a row | 0.97-1.00 |
| most others (German, French, Spanish, Italian, Portuguese, Dutch, Polish, Russian, Swedish, Danish, Czech, Korean, Turkish, Malay, Romanian, Finnish, Greek, Hungarian, Vietnamese) | 92 % | 3 words | 0.94-1.00 (Romanian, Greek 0.94: the recogniser's spellings) |
| Chinese, Cantonese, Japanese, Thai | 93 % | 6 characters | 0.94-1.00 (Cantonese heard as Cantonese, `yue`) |
| Arabic, Hindi, Hebrew, Persian | 80 % | 4 words | 0.76-0.98 |
| Swahili, Tagalog, Macedonian | 55 % | 6 words | 0.56-0.95 (Whisper writes Macedonian with Bulgarian spellings) |

In the last row the check catches skipped phrases and runaways, not single words.

| Gate | Catches | Tool | Threshold |
|---|---|---|---|
| Length / runaway | never-stop, doubling, silence collapse | request cap + duration check | `max_new_tokens = chars × 3.2 + 32` (65 wpm; more for slower voices); reject > 0.20 s of audio per input character |
| Word coverage | skipped or garbled text | `serving/checker/word_check_service.py`, `gates/session_screen.py --text` | reject when recall < 0.98 and ≥ 2 words unmatched (after a beam-5 re-check) |
| Insertions / repeats | repeated text, replays, run-ons | ASR word count, Levenshtein alignment | reject ASR words > 1.35 × script words; count insertions, not just recall |
| Endpoint | a "postlude" after the last word | final-tail check | the final expected word is verified and nothing is recognized after it |
| Garbage segments | roar, hum, babble, noise | `gates/session_screen.py` | spectral flatness (0–4 kHz) > 0.30, or < 0.5 words/s over > 5 s |
| Onsets | broken first words | `gates/onset_check.py` | first-word Whisper confidence; weak < 0.5; compare within a run |
| Identity | wrong speaker | `gates/identity_gate.py`, `session_score.py`, `session_screen.py --refs` | ECAPA cosine ≥ 0.9 vs the voice's gold take (same scorer) |
| Speaker drift | a voice that sounds recorded on another day, mid-session | `gates/session_screen.py` | drift share = segments < 0.55 cosine to the session median |
| Melody | flat or monotone delivery | `gates/melody.py` | regression alarm (F0 std, travel); optional re-draw gate on a take's last 20 s; never a pass |
| Hiss / rustle | noise under speech | `tools/hiss_flicker_scan.py` | 6–12 kHz minus 0.3–3 kHz in voiced frames; compare against the reference |
| Speech-band level | a voice that reads loud in LUFS but sounds quiet | band RMS | measure 200 Hz–4 kHz (or 300–4000 Hz), not only integrated LUFS |
| Pace | sessions running long or short | `gates/voice_wpm.py` | per-voice WPM so durations land within ±15 % |
| Likeness | sounding like a real person | `audit/likeness_audit.py` | ≥ 0.70 do not ship; 0.55–0.70 blind review; < 0.55 clear |

## Length and runaway

- **Two runaway modes.**
  - Never-stop: generation continues to the cap with noise, hum, babble or hiss. A 172-character chunk produced
    46.6 s: correct speech for 22 s, then digital silence, a loud low hum, a burst of babble, then hiss.
  - Silence collapse: a retrained checkpoint ends a take in exact zeros (`FINETUNE.md` §6.1).
  - And the opposite: native stop sampling can end a take far too early (46.8 s, recall 0.26). The greedy stop
    decision fixed it (`SERVING.md` §2).
- **Cap every request**, so a runaway costs about 7 s of GPU time instead of a minute.
- **Flag any chunk above 0.20 s of audio per character.** Healthy slow speech sits at about 0.15–0.175; a cap-bound
  collapse lands at about 0.208.
- **Calibrate the tokens-per-character factor** to the voice's pace, so a correct slow take is never truncated:
  - **3.2 for a 65-wpm voice** (voice A). A flat 2.6 truncated healthy 65-wpm takes.
  - **3.4 for a 51-wpm voice** (a second internal voice consumed 2.66 frames per character and lost its last four
    words under a 2.6 cap).
- **On failure, re-draw with a neighbouring seed** (three attempts; five for checkpoints with about 25 % failing
  draws).
  - Re-rendering with the **same** seed reproduced clean audio in some cases and the same failure in others. Seed
    determinism only holds for an identical batch context.
- **A digital-silence gap inside an otherwise clean render is not, on its own, a garbage marker.** Do not trim on
  it.

Measured rates (A100-40GB, SGLang default sampling, early September):

- reference-cloned voices: **2.9 %** of 3,807 chunks hit the cap, and 29 % of sessions had at least one;
- voice-baked fine-tunes: **0 of about 600 chunks** in the same period. That is an observation, not a promise: later
  long-take tests exposed content failures on fine-tunes too;
- a duration-only guard missed 2–30-s roar tails; a per-chunk content check (transcribe or classify each chunk,
  then re-render) caught them.

## Word coverage, insertions and endings

- Recall is a difflib word-sequence match between the normalized script and the Whisper transcript.
- **Recall alone is misleading.** One take read all 406 requested words and then replayed earlier material: 100 %
  recall, 233 inserted words, a 57 % word error rate. Align with Levenshtein and count substitutions, deletions and
  insertions separately.
- **Over-coverage passes recall.** MOSS occasionally reads the whole text twice. Reject when ASR words exceed
  about 1.35 × script words.
- **Check the ending.** A take must end on its final expected word, verified, with nothing recognized after it.
  Hold a prefix with a detected postlude before publication, and hold unverified trailing audio until the final
  check. A screen that tolerated up to five inserted words passed a take with a real five-word postlude.
- The live rule: reject when recall is below 0.98 **and** at least two reference words are unmatched, after a
  stronger beam-5 re-check of the same audio. One unmatched word is tolerated: names and rare words are often
  recognizer errors, so do not reject over them.
- **Re-check the same audio before blaming synthesis.** Targeted re-transcription recovered several apparent
  omissions as recognizer errors. Bounded windows work: at most two per take, 8 words (up to 16 for a longer apparent
  gap) inside a crop of at most 24 s, with unique outer anchors and consistent timing. Treat regional spellings as
  equal ("center"/"centre"), never homophones ("finally"/"finely").
- **The recognizer can be wrong on identical audio.** The same generated tokens decoded through two code paths
  gave waveforms with a correlation of 0.99998854, yet one transcript scored 90.5 % and the other 99.5 %.
- **Two recognizers from the same family can share errors.** Use them to recover words, not to certify a take.
  Voice-activity detection discarded almost all of one bass-heavy voice; it was rejected as a check.
- **Save the transcripts before any alignment step,** so an alignment failure cannot discard a finished audit.
- Long single takes sometimes **skip text**: one dropped about 53 words mid-take with no cap involved. A
  coverage-gated re-draw is mandatory for long takes.
- The checker can fail. Unreachable checkers returned null recall while a "no rejections recorded" flag still
  read green. **A missing checker is a failure, not a pass.**

### Multilingual pitfalls

An English-tuned checker silently mis-scores other languages. What we found when we moved beyond English:

- prompts pinned to English: the checker request, the warm-up and the script-rewriting prompt all asked for English;
- ASCII-only word matching (`[a-z]+`, as in `serving/checker/word_check_service.py`) breaks words with umlauts and
  accents;
- language codes built from the first two letters of the language name gave `ge` and `sp` instead of `de` and `es`;
- an English-only recognizer model behind the checker;
- duration calibration limited to English.

Run the recognizer in the session's language, match on Unicode words, map language codes explicitly, and
re-qualify every threshold per language.

## Garbage segments, speaker drift, clean windows (`gates/session_screen.py`, `gates/screen_verdict.py`)

- **Segments** are speech runs split by ≥ 1.2 s of audio 40 dB below the file's loud level.
- **Per segment:** spectral flatness, Whisper words and word probabilities, an ECAPA embedding.
- **Garbage:** flatness > 0.30, or fewer than 0.5 words/s over more than 5 s.
- **Drift share:** the fraction of segments whose embedding sits below 0.55 cosine from the session median. The
  minimum consecutive-segment cosine shows *where* a voice jumps.
- **Clean window:** the best 60-s window after 0:30 with ≥ 65 % speech, no garbage and no silence over 15 s. Use it
  to pick what a human listens to.
- **Verdicts per voice and language:**
  - READY = no garbage, drift ≤ 0.05, weak-onset share ≤ 0.05, a clean window in every session;
  - LISTEN = garbage only in sessions of 15 minutes or more, drift ≤ 0.15, weak ≤ 0.10;
  - OUT = everything else.
- **Limits.** ECAPA suppresses within-speaker variation, so it is partly deaf to audible drift. One selection method
  raised the consistency cosine from 0.62 to 0.72, and listeners still rejected it: the sentences did not sound like
  they belonged together. The screen also cannot hear melody: a shared two-voice checkpoint passed every machine
  check and was rejected by ear as monotone.

## Onsets (`gates/onset_check.py`)

- **The metric** (v3) is Whisper's per-word confidence of each sentence's first word, after aligning the expected
  words to the transcript.
- **It quantified what listeners heard.** In one render the bf16 server scored 0.718 mean, with 6 of 28 first words
  below 0.5; fp8 scored 0.534 with 14 weak. Other words scored 0.93–0.95 in every arm.
- **It is a lower bound.** Listeners confirmed the flagged sentences were audibly bad, but the metric caught only
  about half of the onsets they heard as broken.
- **Compare within one run.** Identical default settings ranged 0.50–0.88 mean and 2–13 weak of 28 across runs.
- **Do not score trimmed audio.** A hard cut lowers confidence even when the word's samples are untouched; a spoken
  lead-in raises it through language context. A "So." lead-in looked like a fix (0.98) and turned out to be an ASR
  artefact.

What actually moves onsets:

- fewer cold starts: paragraph or long-take units instead of single sentences, worth +0.16–0.25 at zero cost;
- one seed per session;
- session-level best-of-2 by onset score, if needed.

Mixing seeds sentence by sentence makes a session sound as if recorded on different days.

## Identity (`gates/identity_gate.py`, `gates/session_score.py`)

- ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`) cosine against the voice's **gold take**: a clean, approved
  ~30-s recording of exactly the voice you mean to ship.
- **Gate every clip before a human hears it.** One listening round was invalidated because a bench rendered a
  fine-tune with another voice's reference. The listener did not recognize the voice, and the voice-print agreed.
- **Bands seen in practice** (whole-clip scorer):
  - same speaker: 0.94–0.96;
  - wrong reference or no reference (on older fine-tune classes): 0.09–0.30;
  - reference clones of a catalogue voice: mostly 0.83–0.93, with some drifting to 0.40–0.79.
- **Scores are scorer-relative.** Speech-gated windows score about 0.1–0.2 lower than whole-clip embeddings for the
  same audio. Calibrate the threshold with the scorer you gate with.
- `session_score.py` averages three one-minute windows at 15 %, 50 % and 85 % of a session, so late drift counts.

## Melody (`gates/melody.py`)

- **Measures:** F0 standard deviation in semitones, and melody travel (semitones of pitch movement per 10 s of
  voiced speech: YIN, fmax 200 Hz, 9-frame median). `--window 30` gives the curve over a take.
- **Good for:** it ranked the clip listeners called fast and monotone last (F0 std 1.73 st against 2.69 for the
  reference take), and it showed the late-take flattening and the retrain that removed the pitch rise.
- **An optional re-draw gate:** re-draw a take once when the pitch spread of its last 20 s falls below **0.75 ×** that
  of its first 20 s (first take exempt). In the session where we used it, it re-drew about 1 in 4 takes, and the
  chosen takes ended as lively as they started (end/start spread 0.80–1.55). At 0.65 it fires on about 11 % of
  takes. We kept it **off** in production for cost: each re-draw adds GPU work and delays the whole file.
- **Not good for:** it is not a measure of "soul". Renders that matched the reference take's pitch statistics were
  still heard as monotone. Use it to catch regressions, never to approve.
- **Window by generated-speech time,** not file time. A delivered file can be almost half inserted silence; binning
  by file time reported a 50 % melody collapse that did not exist.

## Hiss, rustle and denoising (`tools/hiss_flicker_scan.py`)

- **What the scan measures:** 6–12 kHz energy relative to 0.3–3 kHz energy **in voiced frames**, plus "flicks" (fast
  4–10 kHz level jumps) and 12.5-Hz frame flutter.
- **Measure under speech, not in pauses.** An earlier broadband "quietest 10 % of frames" noise floor was blind to
  the hiss and inverted the ear's ranking. A band metric in the quietest 20 % of frames (3–7 kHz, reject above
  about −60 dB) worked for pick-the-cleanest-take selection.
- **Denoise the output, never the reference, with a neural denoiser and a guard.**
  - RNNoise (ffmpeg `arnndn` with a public-domain RNNoise model) on the finished audio removed about 11.5 dB of
    noise in pauses across every band while keeping the speech bands within 0.3 dB (measured on a clone through the
    gain, 150 Hz high-pass and limiter chain), and was approved by ear.
  - Guard it: measure the 300–4000 Hz speech band before and after the filter alone, and **skip denoising when the
    voice loses more than 1.5 dB**. RNNoise dimmed one very soft, breathy voice by 4 dB in that band; other voices
    stayed within 0.7 dB. Decide once per voice on a preview and cache the decision.
  - Known trait: it softens the first ~100 ms of speech after a long gap (−2 to −3 dB at sentence starts after 6-s
    pauses). If that is ever audible, use a look-ahead gate, not a stronger model.
- **What not to do:**
  - **Spectral subtraction on a reference muffles the voice.** Every ffmpeg denoiser in a six-step ladder (`afftdn`
    at three strengths, `anlmdn`, `agate`, a high-pass) lowered the render's spectral centroid from 2,289 Hz to
    1,020–1,885 Hz.
  - **Cleaning a recording before cloning changes who the clone sounds like.** On a real recording, DeepFilterNet3,
    WPE + DeepFilterNet3 and another speech enhancer each changed the clone's identity in blind tests; a
    noise-gate removed low voice energy (−2.7 dB below 150 Hz). Keep the recording as spoken.
  - **Light `afftdn` on the output** (`nr=10:nf=-30`, approved by ear on designed voices in late August) only
    removes high-band hiss. On a clone whose noise was low and low-mid room tone, it removed about 3 dB of hiss and
    nothing else.
- Denoise the take you approved; do not re-render a substitute.

## Mastering and level

Integrated loudness (LUFS) can hide a voice that is hard to hear. What we did, in order:

1. **Early September: constant gain only.** Fine-tunes rendered about 2 dB quieter than reference clones. Each
   session got one constant gain to −16 LUFS with a −1.5 dBTP ceiling and a +6 dB cap, no dynamics, so a broken
   render is never blown up and nothing pumps at pause boundaries.
2. **Streaming (11 Sep):** a fixed +1.5 dB gain and a limiter at about −1.5 dBFS, so nothing waits for whole-file
   normalization.
3. **Phone listening (mid-September) showed a speech-band deficit that LUFS hid.** About 98 % of one raw passage's
   energy sat between 50 and 100 Hz (strongest at 70 Hz). Measured with identical two-pole 200 Hz high-pass and
   4 kHz low-pass filters, its speech band was −37.7 dB against −25.3 dB for a comparison voice. One processed
   version read **louder** in LUFS than the comparison voice and was still 6.6 dB quieter in that band.
4. **The accepted chain: a 4th-order 150 Hz high-pass, a fixed gain, and a fixed limiter.**

   ```text
   highpass=f=150:t=q:w=0.541196,highpass=f=150:t=q:w=1.306563,
   volume=24.5dB,alimiter=limit=0.668344:level=false:latency=true
   ```

   - The two cascaded biquads make a 4th-order Butterworth high-pass. It keeps the attenuation at 70 Hz while
     leaving the voice's body almost untouched: −3.0 dB at 150 Hz, −0.4 dB at 200 Hz, flat from 300 Hz.
   - The +24.5 dB is for raw sessions of this voice; an already mastered preview needed +7.36 dB. Calibrate the gain
     per voice against the speech band, not LUFS.
   - The limiter ceiling is 0.668 (about −3.5 dBFS). Results: −13.7 to −14.9 LUFS, true peaks of −1.8 dBTP or lower,
     no clipped samples.
   - A broader version (a −24 dB bass shelf, high-pass, compressor, +29 dB and a limiter) matched the speech band
     too, but it cut 15.7 dB at 150 Hz, into the body of the voice, and its limiter worked hard (median 3.8 dB of
     reduction). The listener preferred the gentler chain.

So the early "constant gain, capped at +6 dB, never dynamic processing" rule held for matching takes in early
September. The delivery chain that was accepted later uses a large fixed gain and a fixed limiter. Whichever you
use, check the 200 Hz–4 kHz band, not only LUFS.

Export listening files from the float originals. An int16 screening copy clamps float values above unity (one
long take had 516 such samples) and must not become the file people listen to.

## Pace (`gates/voice_wpm.py`)

- MOSS reads at the reference's pace and its own corpus pace, not at the writer's assumed rate.
- Sessions ran 0.73–1.01 of target at 5 minutes and 1.26–1.61 at 20 minutes before calibration.
- Fix it per voice: `VOICE_WPM = default_wpm / mean(duration ratio over 10/15/20-min sessions)`.
- Budget narration and authored rests separately. A balanced long session landed at about 68 effective wpm after
  rests.
- The accepted tolerance is ±15 %.
- Later, a duration planner predicted every session before synthesis from the actual take planner: a nominal 10.5
  words per sentence, 0.46 s per word, a 5.7-s mean sentence rest, and an empirical speech band of 0.36–0.46 s per
  word up to 5 minutes (0.36–0.56 for longer sessions). The whole predicted interval had to fit ±15 %, with at most
  one writer correction; speech was never cropped, sped up or padded to hide a duration error.
- An in-process end-to-end calibration (writer → render, three WPM settings, pick the one whose estimated session is
  closest to target) depended on the application's writer and is not included.

## Lead-in trimming (`gates/trim_leadin.py`)

- **Production:** a short warm-up sentence absorbs the cold start. It is cut between the checker's two word
  timestamps, at the midpoint of the gap, bounded, and only when the warm-up was actually heard (≥ 60 % of its words
  in order); otherwise the take is re-drawn. Both sides of the boundary must align; never count recognized words to
  find it (a dropped first warm-up word once moved the cut into the narration).
- **Offline:** for audio without a checker, cut inside the pause (the last ≥ 80 ms quiet run before the first word,
  minus a 250 ms margin, with a 30 ms fade-in).
- **Never cut at an ASR word-start timestamp.** It shaves off the first consonant.
- A pause-guessing cut once removed half of the first real clause. Only word timing knows where the warm-up ends.
- **Lab renderers must use the production cut,** or they show defects production does not have, and can hide ones
  it does.

## Session screening at scale

- `session_screen.py` + `screen_verdict.py` screen a whole render batch in parallel GPU containers.
- Our final test: 208 sessions (43 reference-cloned voices plus fine-tunes, 3 languages, 5–20 minutes). The 172
  reference-clone sessions rendered in 36 GPU-minutes on one A100-40GB; the whole test cost about $8.10 of GPU time
  and was scored overnight.
- The machine verdicts matched what listeners flagged: a roar like an aircraft cabin, a style change, several
  speakers in one session, and unclear first words.

## Likeness audit: the method (`audit/`)

- **Question:** does any of our voices sound like a real, identifiable person?
- **Embedding:** ECAPA-TDNN on the first 12 s of every clip (192-dim, L2-normalized); cosine for every candidate ×
  reference pair. References are sharded across GPU containers, so tens of thousands finish in one detached run.

| Cosine | Reading | Action |
|---|---|---|
| **≥ 0.70** | same-speaker class (a voice-print positive) | do not ship; pull it |
| **0.55–0.70** | borderline | blind human A/B, then decide. We additionally pulled anything ≥ 0.60 from the catalogue |
| **< 0.55** | clear | none (0.40–0.55 = similar voice type; < 0.40 = clearly different) |

Lessons:

- **A zero-pair run reads as "clean".** A first version timed out after about 75 references and produced no pairs.
  The audit now refuses to report without embeddings, and it prints the pair count.
- **Results:**
  - The audit caught a licensed third-party stock voice at 0.730 against a public figure; it was swapped out the
    same day.
  - It flagged three base-model "discovery" voices at **0.72–0.76** against real narrators; they were quarantined.
  - One fine-tuned voice landed at 0.658: below the same-speaker line, above our own 0.60 removal rule, so it was
    held.
- **Limits.**
  - The audit only detects people in your reference set.
  - A high cosine is a strong flag, not legal proof.
  - ECAPA is partly deaf to audible similarity, so a blind human "sounds different" check is part of the gate.
  - See `VOICE_CREATION.md` for the memorization screen that must run first.
- **Data.** This repo ships no references, no results and no names. Use reference recordings you are entitled to
  process.
