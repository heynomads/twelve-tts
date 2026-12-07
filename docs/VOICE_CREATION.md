# Create voices from scratch

**Invent a voice, screen it against real people, then lock it in.**

Most voice cloning starts from someone's recording. Twelve also starts from nothing. With no reference clip, the
public MOSS-TTS base model invents a speaker, so it works as a voice generator; MOSS-VoiceGenerator designs one
from a typed description. The hard part is not inventing a voice. It is being able to say the voice is new and
not a copy of a real person the model memorized, and then keeping it stable across hours of speech. This page is
the pipeline for both, with the numbers from running it on 330 invented voices.

```
invent ──────────────> screen for memorization ──> screen for likeness ──> blind "sounds different" ──> lock it in
(public base, no ref;    (music bleed,               (ECAPA vs a             check (human, blind)       (reference take on the
 or VoiceGenerator)       near-duplicates)            reference pool)                                    base, or a fine-tune)
```

**Invent and clone on the public base model. Lock in with a fine-tune.** Every invention run behind the numbers on
this page used the base model. A fine-tune is not a voice generator: it mostly speaks its own baked voice (§1.2).

It is general-purpose. Personas cover narrators, characters, assistants, audiobook readers and calm guides alike.
Nothing here depends on slow or calm speech.

## 1. Invent

### 1.1 On the public base model, with no reference

On the base model (`MOSS-TTS-Local-Transformer-v1.5`), run on the transformers path with sampling on
(`model.generate(do_sample=True)`), each call without a reference draws a new speaker. That is the generator. Keep
each candidate's **first good take**: it becomes the voice's anchor (§5).

One caveat on the serving path: in one SGLang-Omni check, an unreferenced request to the base model leaned toward
a single default-sounding speaker (median F0 about 101 Hz). Run discovery on the transformers path and measure the
diversity you get (ECAPA de-duplication below).

### 1.2 Fine-tunes are not voice generators

What a fine-tune does without a reference depends on its class. None of them is a reliable generator:

- **A single-voice v1.5 fine-tune with no reference mostly speaks its own baked voice**: identity 0.92 against its
  gold take on short chunks, and 0.775–0.89 on short unreferenced probes (voice A, early September).
- **A long unreferenced take on that same fine-tune ran away** (147 s for 67 words) and lost the voice (identity
  0.17). On long takes, always pass the voice's own reference.
- **A reference on a fine-tune is pulled toward the baked voice.** Other voices' references rendered on voice A's
  checkpoint were heard as too close to voice A or noticeably deeper. Clone on the base model, never on another
  voice's fine-tune.
- Older classes behave differently again:
  - a v1-class single-voice fine-tune with no reference spoke an unrelated voice (0.12 against its gold take);
  - a reference-conditioned fine-tune without its reference drew a new speaker every sentence (within-session
    voice-print cosine about 0.15; 0.57–0.62 with a fixed reference);
  - a two-voice fine-tune given only a speaker tag drew a new speaker in nearly every chunk (identity 0.28 / 0.25,
    chunk-to-chunk cosine 0.09 / 0.07; 0.83 / 0.89 with the voice's reference).

### 1.3 From a typed description: MOSS-VoiceGenerator

MOSS-VoiceGenerator (OpenMOSS, 2.1B parameters, Apache-2.0, public on Hugging Face) designs a voice from a typed
description alone. It takes text and an instruction, no reference audio. Use a designed take as the anchor
reference for the base model (§5.1) or as the seed of a fine-tune corpus (§5.3).

What we measured on 28 August 2026, on short lines of about 15 s (capability tests, not graded at session length):

- **Load it exactly like the official app, with `normalize_inputs=True`.** Without it, 12 draws of an explicit
  "deep male" brief never went below 164 Hz. With it, the instruction steers pitch: from 102 Hz to 212 Hz across
  contrasting briefs.
- **Temperature 1.5 plus seed harvesting reaches genuinely deep voices.** The 102 Hz draw only appeared at 1.5.
  The model centres around 150 Hz, so deep voices are rare draws: about 2 in 12 seeds per deep-male brief landed
  below 140 Hz. Harvest many seeds and keep the lowest F0.
- **Gate audio fidelity.** Reject draws whose spectral rolloff is below 7 kHz: they sound like a cheap phone
  recording. Deep **and** clean came out at about **1 in 16** draws per brief.
- Words were intelligible (word gate 97–100 %). Four short lines cost about $0.50 on an A10.
- A typed description does not prove the voice belongs to no one. The same screens (§2–4) apply.

**In the tool (7 Dec 2026): `twelve design "<description>" [--save NAME]`** and `twelve say text.txt --design "..."`.
It loads VoiceGenerator as above, draws 8 candidates of a neutral 15-s passage in one batch, and checks each: length,
words (speech recognition), fidelity (the 28 Aug measure: median 95 % spectral rolloff of the magnitude spectrum over
all frames, at least 7 kHz; an 85 % power rolloff sits near 1 kHz for any speech and rejects everything), music or a
tonal hum in the pauses, and likeness against 6,692 public speakers in 17 languages (≥ 0.60 dropped). Measured on one NVIDIA L4:
six English and Chinese briefs x 6 draws gave 1-4 passing voices each (ferry captain 1, commentator 1, radio host 2,
doctor 3, grandmother 3, Chinese teacher 4); pitch from 71 Hz to 366 Hz; about 10 s for six candidates. German and
Spanish text through VoiceGenerator was 21-94 % intelligible, so `twelve design` refuses other languages and points
to `twelve invent --language X`. The designed ferry captain then read an 8-minute story with the base model: 14
takes, 1 redraw, ECAPA 0.84 to the designed clip in the first 30 s and 0.78 in the last. Raw data:
`tests/results/2026-12-07-design/`.

### 1.4 Steering what you get

- **Personas beat adjectives.** A character or scenario description ("a retired ferry captain telling a story to
  his grandchildren") produces distinct voices. Piles of adjectives converge on the same few voices and render
  too fast.
- **Pace.** On the transformers discovery path, putting pace in the instruction explicitly ("speaks slowly, with
  long relaxed pauses") worked better than burying it inside a persona; phrase slowness expressively, or it
  flattens the melody. Once a voice has a reference, the reference sets the pace; instructions did not change pace
  measurably under SGLang-Omni (`FINDINGS.md`).
- **Language.** Set the language tag, and render each candidate in the language it will speak. Cross-language
  rendering lowers identity noticeably and carries an accent.
- **Pronunciation.** Wrap IPA in `/slashes/` inside the text, with the language tag set (generate it with
  `espeak-ng --ipa=3` and check that umlauts survive). It fixes gross mispronunciation, not accent. Use it for
  single words: whole-paragraph IPA failed badly in German.

### 1.5 Volume and guards

- Generate far more candidates than you need, and let screens and ears filter. We generated **330 discovery voices**
  in two rounds across English, German and Spanish (110 per language).
- A small curated round, about 8 candidates, cost about $10 of GPU time.

Each candidate take passes the standard guards before anyone listens:

- a duration window;
- a repetition guard (ASR words ≤ 1.35 × script words);
- coverage ≥ 0.85;
- no silent gap over 12 s;
- a hiss floor;
- an F0 band for the batch (for example, reject draws below 120 Hz in a batch meant to be female voices);
- ECAPA de-duplication: drop any candidate above 0.86 cosine to one already kept.

## 2. Screen for memorization

A generative TTS model trained on real recordings can reproduce one: a real narrator, sometimes with the music bed
behind them. We measured it.

- **Rule:** in the quiet (non-speech) parts of a candidate take, flag **spectral flatness < 0.05 AND 80–2000 Hz
  energy > −55 dB**. That is tonal, musical energy where there should be room tone. Synthetic speech has no reason
  to put music under itself; a memorized training recording does.
- **Result on 330 discovery voices: 17 % (58) showed tonal or music bleed.** (Not reproduced since: the script
  was lost, see below. On 27 Nov 2026, the re-implemented screen plus a trained music detector flagged 3 of 200
  English draws made with different prompts.)

| Language | Flagged |
|---|---|
| English | 15 of 110 |
| German | 11 of 110 |
| Spanish | **32 of 110 (29 %)** |

- Every flagged voice is quarantined. A music-bleed voice is three problems at once: the narrator's recording, the
  music's copyright, and the narrator's likeness.
- **This screen is necessary, not sufficient.** It only catches memorization you can hear as music. A voice that
  memorized a narrator recorded in a quiet room passes it. That is why §3 and §4 follow.
- Memorization also surfaced elsewhere. A fine-tuned checkpoint at low sampling temperature looped late in a long
  take into **memorized material**: a public-service announcement with a web address, never in the script. Loops
  and runaways are a memorization channel; treat their content as a red flag, not just a length failure.
- If you hold the training recordings (for your own fine-tune corpus), also run a near-duplicate check of
  candidate audio against them. For the public base model you do not; the likeness screen is the proxy.

The original screening script was lost with a temporary working folder. The rule above is its full decision
logic. The exact frame size and the "quiet parts" selector were not recorded; re-derive and re-validate them on a
few known-clean and known-bleed takes before trusting a re-implementation.

## 3. Screen for likeness

Embed every surviving candidate with ECAPA-TDNN and compare it against a large pool of public reference speakers
(`audit/likeness_audit.py`, method in `QUALITY_GATES.md`):

| Cosine to the nearest reference | Action |
|---|---|
| **≥ 0.70**, same-speaker class | out. Never ship |
| **0.55–0.70** | blind human review (§4). We also pulled anything ≥ 0.60 from the catalogue |
| **< 0.55** | clear on this screen |

**The base model reproduced real narrators.** Three invented voices matched real narrators at **0.72–0.76** and were
quarantined. One fine-tuned voice landed at 0.658: below the same-speaker line, above our own 0.60 rule, so it
was held for a listening decision. The pool size matters; ours had about 32,500 references, sharded across GPU
containers in one detached run.

## 4. The blind "sounds different" check

Voice-print models are trained to ignore within-speaker variation, so they are partly deaf to similarity a human
hears. Before a voice ships:

- a listener who does not know which clip is which compares the candidate with its nearest references from §3;
- any listener who recognizes a specific person, or calls two clips "the same voice", sends it back;
- the same listening pass also judges whether the voice is wanted at all. A voice can be consistent and
  well-screened and still be a "no".

## 5. Lock it in

An invented voice exists only as one random draw until you anchor it. There are two ways to anchor it.

### 5.1 A reference take on the base model (cheap, immediate)

- **Save one good long take, about 1 minute, and use it as the voice's permanent reference clip.** From then on,
  every render passes that clip to the base model. The reference carries who is speaking, the room, and the pace:
  the model copies the recording's reading pace.
- Fresh takes from the engine make **strong** anchors. Old, roomy designed clips make weak ones. MP3 anchors work
  (0.85–0.96 identity).
- SGLang-Omni accepts at most **30 s** per uploaded reference. Serve the best ≤ 29.5-s window of the take, or pin
  its codes on the server (`SERVING.md` §4) so the voice cannot drift with a re-upload.
- Measured: reference-anchored voices scored mostly 0.83–0.93 identity to their own reference over whole sessions.
  A few voices drift (0.40–0.79), so screen every voice, not a sample.
- In early-September tests a reference clone also had more runaway chunks (2.9 % per chunk, against 0 in about 600
  for fine-tuned voices in the same period), and listeners heard more style change between paragraphs. Ship it
  with the re-draw guard (`QUALITY_GATES.md`).

### 5.2 A lineup from one model

Several distinct voices can come from **one** model: give each voice its own fixed reference clip and its own fixed
seed. Distinct references give distinct, internally consistent voices.

- The lineup is reference-based, not seed-based. On MOSS v1.5 a seed only reproduces identical text; it is not an
  identity dial.
- Never cross references and fine-tunes: a reference on another voice's fine-tune is pulled toward that fine-tune.
  Keep reference-anchored lineups on the base model.

### 5.3 A fine-tune (best long-form consistency)

Bake the voice into the weights (`FINETUNE.md`):

1. Generate a corpus in the invented voice on the base model, with **one constant seed and one fixed reference for
   the whole corpus**. A new seed per line draws a new speaker per line and poisons the corpus.
2. Verify with ECAPA that the corpus really is one voice.
3. Fine-tune with the recipe.

The fine-tuned class was the only one that listeners heard as **one recording** over full long sessions.

- In our tests listeners heard more soul and melody than in reference clones.
- In early-September tests it had zero runaway chunks. That is an observation, not a promise: later long-take tests
  of a retrained checkpoint did show failures (`FINETUNE.md` §6.1).
- What it costs:
  - a training run ($4–6);
  - one checkpoint per voice to serve (two or three models fit on one 48 GB card, `SERVING.md` §3);
  - about 4.5 dB of added hiss;
  - on long takes it still needs its own reference clip at render time.

## 6. Keep a provenance record per shipped voice

For every voice you ship, keep:

- the candidate id and the generation settings (model and revision, instruction, language, seed);
- the hash of the anchor take or the pinned reference codes;
- the memorization screen result;
- the likeness audit's top matches and scores, with the pool size and date;
- who did the blind check, and when;
- if fine-tuned: the corpus seed, the corpus hash, and the checkpoint hash.

## 7. What this does and does not establish

- The screens are evidence, not proof. They show that a voice does not audibly carry memorized music, does not
  match anyone in your reference pool, and was not recognized by blind listeners. **No screen can prove a negative.**
  A memorized speaker who is outside your reference pool, and was recorded without music, can still pass.
- Our results say the risk is real, not hypothetical: music bleed in an internal round (17 %, not reproduced since;
  1.5 % in a later English run), and real narrators reproduced at 0.72–0.76.
  Skipping the screens is not an option for a commercial voice.

### Rights

- **Apache-2.0 covers the model, not the outputs.** The licence covers the software and weights. It is silent on
  generated audio: no ownership clause, no warranty of non-infringement, no indemnity, and nothing about
  third-party rights in memorized training data.
- **No discovery voice is provably original.** The memorization screen only catches audible music. A voice that
  memorized a narrator recorded in a quiet room passes it and is still a real person's voice.
- **"The model did it" is not a defence.** A memorized voice can raise three separate claims: the original
  recording, any music under it, and the speaker's likeness. Likeness (publicity) rights are separate from
  copyright; courts have let such claims proceed where copyright claims failed, and some jurisdictions now name AI
  voice simulations explicitly.
- **Machine-generated audio may not be copyrightable** in some jurisdictions, because it has no human author. Your
  scripts, edits and arrangement can be.
- **EU.** A real person's voice used for training is biometric personal data under the GDPR. The EU AI Act's
  transparency rules (applicable from August 2026) require disclosing AI-generated audio; machine-readable marking,
  such as C2PA content credentials, is good practice.
- Where you train on a real person's voice, get written, revocable consent that names voice cloning and model
  training, and keep a way to delete and rebuild.
- Get IP advice for your jurisdiction before you sell a voice. This section is not legal advice.
