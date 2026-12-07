# Findings: reusable lessons from shipping long-form MOSS-TTS

Each finding was paid for with GPU time, a failed listening test, or both. They are written to transfer to other
autoregressive TTS models, not just this one. Most were measured on voice A (an internal single-speaker fine-tune)
and other internal voices, in calm long-form English; dates are 2026.

## Model behaviour

1. **Every `generate()` call is a fresh style draw.** Within one call the voice is consistent. Across calls, even
   with the same reference, seed and settings, listeners hear another recording. Paragraph-by-paragraph rendering
   switched style all the time; sentence-level rendering is worse (per-sentence pace swung 0.6–3.9 words per
   second). How the take shape evolved:
   - September: long single takes of about 330 words, joined only inside real silences of 30 s or more.
   - From 27 September, in production (guided meditation, which has long rests): 90-word takes, each join inside a
     rest of 15 s or more, a take starting only on a fresh thought (finding 13), and a pace check at every join.
   - Narration has no long rests, so the `twelve` tool uses takes of about 120 words joined by a 0.45 s gap: on five
     voices x an 8-minute story, 120-word takes kept the speaker measurably closer than 330-word takes (ECAPA 0.873
     against 0.850, same word recall). That is a similarity score, not a listening test. Its joins are faded
     (finding 16), start on a fresh thought (finding 13) and are pace-checked (below); planned pauses (`[pause 2s]`)
     become the joins.
   - **Each take draws its own pace, so check pace at every join.** A take opened at 194 wpm after a take with a
     127 wpm median, and the listener heard "a bit fast in a few sentences (probably the beginning of new chunks)".
     Production gives a later take that is at least 1.25x faster than the take before it, and at least 150 wpm timed
     on its sound, one rival draw of the same text and keeps the draw closer to the previous pace; `twelve` does
     the same.
2. **The reference clip selects the speaker and carries the room and the pace.**
   - A fine-tune does not lock its voice on long takes. A single-voice v1.5 fine-tune with no reference mostly
     speaks its own voice on short chunks (identity 0.92), but a long unreferenced take ran away and lost it (0.17).
     An older v1-class fine-tune with no reference spoke an unrelated voice (0.12; 0.956 with its own reference).
   - A reference on a fine-tune is pulled toward the baked voice, so clone other voices on the base model.
   - A speaker tag only styles: 0.28 without a reference against 0.83 with one.
   - A seed only reproduces identical text, but **one seed per session** keeps a session sounding like one
     recording. Mixing seeds sentence by sentence makes it sound as if recorded on different days.
3. **A golden take is a good draw, not a setting.** The checkpoint and settings that produced a favourite take,
   re-rolled three times, gave paces from 57 to 95 wpm, one runaway, and two weaker takes. Reproduce quality with
   best-of-N plus a machine judge, not by hunting for settings.
4. **Long takes drift, and it is mostly the base model, not the fine-tune.**
   - Pitch range falls about 0.6·ln(1 + t/21 s) semitones over a take.
   - The base model with a reference drifts too: a log-slope of −0.47 against −0.68 for the fine-tune.
   - A fresh take restores about +1.1 st of range.
   - The model's codebook-0 entropy narrows 18–25 % over a take in the same shape. Holding it flat with a sampler
     controller did not restore melody over 8 seeds: the narrowing is a symptom, not the cause.
   - **The fade is upstream of the codec.** Re-decoding the same saved codes with a fresh decoder state reproduced
     the waveform (correlation ≥ 0.999985, pitch difference ≤ 0.01 st) at every tested position, up to 10 minutes in.
     The flattening is in the generated tokens, so decoder fixes cannot cure it.

   Tried and rejected by listening:

   | Lever | Result |
   |---|---|
   | Attenuating old generated history | substantially worse |
   | Native continuation against within-take drift | unnatural |
   | Re-generating a late paragraph fresh | more melody, sometimes unnatural; not a fix |
   | Rolling or chained references | accumulate drift (cosine 0.515 against 0.62) |
   | Paragraph breaks in the text | flatter |
   | Sampling-temperature ladders | no gain |
   | Longer, calmer instructions | no gain |
   | A pause every minute | not natural |
   | Pitch-contour expansion in post (Praat TD-PSOLA ×1.35) | moved the late/early pitch-span ratio from 0.77 to 0.99 without changing tempo; never integrated |

   Adaptive reference retention (`SERVING.md` §5) helped modestly at best and shipped. Best-of-N opening selection is
   worth at most about +0.3 st.
5. **Hour-long single takes were not achievable on the 4B Local model.**
   - Continuous texts of 1,485–1,826 words ended with 60–72 % recall, on the fine-tune **and** on the base model.
     The model jumped hundreds of words or stopped early, below the cap.
   - Restricting the reading heads, suppressing end-of-speech, or a global source window all failed (the cursor
     froze, or recall fell to 37–69 %).
   - **Some attention heads track the reading position.** Teacher-forced replay of saved codes (125-frame blocks,
     all 36 layers × 32 heads) found layer 12 heads 21 and 23 following the spoken source position between 100 and
     300 s (median error 1–2 text tokens, about 0.96 / 0.99 of their attention on the text). Later, their peaks
     jumped to distant text, sometimes before the audible jump. A diagnostic site, not a cure: the interventions
     above were built on it and failed.
   - The published hour-long result is for the larger delay-pattern model, a different architecture.
6. **Sampling has two channels, and the text channel decides when to stop.**
   - In sglang-omni 0.1.3, request `temperature`/`top_k` cools both channels, and half the chunks never stop.
   - **When you cool the sampler, the nucleus (top-p) is the missing number.** Earlier attempts lowered temperature
     and top-k but left top-p at the server's 0.8, which over-sharpens the distribution and runs away. On the
     earlier-recipe checkpoint, 0.85 / top-p 0.95 / top-k 50 gave golden pace (89 wpm against 138 at the server
     defaults) with no runaway in a 14-render sweep (7 Sep).
   - The same calm setting collapsed the **retrained** checkpoint (70 % of draws), and forcing one setting onto both
     channels caused real omissions. The shipped answer is the model's native split defaults plus a greedy stop
     decision (`FINETUNE.md` §5.1).
   - Calm sampling sounded nicer in long takes, but it also broke 3 of 4 long takes in one test: dropped words,
     loops, and once **memorized material** that was never in the script. Hot native audio sampling (1.7) breaks
     those loops.
   - Temperature 1.0 did not reduce the late fade, and it doubled sudden timbre shifts (46 % of stretches against
     24 %).
7. **Weak first words are a cold-start effect.** fp8 doubles them. A spoken lead-in looks like a fix only because
   the recognizer credits the context. What helps: fewer starts (longer units), one seed per session, and selecting
   by onset score.
8. **The model reads your markup.**
   - Every application script contained the word "pause" (2–12 times); the favourite take's script contained none.
     That word alone explained a run of garbled renders. Normalize or strip stage directions before text reaches
     the model (the production path rewrites "pause" to "rest").
   - The script itself drives delivery: imagistic text rendered more melodically than instructional text at the
     same settings.
   - A dropped syllable that appears at every temperature and on two voices is lexical: rephrase, or spell it out
     in IPA (#12).
9. **Pace comes from the reference first.** The reference is the reliable lever; everything else is weaker or has
   side effects. The evidence, by path:
   - **Reference:** pace held within ±1 % across seeds with a fixed slow reference; without one, the same model swung
     57–95 wpm seed to seed.
   - **Instructions are not a reliable pace lever.** On the transformers path during voice discovery, explicit slow
     wording ("speak very slowly and calmly ... with gentle, flowing, and expressive intonation") slowed delivery,
     and expressive wording kept melody where "even" and "steady" flattened it. With a reference under SGLang-Omni,
     instructions did not change pace measurably (5 Sep). In a three-seed test, a sustained-expression instruction
     made delivery faster and flatter (median 97 against 66 wpm; late/early pitch span 0.62 against 0.76). Added
     on top of a duration target, a single calm instruction made German and Spanish takes run away to the cap.
   - **`audio_temperature` changes pace as a side effect:** lower is slower, too low runs away (`FINETUNE.md` §5).
   - **A duration target** (`token_count`) pads with garbage beyond about 1.5× slower than natural, and a global
     budget made pace switch within a take.
   - A report of monotone delivery after 3 minutes once turned out to be a pause-planner bug: it stretched the
     first N gaps instead of the N sentence ends. Measure in raw model time, never in playback time with inserted rests.
10. **A slow warm-up sets the take's pace.** The take follows the pace of its opening words. Write the throwaway
    warm-up slowly ("And now, slowly, we begin."), and open every paragraph that follows a long rest with a short,
    slow sentence of at most eight words. One take that started fast after a long rest was the fifth draw at 88 wpm.
11. **Determinism.** On the Local model under SGLang-Omni, identical requests reproduced byte for byte only in
    controlled solo conditions; in a different serving history two identical requests came out 5.28 s apart. The
    public Delay model reproduced identical speech codes across our runs. Deterministic-inference mode cost 41 s →
    104 s on a replay and was rejected. Prove equivalence with hashes where you can; compare duration, recall and
    the ear where you cannot.
12. **IPA in `/slashes/` is the pronunciation lever.** Put IPA between slashes inside the text and set the language
    tag (generate it with `espeak-ng --ipa=3`; check that umlauts survive). It fixes gross mispronunciation, not
    accent. Use it for words, not paragraphs: whole-paragraph IPA failed badly in German.

## Takes, joins and pauses

13. **A take may only start on a fresh thought.** A take that opened on a continuation fragment after a long
    silence ("Down through your arms…") was rejected outright. Refuse to cut before a paragraph that continues the
    previous image (opening words such as Down, Up, Into, Through, And, But, Then, "All the way"), and let a take
    overshoot its word target (we allowed up to 120 words) to reach a real boundary.
14. **Continuation takes helped one checkpoint and ran away on the next.** Rendering take N after the last sentence
    of take N−1 (lead-in trimmed afterwards; reference = 15 s of the voice + the last 10 s of take N−1) cut the
    join's pitch jump by 31 % and its range jump by 54 % on the original fine-tune. On the retrained checkpoint the
    chained reference ran away in 4 of 4 draws, so it was switched off. Locking the start instead (same lead-in,
    seed and reference) produced identical openings but did not close the gap, because the previous take's ending
    still drifts. Re-qualify every join lever per checkpoint.
15. **Place pauses by word share, not by gap length.** "The N longest gaps are the sentence ends" is wrong:
    mid-sentence breaths can be longer than sentence endings. Sentence k ends after a known share of the take's
    words, so its expected position is that share of the audio. Snap each expected boundary to the nearest unused
    quiet gap in reading order. On the same take: 33 of 33 pauses placed, the last at 4:24 of a 4:32 file (before:
    the last at 3:26).
16. **Fade the edges where a take meets silence.** A take's first sample landing on digital silence is an audible
    step. Short fades fix it (we used a 40-ms rise and an 80-ms fall, later a 10-ms fade-in); they do not restore a
    phoneme the model itself clipped.

## Measurement

17. **Judge a retrain by behaviour, not loss.** The run that removed the within-take pitch rise moved the loss by
    0.6 %. The run whose loss rose was a regression.
18. **Know what each metric cannot see.**
    - ECAPA is partly deaf to audible drift: a selection that raised the consistency cosine from 0.62 to 0.72 was
      rejected by ear.
    - Pitch statistics are not "soul".
    - Whole-session ASR recall (0.99) cannot see a single broken first word, and 100 % recall can hide 233 inserted
      words (`QUALITY_GATES.md`).
    - First-word confidence is a lower bound.
    - Identity scores are scorer-relative.
    - LUFS can hide a voice that is quiet where speech lives (`QUALITY_GATES.md`, mastering).
19. **Separate "different numbers" from "different quality".** A greedy exactness test showed the KV-cache patch
    changes tokens, so it can only be judged blind against a stock-vs-stock control. A single A/B pair cannot
    separate an effect from sampling variance. And a shared seed does not isolate a change: changing the text
    (stop) sampling also changes every later audio draw.
20. **Prove what production runs with same-seed pairs.** A warm-up render that must match a stored hash byte for
    byte is the cheapest end-to-end proof that a deploy did not change the voice. Render it twice: cold-versus-warm
    prefill changes the waveform.
21. **Identity-check every clip before a human hears it.** One listening round was wasted on a fine-tune rendered
    with another voice's reference.
22. **A zero-pair audit looks clean.** Assert the number of comparisons before trusting a "no matches" report.
23. **A missing checker is not a pass.** Absent rejections (because the checker returned 404) are not evidence of
    good audio.
24. **Measure cost as tokens generated per minute of delivered audio,** not wall-clock. Five minutes of speech is
    about 3,750 audio tokens at 12.5 frames/s, whatever the take length. Re-draws, extra candidates and discarded
    warm-ups are the waste: we capped the ratio at 1.15 (target ≤ 1.05); a lab render that kept two candidates per
    take ran at 3.25.
25. **Pitch and pace both exactly 2× (or ½×) means a wrong sample-rate header,** never a voice problem. One
    "female, double-speed" clone was a 24 kHz model's output written with a 48 kHz header. Check the header first.
26. **Get the frame rate right before you reason about lengths.** The Local runtime emits 12.5 frames/s (80 ms per
    frame). An early estimate at 25 frames/s doubled every derived frame count.
27. **Check a warning before you chase it.** A "missing output head" warning and a tokenizer regex warning were both
    benign: all 425 named tensors (4,129,990,144 parameters) matched the checkpoint, and the tied heads shared
    storage with their embeddings.

## Engineering and operations

28. **Read the serving package before renting GPUs.** Reading the sglang-omni wheel would have revealed up front:
    the per-stage memory shares, the default 4096-token cap, the missing reference field for some models, the
    silently dropped request fields, and the eager path behind the repetition penalty. Our first serving pilot
    produced no model result, only four setup lessons.
29. **Check a checkpoint's class before serving.** v1-class MOSS checkpoints (older Local code under a
    `moss_tts_delay` config) produced 325 s of noise per request under SGLang-Omni; v1.5-class ones speak normally
    (`FINETUNE.md` §1).
30. **Cap every request, and size the cap to the card.** A 6,000-token cap let one runaway take run out of vocoder
    memory on a 40 GB card. Use calibrated caps per request.
31. **Uploaded voices live in server memory** and are capped at 30 s. Re-register on every restart, or pin the
    reference codes.
32. **Loudness: never blow up a broken render.** One constant gain per session, peak-limited by **reducing** gain,
    and capped, matched takes in early September; the delivery chain accepted later adds a 150 Hz high-pass, a large
    fixed gain and a fixed limiter (`QUALITY_GATES.md`, mastering). Fine-tunes rendered about 2 dB quieter than
    reference clones.
33. **Gate on the producer finishing, not on a file appearing.** A run loaded a half-extracted checkpoint because
    `config.json` arrived before the weights (`SafetensorError: incomplete metadata`).
34. **Archives built on macOS carry `._*` AppleDouble members** that masquerade as audio files. Build them with
    `COPYFILE_DISABLE=1 tar --exclude='._*'`.
35. **Unattended jobs must detach properly** (`start_new_session=True`). `nohup` died with its parent agent and
    cost four hours. A watcher must raise an alarm when it exits, never exit silently.
36. **Rented boxes self-terminate on a cost cap** and are verified gone through the provider's API. Schedule the
    termination when you launch the last run: one box sat idle for 2.5 hours after its last run. A cost cap must
    prove at install time that it can read the provider's state; one printed "running" for two nights without a
    working key. The first seven serving-pilot boxes cost about $10 in total.
37. **On serverless GPU platforms**, wrap the function body so a crash prints a traceback, and fetch files by name
    while a volume is still being written. Merely declaring an H100 function blocked a whole free-tier app.
38. **Cut a corpus defensively.** Clamp recognizer cut points to the file length and drop clips under 2 s (an end
    past the file end wrote an empty clip that crashed data preparation). Never merge clips across long internal
    silences: they taught one clone to drop silences into speech.
39. **Small operational traps, each paid for once:**
    - `timeout N bash -c '… nohup … &'` kills the child when it exits: the whole process group goes. Ship the
      launcher as a file and start it with `setsid nohup … < /dev/null &`.
    - A container exits when its main process exits, taking `docker exec` companions with it. Wait for registered
      companions inside the container before PID 1 ends.
    - A launch step must be idempotent. One launch ran twice and started seven boxes instead of four. Refuse to
      launch when the instance record names a live box.
    - Every wait loop needs an explicit failure branch, and a second `sgl-omni serve` binds a random port when
      :8000 is still held (`SERVING.md` §8).
    - Python type hints are parsed by the runtime that runs them: `bytes | None` in a function signature broke a
      job on a Python 3.9 host.
    - Duplicate `@app.local_entrypoint()` names across imported serverless apps fail at import.
    - Serverless image builds: do not pin the Hub client below what the model's code needs; use `HF_HOME`, not
      `cache_dir=` (the custom processor rejects it); write audio with `soundfile`, not `torchaudio.save` (which
      may need FFmpeg libraries the image lacks); retry `git clone` in image builds, because editing one build
      command re-runs all of them.
    - Signed download links expire; regenerate them with enough lifetime before a run.
    - Never let a `grep` stand in for a test result in a commit chain: one commit went out with a failing test.
    - Take timestamps from `date`, not from memory: logged times drifted by an hour twice.
