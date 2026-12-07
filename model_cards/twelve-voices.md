---
license: cc-by-4.0
language:
- en
pretty_name: Twelve voice library
task_categories:
- text-to-speech
tags:
- text-to-speech
- voice-cloning
- synthetic-voices
size_categories:
- n<1K
---

# Twelve voice library

**20 voices invented from scratch by an open model, then screened for memorised recordings and for likeness
to 394 real speakers before release.** Each voice is one short reference clip. Give it to [Twelve](https://github.com/heynomads/twelve-tts) and it reads any text in
that voice:

```bash
twelve say "Any text, or a whole chapter in a .txt file." -v harbor -o out.wav
twelve voices          # the list below, with preview links
```

| voice | description | pitch | nearest real speaker (ECAPA) | lock-in | preview |
|---|---|---|---|---|---|
| **harbor** | deep voice, even pace | 85 Hz | 0.27 | 0.91 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/harbor/preview.mp3"></audio> |
| **cedar** | deep voice, even pace | 91 Hz | 0.29 | 0.91 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/cedar/preview.mp3"></audio> |
| **ember** | deep voice, even pace | 94 Hz | 0.31 | 0.93 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/ember/preview.mp3"></audio> |
| **quill** | deep voice, even pace | 95 Hz | 0.34 | 0.94 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/quill/preview.mp3"></audio> |
| **slate** | low voice, brisk pace | 97 Hz | 0.28 | 0.91 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/slate/preview.mp3"></audio> |
| **meadow** | low voice, even pace | 98 Hz | 0.33 | 0.93 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/meadow/preview.mp3"></audio> |
| **linden** | low voice, even pace | 98 Hz | 0.30 | 0.94 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/linden/preview.mp3"></audio> |
| **sable** | low voice, brisk pace | 103 Hz | 0.31 | 0.91 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/sable/preview.mp3"></audio> |
| **juniper** | low voice, even pace | 105 Hz | 0.36 | 0.94 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/juniper/preview.mp3"></audio> |
| **flint** | low voice, brisk pace | 119 Hz | 0.23 | 0.92 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/flint/preview.mp3"></audio> |
| **birch** | middle voice, unhurried pace | 152 Hz | 0.32 | 0.92 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/birch/preview.mp3"></audio> |
| **cove** | middle voice, brisk pace | 155 Hz | 0.43 | 0.90 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/cove/preview.mp3"></audio> |
| **dune** | middle voice, even pace | 165 Hz | 0.41 | 0.92 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/dune/preview.mp3"></audio> |
| **fern** | higher voice, even pace | 168 Hz | 0.39 | 0.89 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/fern/preview.mp3"></audio> |
| **glen** | higher voice, even pace | 172 Hz | 0.49 | 0.85 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/glen/preview.mp3"></audio> |
| **hazel** | higher voice, even pace | 180 Hz | 0.46 | 0.93 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/hazel/preview.mp3"></audio> |
| **iris** | higher voice, brisk pace | 184 Hz | 0.43 | 0.93 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/iris/preview.mp3"></audio> |
| **jade** | higher voice, unhurried pace | 195 Hz | 0.46 | 0.94 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/jade/preview.mp3"></audio> |
| **kestrel** | high voice, brisk pace | 200 Hz | 0.41 | 0.90 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/kestrel/preview.mp3"></audio> |
| **lark** | high voice, even pace | 219 Hz | 0.41 | 0.92 | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/voices/lark/preview.mp3"></audio> |

## The 8-minute test

The same original 1,296-word story, the same voice clip (Hi-Fi TTS reader 92, NVIDIA, CC BY 4.0), one NVIDIA A10:

| | |
|---|---|
| MOSS-TTS's own example code: stops at 5:28, every time (80.9 % of the words, 5 voices) | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/samples/moss_example_code_cut_at_5m28.mp3"></audio> |
| Twelve: the whole story, the same voice to the end (98.8 %) | <audio controls src="https://huggingface.co/datasets/heynomads/twelve-voices/resolve/main/samples/twelve_full_story.mp3"></audio> |

## How these voices were made

1. **Invented.** With no reference clip, the base model draws a new speaker on every call. 200
   candidates were drawn, some with a short style hint ("a warm, calm voice").
2. **Checked.** Each take had to pass Twelve's length and word checks.
3. **Screened for memorisation.** Speech models can reproduce a training recording, sometimes with its music behind
   it. A trained sound classifier (PANNs CNN14, AudioSet "Music") listened to every take in 2-second windows; anything
   at 0.25 or above was dropped. The published voices scored 0.03–0.08; the same kind of take with
   quiet synthetic chords mixed under it scored 0.71–0.78. A second rule looked for tonal energy inside the pauses.
4. **Screened for likeness.** Each voice was compared with 394 real, publicly licensed speakers (LibriTTS-R and
   Hi-Fi TTS readers, CC BY 4.0) using ECAPA speaker embeddings. Anything at 0.60 or above was dropped; the same
   speaker usually scores above 0.70. Near-duplicates of an already kept voice (0.86 or above) were dropped too.
5. **Locked in.** A second text was rendered with the take as its reference clip. It had to sound like the same
   voice (ECAPA 0.70 or above) and pass the checks. That rendering is the preview above.
6. **Picked.** 10 lower and 10 higher voices, each
   half spread across its pitch range. The descriptions are measured, not hoped for: pitch from the take, pace
   (words per second) from the preview.

Of 200 candidates: 1 failed the checks, 3 showed music bleed,
4 were too close to a real speaker, 0 were duplicates, 0 did not lock in;
193 passed everything. (A music flag counts any take the classifier or the pause rule flagged.)

**No screen proves that a voice belongs to no one.** These screens catch what they can measure: memorisation you can
hear as music, and likeness to the speakers in the pool. A speaker outside the pool could still sound similar.
Each voice's record is in `voices.json`.

## Licence and use

- The clips are released under **CC BY 4.0**. Commercial use is allowed; credit "Twelve voice library by Marvin Salimi".
- **Tell listeners when speech is synthetic.** Don't use these voices to impersonate anyone.
- The 8-minute test samples use the voice of Hi-Fi TTS reader 92, a real LibriVox narrator (Hi-Fi TTS by NVIDIA,
  CC BY 4.0). **Takedown:** if you are that reader, or believe one of the invented voices sounds like you, open a
  discussion on this repository or an issue on [GitHub](https://github.com/heynomads/twelve-tts/issues), and we will
  take it down.

Made by [Marvin Salimi](https://github.com/heynomads) ([@Marvin__dario](https://x.com/Marvin__dario)) with
[Twelve](https://github.com/heynomads/twelve-tts), on the MOSS-TTS Local v1.5 base model (OpenMOSS, Apache-2.0).
