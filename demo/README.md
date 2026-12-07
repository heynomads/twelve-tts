# The public demo voice

Twelve's demo voice is a MOSS-TTS-Local-Transformer-v1.5 fine-tune on **one reader of Hi-Fi TTS**
(NVIDIA, [OpenSLR 109](https://openslr.org/109), CC-BY-4.0; the audio comes from public-domain LibriVox
recordings). These scripts are exactly what produced it. Nothing in this folder needs our infrastructure.

## What was trained

| | |
|---|---|
| Data | Hi-Fi TTS reader 6097, `clean` subset, one book (13657): 4,173 clips, **3.50 h**, 1.5-20 s each, official transcripts |
| Fetch | the Hugging Face mirror `MikhailT/hifi-tts` (the OpenSLR archive streamed at ~1 MB/s); every clip placed at its official path and verified against NVIDIA's manifests: 39,373 of 39,373 present |
| Base | `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` @ `be7766a6`, codec `MOSS-Audio-Tokenizer-v2` |
| Trainer | upstream `moss_tts_local_v1.5/finetuning/sft.py` @ `934d6826`, unmodified |
| Recipe | LR 2e-5 constant, 3 epochs, batch 1 x grad-accum 8, bf16, channel loss 1,32, gradient checkpointing, seed 42 = 1,566 steps |
| Hardware | 1x H100 PCIe 80 GB (Lambda), 34.8 GB used |
| Time | codec pre-encoding 2 min 15 s; fine-tune **52 min** (about 1.9 s per step) |
| Loss | mean per epoch 4.89 -> 4.74 -> 4.70 |
| Cost | about $5.40 for the whole box (setup, data, training, all renders) |

## Renders

`twelve_box.py` renders seven texts (story, explainer, assistant, calm, energetic, question, and a
909-character long take), two takes each, three ways:

1. **fine-tune + the reader's own reference**: 26.7 s chained from the reader's five slowest clean clips
   (pace holds better with a slow, speech-dense reference; see `docs/FINETUNE.md`);
2. **fine-tune without a reference**;
3. **the base model cloning the same reference**, which is what the fine-tune has to beat.

Sampling is the native default (audio temperature 1.7, top-p 0.8, top-k 25) on the plain `transformers`
path. That path generated about **1.7x real time** on the H100 PCIe (a 58 s take in 33 s); serving through
SGLang is much faster (`docs/SPEED.md`).

Objective checks on all 42 takes: speaking rate 13-19 characters per second, no silent gap over 1.3 s,
no runaway or truncated take.

**Word accuracy** (faster-whisper medium.en, WER against the script, 12 takes per variant; the assistant text is left out because Whisper writes "seven forty" as "7.40", its only "errors"):

| variant | word accuracy | worst take |
|---|---|---|
| base_clone_ref | 98.9% | 6.5% WER |
| finetune_noref | 99.8% | 1.8% WER |
| finetune_ref | 99.7% | 1.8% WER |
 The files are float WAVs and some peak above 1.0 (float headroom), so
normalise loudness when you convert them (`ffmpeg -af loudnorm=I=-16:TP=-1.5`).

**Listening:** the owner's first listen (26 Nov) rated the fine-tune's renders good. A blind comparison against
commercial voices is pending. Weights (5 safetensors shards, byte-checked against the trained file), samples and
model card: [huggingface.co/heynomads/twelve-demo-voice](https://huggingface.co/heynomads/twelve-demo-voice)
(card source: `model_cards/twelve-demo-voice.md`).

## Reproduce it

On any Linux box with one 80 GB GPU (an H100 or A100-80GB; full fine-tuning of the 4B model does not fit in 48 GB):

```bash
# put these files in ~/kit, plus NVIDIA's 6097 manifests (6097_manifest_clean_*.json from OpenSLR 109)
# in ~/kit/manifests/, then:
bash ~/kit/twelve_box.sh        # env (Python 3.12 via uv), data, prepare, fine-tune, renders
```

Two traps we hit, both fixed in these scripts:

- the box image had Python 3.10, but MOSS pins `scipy==1.16.2` (Python >= 3.11), so the environment is
  built with `uv` on Python 3.12;
- a whole-book data selection overshot the target (one book was 6 h), so the cap is applied per clip.

Credit: Hi-Fi TTS dataset by NVIDIA (Bakhturina et al., 2021), CC-BY-4.0. See `HIFITTS_LICENSE.txt`.
