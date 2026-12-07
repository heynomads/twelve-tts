---
license: apache-2.0
language:
- en
base_model: OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5
pipeline_tag: text-to-speech
library_name: transformers
tags:
- text-to-speech
- tts
- moss-tts
- fine-tune
- long-form
datasets:
- MikhailT/hifi-tts
---

# Twelve demo voice (Hi-Fi TTS reader 6097)

**52 minutes and about $5 on one rented GPU turned 3.5 hours of an audiobook reader into a voice that reads more accurately than a clone of the same reader made from a clip.**

Twelve is a voice kit for high-quality long-form speech, built and measured over months of production use:

- **invent new voices from scratch**, and screen each one so it does not copy a real person;
- **lock a voice in** with a one-hour fine-tune;
- **read long texts to the end**: every take checked by speech recognition and redrawn when words are missing;
- **check every render automatically** for missed words, glitches and drift.

This repository holds the demo voice: the Twelve recipe applied to one openly licensed audiobook reader, fine-tuned
from MOSS-TTS Local v1.5 (OpenMOSS, Apache-2.0). Code, docs and measured findings:
[github.com/heynomads/twelve-tts](https://github.com/heynomads/twelve-tts).

> **This is a demo voice, not a universal model.** A fine-tune learns one voice and pulls every reference clip
> toward it: we measured it, and other voices came out too close to this one or noticeably deeper. So don't clone
> other voices on this checkpoint. To clone a voice from a short clip or invent a new one, use the Twelve kit
> ([`docs/VOICE_CREATION.md`](https://github.com/heynomads/twelve-tts/blob/main/docs/VOICE_CREATION.md)). To get a
> voice like this one for your own speaker, run the recipe: about an hour and about $5 on one rented GPU.

## Listen

| text | audio |
|---|---|
| *"The storm had passed by the time we reached the harbour. Nobody spoke…"* | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/story.mp3"></audio> |
| *"This is it, the moment we have all been waiting for! Doors open at nine…"* | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/energetic.mp3"></audio> |
| *"Wait, you are telling me the whole thing was built by one person? In how long?"* | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/question.mp3"></audio> |
| an explainer | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/explainer.mp3"></audio> |
| an assistant reply | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/assistant.mp3"></audio> |
| a calm piece | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/calm.mp3"></audio> |

**Same long text, before and after the fine-tune:**

| | audio |
|---|---|
| base model cloning the reader (no fine-tune) | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/compare_long_BASE_model_clone.mp3"></audio> |
| Twelve fine-tune | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/compare_long_FINETUNE.mp3"></audio> |
| the real reader (29-s reference) | <audio controls src="https://huggingface.co/heynomads/twelve-demo-voice/resolve/main/samples/real_reader_reference_29s.mp3"></audio> |

The samples are unedited renders, one take each. Sampling used the model's native defaults.

## Results

| | |
|---|---|
| Word accuracy, fine-tune with the reader's reference clip | **99.7 %** |
| Word accuracy, fine-tune without any reference | **99.8 %** |
| Word accuracy, base model cloning the same reader | 98.9 % |
| Training time | **52 min** on 1× H100 PCIe 80 GB (about 1.9 s per step) |
| Cost of the whole run | about **$5.40**: setup, data, training and all renders |

Word accuracy: faster-whisper `medium.en` transcribed 12 takes per variant (6 texts × 2 takes) and the
transcripts were scored against the scripts (WER). The only "errors" left in the fine-tune are Whisper writing
numbers as digits.

Objective checks on all 42 demo takes:

- speaking rate 13–19 characters per second;
- no silent gap over 1.3 s;
- no runaway or truncated take.

## Training

| | |
|---|---|
| Data | [Hi-Fi TTS](https://openslr.org/109) reader 6097, `clean` subset, one book: 4,173 clips, **3.50 h**, official transcripts |
| Base | `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` @ `be7766a6` (~4.1 B parameters), codec `MOSS-Audio-Tokenizer-v2` |
| Trainer | upstream `moss_tts_local_v1.5/finetuning/sft.py` @ `934d6826`, unmodified |
| Recipe | full fine-tune, LR 2e-5 constant, 3 epochs, batch 1 × grad-accum 8, bf16, channel loss 1,32, seed 42 (1,566 steps) |
| Loss | mean per epoch 4.89 → 4.74 → 4.70 |

The exact scripts that produced this checkpoint are in the GitHub repo under
[`demo/`](https://github.com/heynomads/twelve-tts/tree/main/demo).

## Use

The weights are stored in bf16 as five safetensors shards. The modelling code is bundled, so `trust_remote_code=True`
is required. The processor and codec are the base model's.

The easiest way is the Twelve tool, which adds long-text handling and a word check on every take:

```bash
pip install twelve-tts
twelve say "The storm had passed by the time we reached the harbour." --model heynomads/twelve-demo-voice -o out.wav
```

Plain `transformers`, for full control:

```python
import numpy as np, soundfile as sf, torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModel, AutoProcessor

torch.backends.cuda.enable_cudnn_sdp(False)
# Local folders at pinned revisions: the processor also loads the codec, and a hub id plus `revision`
# would send that revision to the codec repository as well.
base = snapshot_download("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
                         revision="be7766a6735b98bd793f7c79fb720b4d0f5d13b8")
codec = snapshot_download("OpenMOSS-Team/MOSS-Audio-Tokenizer-v2", revision="f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169")
proc = AutoProcessor.from_pretrained(base, codec_path=codec, trust_remote_code=True)
proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
model = AutoModel.from_pretrained("heynomads/twelve-demo-voice", trust_remote_code=True, attn_implementation="sdpa",
                                  torch_dtype=torch.bfloat16).to("cuda").eval()

# optional reference clip (helps hold the voice on long takes), read with soundfile and encoded once
wav, sr = sf.read(hf_hub_download("heynomads/twelve-demo-voice", "reference_29s.wav"), dtype="float32", always_2d=True)
ref = proc.encode_audios_from_wav([torch.from_numpy(wav.T)], sr, n_vq=proc.model_config.n_vq)[0]

text = "The storm had passed by the time we reached the harbour."
batch = proc([[proc.build_user_message(text=text, language="English", reference=[ref])]], mode="generation")
with torch.no_grad():
    out = model.generate(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(),
                         max_new_frames=int(len(text) * 2.6 + 60),     # 12.5 frames/s; stops runaways
                         do_sample=True, audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25,
                         audio_repetition_penalty=1.0, text_top_k=1)   # greedy stop: no early endings
audio = [m for m in proc.decode(out) if m is not None][0].audio_codes_list[0].float().cpu().numpy()
audio = audio / max(1.0, float(np.abs(audio).max()))                  # outputs can peak above 1.0
sf.write("out.wav", audio.T if audio.ndim == 2 else audio, proc.model_config.sampling_rate)
```

`reference_29s.wav` is 29 seconds of the real reader. For long texts, split at sentence ends and render each part
with the same reference (the Twelve tool does this and checks every take).

**Speed:**

- **This snippet** (plain `transformers`) generated about **1.7× real time** on an H100 PCIe.
- **Serving through SGLang-Omni is much faster** (a separate server setup in the repo, not the `twelve` tool): the
  unmodified base model on an H100 SXM5 reached **9.5×** real time for one request and **82×** in aggregate at 16
  concurrent requests.
- **An internal fine-tune** (a voice that is not released; not measured on this one) rendered a 5-minute session in
  about **7 s** on an A100-40GB.

Setup and caveats: [`docs/SPEED.md`](https://github.com/heynomads/twelve-tts/blob/main/docs/SPEED.md) and
[`docs/SERVING.md`](https://github.com/heynomads/twelve-tts/blob/main/docs/SERVING.md).

## New voices from scratch

A fine-tune mostly speaks its own voice. New voices come from the base model:

- **with no reference clip,** it invents a new speaker on every call;
- **a companion voice-design model** designs one from a typed description.

Twelve turns this into a pipeline:

1. **Invent** a voice on the base model.
2. **Screen it** for memorised audio and for likeness to a pool of real public speakers (ECAPA bands).
3. **Do a blind listening check:** does it sound like someone else?
4. **Lock it in** with a reference take or a fine-tune like this one.

Guide: [`docs/VOICE_CREATION.md`](https://github.com/heynomads/twelve-tts/blob/main/docs/VOICE_CREATION.md).

## Limitations

- **One speaker, English,** in an audiobook narrator's register. Not for cloning other voices (see the note at the top).
- **Long takes need the reference clip.** Without it, a long take can drift away from the voice.
- **Hiss:** fine-tunes of this model add a little hiss (about 4.5 dB in our measurements).
- **Late-take drift:** pitch range narrows slowly over multi-minute single takes. Render long texts in chunks.
- **Untested:** no blind comparison against commercial voices yet.

## Licence, attribution, responsible use

**Licences:**
- **Weights:** Apache-2.0, following the base model. The bundled modelling code is MOSS-TTS code (OpenMOSS Team,
  Apache-2.0).
- **Training data:** Hi-Fi TTS by NVIDIA (Bakhturina, Lavrukhin, Ginsburg, Zhang, 2021), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is built from public-domain LibriVox recordings.
  This voice is that LibriVox reader's.
- **Takedown:** if you are this reader, or speak for them, and want this voice removed, open a discussion on this
  repository or an issue on [GitHub](https://github.com/heynomads/twelve-tts/issues), and we will take it down.

**Please tell listeners when speech is synthetic.** Do not use this model to impersonate real people.

```bibtex
@inproceedings{bakhturina21_interspeech,
  title={{Hi-Fi Multi-Speaker English TTS Dataset}},
  author={Bakhturina, Evelina and Lavrukhin, Vitaly and Ginsburg, Boris and Zhang, Yang},
  booktitle={Proc. Interspeech 2021}, year={2021}
}
```

Made by [Marvin Salimi](https://github.com/heynomads) ([@Marvin__dario](https://x.com/Marvin__dario)).
