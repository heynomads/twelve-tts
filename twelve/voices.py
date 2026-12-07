# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Voices: the shared library (reference clips with previews, invented from scratch and screened) plus voices you
save yourself. A voice is a short reference clip; the model clones whatever clip it is given, so a voice needs no
training. Library index: `voices.json` in the Hugging Face dataset `TWELVE_VOICES_REPO`.

voices.json: {"voices": [{"name", "description", "language", "reference", "preview", "source", "screen",
                          "license"}, ...]}   (reference / preview = paths inside the dataset)
"""
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

LIBRARY_REPO = os.environ.get("TWELVE_VOICES_REPO", "heynomads/twelve-voices")
HOME = Path(os.environ.get("TWELVE_HOME", "~/.twelve")).expanduser()
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")


@dataclass
class Voice:
    name: str
    description: str = ""
    language: str = "English"
    reference: str = ""          # local path once resolved; a dataset path in the library index
    preview: str = ""
    source: str = ""             # "invented", "designed", "dataset:<name>", "user"
    screen: dict = field(default_factory=dict)
    license: str = ""
    origin: str = "library"      # "library" or "local"

    @property
    def preview_url(self):
        if self.origin == "library" and self.preview:
            return f"https://huggingface.co/datasets/{LIBRARY_REPO}/resolve/main/{self.preview}"
        return self.preview


def _local_dir():
    return HOME / "voices"


def local_voices():
    out = []
    for meta in sorted(_local_dir().glob("*/voice.json")):
        d = json.loads(meta.read_text())
        d["reference"] = str(meta.parent / "reference.wav")
        d["origin"] = "local"
        out.append(Voice(**{k: v for k, v in d.items() if k in Voice.__dataclass_fields__}))
    return out


def library_voices(offline=False):
    """The shared library index; [] if it cannot be reached (offline use keeps working with local voices)."""
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(LIBRARY_REPO, "voices.json", repo_type="dataset", local_files_only=offline)
    except Exception:
        return []
    data = json.loads(Path(p).read_text())
    return [Voice(**{k: v for k, v in d.items() if k in Voice.__dataclass_fields__}) for d in data.get("voices", [])]


def all_voices(offline=False):
    local = local_voices()
    names = {v.name for v in local}
    return local + [v for v in library_voices(offline) if v.name not in names]


def resolve(spec):
    """None -> None (the model invents a voice). A path to an audio file -> that clip. A name -> a saved voice or
    a library voice (its clip is downloaded once and cached). Returns (reference path or None, label)."""
    if spec is None or spec == "":
        return None, "new voice"
    p = Path(str(spec)).expanduser()
    if p.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg", ".m4a") or p.exists():
        if not p.is_file():
            raise FileNotFoundError(f"Reference clip not found: {p}")
        return str(p), p.name
    name = str(spec).lower()
    for v in local_voices():
        if v.name == name:
            return v.reference, name
    for v in library_voices():
        if v.name == name:
            from huggingface_hub import hf_hub_download
            return hf_hub_download(LIBRARY_REPO, v.reference, repo_type="dataset"), name
    known = ", ".join(v.name for v in all_voices()) or "none yet"
    raise KeyError(f"No voice named '{spec}'. Known voices: {known}. Or pass a path to a 10-30 s clip.")


def save(name, clip, description="", source="user", screen=None):
    """Save a clip as a named local voice (~/.twelve/voices/<name>/). Only save voices you have the right to use."""
    if not NAME_RE.match(name):
        raise ValueError("Voice names use a-z, 0-9 and '-', up to 32 characters.")
    d = _local_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    src = Path(clip).expanduser()
    if src.suffix.lower() == ".wav":
        shutil.copyfile(src, d / "reference.wav")
    else:
        from . import audio
        wav, sr = audio.read(src)
        audio.write(d / "reference.wav", wav, sr)
    v = Voice(name=name, description=description, source=source, screen=screen or {}, origin="local",
              reference=str(d / "reference.wav"))
    meta = {k: val for k, val in asdict(v).items() if k not in ("reference", "origin")}
    (d / "voice.json").write_text(json.dumps(meta, indent=1))
    return v
