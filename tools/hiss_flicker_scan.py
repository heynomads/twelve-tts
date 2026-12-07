# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses parselmouth (Praat bindings, GPL-3.0: install separately; see NOTICE) and scipy.
"""Measure hiss, rustle and frame-locked flutter INSIDE voiced speech (not in pauses).

Written to localise a listener's "flickering ... also while he is speaking" complaint. Three candidate sources,
measured on delivered files and on controls (e.g. the voice's reference clip):
  1. frame-locked flutter: the MOSS codec runs at 12.5 frames/s (80 ms). If consecutive frames disagree slightly
     in level or brightness, the high band (2-8 kHz) envelope of steady speech carries a 12.5 Hz modulation
     (and harmonics). Reported: modulation-spectrum peak at 12.5/25/37.5 Hz relative to its neighbourhood (dB).
  2. high-band roughness: rapid (5-40 ms) level jumps of the 4-10 kHz band within speech (count per second of
     speech of >= 6 dB 5-ms steps that reverse within 20 ms: "flicks").
  3. noise floor under speech: 6-12 kHz energy relative to 0.3-3 kHz energy in voiced frames (dB); hiss/rustle
     raises it. This is the metric behind "the fine-tune adds about 4.5 dB of hiss" (base model with the same
     reference -7.3 dB, fine-tune -2.8 dB).
Voiced speech = 10-ms frames within 25 dB of the file's 95th-percentile level AND a pitch (parselmouth, 45-400 Hz).
Only the first 4 minutes of each file are analysed (enough statistics, bounded memory).

Usage: FFMPEG=ffmpeg python tools/hiss_flicker_scan.py out.json file [file ...]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import parselmouth
from scipy.signal import butter, sosfiltfilt

R = 48000
FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')   # path to ffmpeg


def load(path):
    pcm = subprocess.run([FFMPEG, '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(R), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.float32)[:240*R].astype(np.float64)  # first 4 minutes: enough statistics, bounded memory


def band(x, lo, hi):
    sos = butter(4, [lo, hi], 'bandpass', fs=R, output='sos')
    return sosfiltfilt(sos, x)


def env(x, hop):
    n = len(x)//hop
    return 10*np.log10(np.mean(x[:n*hop].reshape(-1, hop)**2, axis=1)+1e-20)


def analyse(path):
    x = load(path)
    hop10 = R//100
    bb = env(x, hop10)
    ref = np.percentile(bb, 95)
    pitch = parselmouth.Sound(x, R).to_pitch(time_step=0.01, pitch_floor=45, pitch_ceiling=400)
    f0 = pitch.selected_array['frequency']
    m = min(len(bb), len(f0))
    voiced = (bb[:m] > ref-25) & (f0[:m] > 0)
    # 1. frame-locked flutter: 2-8 kHz envelope at 1 ms, within voiced runs >= 400 ms
    hb = band(x, 2000, 8000)
    e1 = env(hb, R//1000)
    runs, i = [], 0
    while i < m:
        if voiced[i]:
            j = i
            while j < m and voiced[j]:
                j += 1
            if j-i >= 40:
                runs.append((i*10, j*10))
            i = j
        else:
            i += 1
    spec = None
    for a, b in runs:
        seg = e1[a:b]-np.mean(e1[a:b])
        seg = seg*np.hanning(len(seg))
        nfft = 4096
        p = np.abs(np.fft.rfft(seg, nfft))**2
        spec = p if spec is None else spec+p
    freqs = np.fft.rfftfreq(4096, d=0.001)
    flutter = None
    if spec is not None:
        def level(fc, w=0.6):
            sel = (freqs > fc-w) & (freqs < fc+w)
            return 10*np.log10(spec[sel].mean())
        def around(fc):
            sel = ((freqs > fc-4) & (freqs < fc-1.5)) | ((freqs > fc+1.5) & (freqs < fc+4))
            return 10*np.log10(spec[sel].mean())
        flutter = {f'{fc:g}Hz': round(level(fc)-around(fc), 2) for fc in (12.5, 25.0, 37.5)}
    # 2. flicks in 4-10 kHz within voiced speech (5-ms envelope)
    hb2 = band(x, 4000, 10000)
    e5 = env(hb2, R//200)
    flicks, speech5 = 0, 0
    vmask5 = np.repeat(voiced, 2)[:len(e5)]
    for k in range(1, min(len(e5), len(vmask5))-4):
        if not vmask5[k]:
            continue
        speech5 += 1
        up = e5[k]-e5[k-1]
        if up >= 6 and min(e5[k+1:k+5]) <= e5[k]-6:
            flicks += 1
    # 3. hiss under speech
    hiss = band(x, 6000, 12000)
    body = band(x, 300, 3000)
    eh, eb = env(hiss, hop10)[:m], env(body, hop10)[:m]
    tilt = float(np.median((eh-eb)[voiced])) if voiced.any() else None
    return {'file': Path(path).name, 'seconds': round(len(x)/R, 1), 'voiced_seconds': round(voiced.sum()/100, 1),
            'flutter_db_above_neighbours': flutter,
            'flicks_per_voiced_second': round(flicks/max(1, speech5/200), 2),
            'hiss_minus_body_db': round(tilt, 2) if tilt is not None else None}


def main():
    out = sys.argv[1]
    rows = []
    for f in sys.argv[2:]:
        r = analyse(f)
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
