# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Per-voice speaking-rate calibration from rendered sessions (no extra render needed).

A script writer that targets N minutes usually budgets words with a default words-per-minute figure. MOSS voices
read at their own pace (and planned rests add time), so sessions overrun or underrun. If a voice's sessions run
1.25x long, it needs 1/1.25 of the words: VOICE_WPM = DEFAULT_WPM / mean_duration_ratio. The mean is taken over
the long sessions (10/15/20 min), where the ratio is stable; 5-minute ratios are shown for information.

Input: session metadata JSON files, each {"voice": str, "lang": str, "target_min": int, "total_s": float}.
Usage: python gates/voice_wpm.py --default-wpm 56 sessions_dir [more_dirs ...]
"""
import argparse, collections, glob, json, os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--default-wpm", type=float, default=56.0)
    a = ap.parse_args()
    rows = collections.defaultdict(dict)
    for d in a.dirs:
        for j in glob.glob(os.path.join(d, "*.json")):
            m = json.load(open(j)); mm = int(m["target_min"]); rows[(m["voice"], m["lang"])][mm] = m["total_s"] / (mm * 60)
    print(f"{'voice':22} {'lang':4} {'r5':>5} {'r10':>5} {'r15':>5} {'r20':>5} {'mean10-20':>9} {'VOICE_WPM':>9}")
    block = {}
    for (v, l), r in sorted(rows.items()):
        long = [r[k] for k in (10, 15, 20) if k in r]
        if not long: continue
        mean = sum(long) / len(long); wpm = round(a.default_wpm / mean, 1)
        print(f"{v:22} {l:4} {r.get(5, float('nan')):5.2f} {r.get(10, float('nan')):5.2f} {r.get(15, float('nan')):5.2f} {r.get(20, float('nan')):5.2f} {mean:9.2f} {wpm:9.1f}")
        block.setdefault(v, []).append((l, wpm))
    print("\n# VOICE_WPM per voice (multilingual voices = mean over languages)")
    for v, ws in sorted(block.items()):
        print(f"    '{v}': {round(sum(w for _l, w in ws) / len(ws), 1)},   # {', '.join(f'{l} {w}' for l, w in ws)}")


if __name__ == "__main__":
    main()
