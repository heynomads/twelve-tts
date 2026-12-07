# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Per-voice verdict over screen.json files from gates/session_screen.py.

usage: python gates/screen_verdict.py <screen.json>[,<screen2.json>] [--md out.md]
Per voice/language: sessions, garbage sessions (>= 1 garbage segment), garbage seconds total, mean drift share
(segments whose speaker embedding sits < 0.55 cosine from the session median), worst consecutive-segment
cosine, weak-onset share, sessions with a clean 60-s window.
Verdict: READY  = no garbage, drift <= 0.05, weak-onset share <= 0.05, clean window in every session;
         LISTEN = garbage only in >= 15-min sessions, drift <= 0.15 and weak <= 0.10;
         OUT    = otherwise.
These are machine verdicts. A READY voice still needs a listening pass: the screen cannot hear melody,
style changes or a voice that drifts while ECAPA stays high.
"""
import json, sys, collections
md = sys.argv[sys.argv.index("--md") + 1] if "--md" in sys.argv else None
files = [a for a in sys.argv[1:] if not a.startswith("--") and a != md]
rows = {}
for f in files:
    for spec in f.split(","): rows.update(json.load(open(spec)))
by = collections.defaultdict(list)
for k, v in rows.items():
    if "error" in v: print("ERR", k, v["error"][:80]); continue
    by[(v["voice"], v["lang"])].append(v)
hdr = f"{'verdict':7} {'voice':22} {'lang':4} {'n':>2} {'garbageSess':>11} {'garbage_s':>9} {'drift':>6} {'minCons':>7} {'weak':>6} {'cleanWin':>8}"
print(hdr); lines = ["| verdict | voice | lang | sessions | garbage sessions | garbage s | drift share | min consecutive cos | weak-onset share | clean windows |", "|---|---|---|---|---|---|---|---|---|---|"]
counts = collections.Counter()
for (voice, lang), vs in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    n = len(vs); gs = sum(1 for v in vs if v["garbage_segments"]); gsec = sum(v["garbage_s"] for v in vs)
    drift = sum(v["drift_share"] for v in vs) / n; mc = min((v["min_consec_cos"] for v in vs if v["min_consec_cos"] is not None), default=None)
    weak = sum(v["weak_onsets"] for v in vs) / max(1, sum(v["segments"] for v in vs)); cw = sum(1 for v in vs if v["clean_window"])
    if gs == 0 and drift <= 0.05 and weak <= 0.05 and cw == n: verdict = "READY"
    elif drift <= 0.15 and weak <= 0.10 and all((v["garbage_segments"] == 0) or (v.get("min") or 0) >= 15 for v in vs): verdict = "LISTEN"
    else: verdict = "OUT"
    counts[verdict] += 1
    print(f"{verdict:7} {voice:22} {lang:4} {n:2d} {gs:11d} {gsec:9.1f} {drift:6.2f} {mc if mc is None else round(mc, 2)!s:>7} {weak:6.2f} {cw:5d}/{n}")
    lines.append(f"| {verdict} | {voice} | {lang} | {n} | {gs} | {gsec:.0f} | {drift:.2f} | {mc if mc is None else round(mc, 2)} | {weak:.2f} | {cw}/{n} |")
print("\nverdicts:", dict(counts), f"of {len(by)} voice/language pairs; {len(rows)} sessions")
if md: open(md, "w").write("\n".join(lines) + f"\n\nverdicts: {dict(counts)}\n"); print("wrote", md)
