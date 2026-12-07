# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Turn full_matrix.csv from audit/likeness_audit.py into an auditable Markdown record.

Method-only rebuild of the report generator: per-candidate top matches, per-reference worst case, banding
counts, and a SHA-256 fingerprint of every candidate sample so the audited recordings cannot be silently
swapped later. It names no references by itself: the reference ids are whatever file names you used.

Usage: python audit/build_report.py --matrix full_matrix.csv --candidates <dir of candidate wavs> --out AUDIT.md
"""
import argparse, csv, hashlib, os
from collections import defaultdict
from datetime import date

BANDS = [(0.70, "HIGH_RISK", "Same speaker (high confidence)", "Do not ship / pull the voice"),
         (0.55, "REVIEW", "Borderline", "Blind human A/B, then decide"),
         (0.40, "low_match", "Different speaker, similar voice type", "None"),
         (-1.0, "different", "Clearly different speakers", "None")]


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""): h.update(chunk)
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", required=True); ap.add_argument("--candidates"); ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    pairs = [{"our": r["our_voice"], "ref": r["reference"], "sim": float(r["cosine"]), "verdict": r["verdict"]}
             for r in csv.DictReader(open(a.matrix))]
    by_our = defaultdict(list); top_ref = {}
    for p in pairs:
        by_our[p["our"]].append(p)
        if p["ref"] not in top_ref or p["sim"] > top_ref[p["ref"]]["sim"]: top_ref[p["ref"]] = p
    md = [f"# Voice likeness audit record ({date.today().isoformat()})", "",
          "## Method", "",
          "- Speaker embeddings: ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`), 192-dim, first 12 s of each clip, cosine similarity.",
          "- The matrix file lists only pairs at or above the REVIEW threshold; every candidate x reference pair was scored.",
          "- Limitations: only people present in the reference set can be detected; a high cosine is a strong flag, not legal proof;",
          "  ECAPA is partly deaf to audible drift, so a blind human 'sounds different' check is part of the gate.", "",
          "| Cosine | Interpretation | Action |", "|---|---|---|"]
    for lo, name, meaning, action in BANDS:
        md.append(f"| {name} (>= {lo:.2f}) | {meaning} | {action} |" if lo >= 0 else f"| {name} (< 0.40) | {meaning} | {action} |")
    md += ["", "## Headline", "",
           f"- Flagged pairs: HIGH_RISK {sum(p['verdict'] == 'HIGH_RISK' for p in pairs)}, REVIEW {sum(p['verdict'] == 'REVIEW' for p in pairs)}",
           f"- Candidates with any flagged pair: {len(by_our)}", ""]
    if a.candidates:
        md += ["## Audited samples (fingerprints)", "", "| candidate | sha256[:16] |", "|---|---|"]
        for f in sorted(os.listdir(a.candidates)):
            if f.endswith(".wav"): md.append(f"| `{f[:-4]}` | `{sha16(os.path.join(a.candidates, f))}` |")
        md.append("")
    md += ["## Top matches per flagged candidate", ""]
    for our, plist in sorted(by_our.items()):
        plist.sort(key=lambda p: -p["sim"])
        md.append(f"### `{our}`"); md += [f"- {p['sim']:.3f} {p['verdict']} ~ {p['ref']}" for p in plist[:a.top]]; md.append("")
    md += ["## Worst case per reference", ""]
    md += [f"- {p['sim']:.3f} {p['verdict']} `{p['our']}` ~ {r}" for r, p in sorted(top_ref.items(), key=lambda kv: -kv[1]["sim"])]
    open(a.out, "w").write("\n".join(md) + "\n"); print("wrote", a.out)


if __name__ == "__main__":
    main()
