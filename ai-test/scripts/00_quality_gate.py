#!/usr/bin/env python3
"""
Stage 0: Quality Gate

Decides per-file whether to run the full preprocessing pipeline (VAD chunk →
normalize → silence trim → chunked ASR) or go directly to the baseline Whisper
path (whole-file, vad_filter=True).

Routing to 'processed' is triggered by ANY of:
  1. silence_fraction > SILENCE_THRESH  — significant dead air → chunking protects against hallucination
  2. max_gain_db > GAIN_THRESH          — audio needed loud loudness correction
  3. any chunk flagged needs_review      — problematic audio segments found in trim stage

If none of these apply, the file is routed to 'baseline': skip stages 01-03,
run only full-file Whisper. This avoids the ~1 word/seam loss that chunking
introduces on clean continuous speech.

Post-ASR safety net (applied in 07_score.py with --use-routing):
  Even for files routed to 'processed', if the stitched transcript has fewer than
  WORD_RATIO_MIN × baseline word count, the processed result is discarded and the
  baseline result is used instead.

Inputs  (must exist):
  data/chunks/<cat>/<name>/manifest.json   (silence fraction via speech_map)
  data/processed_norm/norm_log.json        (max gain per file)
  data/processed/trim_log.json             (needs_review flags)

Output:
  data/routing.json   { "<cat>/<name>": "baseline" | "processed" }
"""

import json, argparse
from pathlib import Path
from collections import defaultdict

ROOT          = Path("/mnt/sdb/ai-test")
CHUNKS        = ROOT / "data/chunks"
NORM_LOG      = ROOT / "data/processed_norm/norm_log.json"
TRIM_LOG      = ROOT / "data/processed/trim_log.json"
ROUTING_OUT   = ROOT / "data/routing.json"
CATS          = ["model_level_bad", "audio_level_bad", "good"]

SILENCE_THRESH      = 0.25   # >25% silence alone → process
GAIN_THRESH         = 8.0    # gain threshold — only triggers when ALSO silence > GAIN_SILENCE_MIN
GAIN_SILENCE_MIN    = 0.10   # gain trigger requires at least 10% silence too;
                             # files with <10% silence but high gain are dense speech —
                             # loudness correction helps but chunking seam cost outweighs it
WORD_RATIO_MIN      = 0.97   # safety net: fall back if processed kept <97% of baseline words


def load_indexes():
    nlog = json.loads(NORM_LOG.read_text())
    tlog = json.loads(TRIM_LOG.read_text())

    max_gain = defaultdict(float)
    for e in nlog:
        key = f"{e['cat']}/{e['file'].split('/')[0]}"
        max_gain[key] = max(max_gain[key], abs(e["gain_db"]))

    needs_review = defaultdict(bool)
    for e in tlog:
        if e.get("needs_review"):
            key = f"{e['cat']}/{e['file'].split('/')[0]}"
            needs_review[key] = True

    return max_gain, needs_review


def silence_fraction(manifest: dict) -> float:
    sm  = manifest.get("speech_map", [])
    dur = manifest["chunks"][-1]["end"]
    if dur <= 0:
        return 1.0
    speech = sum(r["end"] - r["start"] for r in sm)
    return max(0.0, 1.0 - speech / dur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="all",
                    choices=["model_level_bad", "audio_level_bad", "good", "all"])
    ap.add_argument("--dry-run", action="store_true",
                    help="Print decisions without writing routing.json")
    args = ap.parse_args()
    run_cats = CATS if args.cat == "all" else [args.cat]

    max_gain, needs_review = load_indexes()

    routing   = {}
    counts    = {"baseline": 0, "processed": 0}
    reasons   = []

    for cat in run_cats:
        for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
            name = mf.parent.name
            key  = f"{cat}/{name}"
            m    = json.loads(mf.read_text())

            sf  = silence_fraction(m)
            mg  = max_gain.get(key, 0.0)
            rev = needs_review.get(key, False)

            trigger_silence = sf > SILENCE_THRESH
            trigger_gain    = mg > GAIN_THRESH and sf > GAIN_SILENCE_MIN
            trigger_review  = rev

            if trigger_silence or trigger_gain or trigger_review:
                decision = "processed"
                why = []
                if trigger_silence: why.append(f"silence={sf*100:.1f}%>{SILENCE_THRESH*100:.0f}%")
                if trigger_gain:    why.append(f"gain={mg:.1f}dB>{GAIN_THRESH:.0f}dB AND silence={sf*100:.1f}%>{GAIN_SILENCE_MIN*100:.0f}%")
                if trigger_review:  why.append("needs_review")
            else:
                decision = "baseline"
                why = [f"silence={sf*100:.1f}%  gain={mg:.1f}dB  clean"]

            routing[key]  = decision
            counts[decision] += 1
            reasons.append((cat, name, decision, ", ".join(why)))

    # Print summary
    col_w = max(len(r[1]) for r in reasons)
    print(f"\n{'File':<{col_w+25}}  {'Route':<10}  Reason")
    print("-" * (col_w + 55))
    for cat, name, decision, why in sorted(reasons, key=lambda x: (x[2], x[0], x[1])):
        flag = "→ FULL PIPELINE" if decision == "processed" else "→ SKIP STAGES 01-03"
        print(f"  {cat}/{name:<{col_w}}  {flag:<20}  {why}")

    print(f"\nTotal: {counts['baseline']} routed to baseline  |  "
          f"{counts['processed']} routed to processed")
    print(f"\nSafety net (applied at score time): "
          f"even 'processed' files fall back to baseline if "
          f"processed_words / baseline_words < {WORD_RATIO_MIN}")

    if not args.dry_run:
        ROUTING_OUT.write_text(json.dumps(routing, indent=2, ensure_ascii=False))
        print(f"\nRouting written → {ROUTING_OUT}")
    else:
        print("\n[dry-run] routing.json NOT written")


if __name__ == "__main__":
    main()
