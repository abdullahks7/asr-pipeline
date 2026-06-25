#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path("/mnt/sdb/ai-test")
CHUNKS = ROOT / "data/chunks"
CONV   = ROOT / "data/converted"
MIN_CHUNK_S, MAX_CHUNK_S = 4.0, 20.0
CATS = ["model_level_bad", "audio_level_bad", "good"]

all_durs = []
print(f"{'file':40} {'orig_s':>7} {'n':>4} {'retain%':>7} {'<4s':>4} {'~20s':>5} {'med_s':>6}")
print("-" * 80)
for cat in CATS:
    cat_durs = []
    for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
        m = json.loads(mf.read_text())
        durs = [c["dur"] for c in m["chunks"]]
        if not durs:
            print(f"{cat[:6]}/{mf.parent.name:33} {'--':>7} {0:>4} {'EMPTY':>7}")
            continue
        orig = CONV / cat / f"{mf.parent.name}.flac"
        orig_s = sf.info(orig).duration if orig.exists() else 0
        speech_s = sum(durs)
        n_short = sum(d < MIN_CHUNK_S for d in durs)
        n_max   = sum(d >= MAX_CHUNK_S - 0.5 for d in durs)
        retain  = 100 * speech_s / orig_s if orig_s else 0
        print(f"{cat[:6]}/{mf.parent.name:33} {orig_s:7.0f} {len(durs):4d} "
              f"{retain:6.0f}% {n_short:4d} {n_max:5d} {np.median(durs):6.1f}")
        cat_durs += durs
        all_durs += durs
    if cat_durs:
        a = np.array(cat_durs)
        print(f"  >> {cat}: {len(a)} chunks, median {np.median(a):.1f}s, "
              f"{(a < MIN_CHUNK_S).mean()*100:.0f}% under 4s\n")

a = np.array(all_durs)
print("=" * 80)
print(f"TOTAL {len(a)} chunks | median {np.median(a):.1f}s | mean {a.mean():.1f}s | "
      f"min {a.min():.1f}s | max {a.max():.1f}s")
print(f"under 4s: {(a<4).sum()} ({(a<4).mean()*100:.0f}%)  |  "
      f"near 20s cap: {(a>=19.5).sum()} ({(a>=19.5).mean()*100:.0f}%)")
