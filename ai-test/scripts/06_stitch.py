#!/usr/bin/env python3
"""
Stage 6: stitch per-chunk postprocessed transcripts into one file-level hypothesis.

For each file × model, reads the postprocessed chunk JSONs (results/postprocessed/)
and the manifest (data/chunks/) to:
  1. Sort chunks by chunk_index.
  2. Remove duplicate words from the 200ms lead-in overlap at each chunk seam
     using start_file timestamps. Words whose end_file <= prev_chunk_end are dropped.
  3. Concatenate remaining segment texts with a single space separator.
  4. Write plain-text hypotheses to results/stitched/.

Also copies the baseline (un-chunked) postprocessed text straight to stitched/
with the same naming convention, so the scorer has a uniform input.

Outputs:
  results/stitched/<cat>/<name>/processed.<model>.txt
  results/stitched/<cat>/<name>/baseline.<model>.txt

Run flags:
  --model   whisper|qwen|both
  --cat     model_level_bad|audio_level_bad|good|all
"""

import argparse
import json
from pathlib import Path

ROOT    = Path("/mnt/sdb/ai-test")
PP_OUT  = ROOT / "results/postprocessed"
CHUNKS  = ROOT / "data/chunks"
STITCH  = ROOT / "results/stitched"
ROUTING = ROOT / "data/routing.json"
CATS    = ["model_level_bad", "audio_level_bad", "good"]


# ── Overlap de-duplication ─────────────────────────────────────────────────────

def dedup_words(words: list, boundary_end_f: float) -> list:
    """Drop words whose end_file timestamp falls at or before the seam boundary."""
    return [w for w in words if w.get("end", boundary_end_f + 1) > boundary_end_f]


def words_to_text(words: list) -> str:
    return " ".join(w["word"].strip() for w in words if w.get("word", "").strip())


def stitch_chunks(chunk_jsons: list, manifest_chunks: list) -> str:
    """
    Merge per-chunk segment lists into one file-level text.
    chunk_jsons: list of parsed JSON dicts, sorted by chunk_index.
    manifest_chunks: the chunks[] array from manifest.json (same order).
    """
    texts = []
    prev_chunk_end = 0.0   # end of the PREVIOUS chunk (in full-file coords, no overlap)

    for data, ch_meta in zip(chunk_jsons, manifest_chunks):
        # The seam boundary: words from this chunk that end before this point
        # are duplicated from the previous chunk's tail and should be dropped.
        seam = prev_chunk_end   # = ch_meta["start"] - ch_meta["overlap_s"] + overlap_s
                                 # but simpler: seam is the end of previous non-overlap region

        segs = data.get("segments", [])
        chunk_words = []

        for seg in segs:
            seg_words = seg.get("words", [])
            if seg_words:
                # Use word timestamps to drop overlap region duplicates
                kept = dedup_words(seg_words, seam)
                chunk_words.extend(kept)
            else:
                # No word timestamps: fall back to segment-level dedup
                seg_end_f = seg.get("end_file", seg.get("end", 0.0))
                if seg_end_f > seam:
                    chunk_words.append({"word": seg.get("text", ""), "end": seg_end_f})

        chunk_text = words_to_text(chunk_words).strip()
        if chunk_text:
            texts.append(chunk_text)

        # Update seam for next chunk: the nominal end of this chunk (no overlap applied)
        prev_chunk_end = ch_meta["end"]

    return " ".join(texts)


# ── Baseline passthrough ────────────────────────────────────────────────────────

def stitch_baseline(data: dict) -> str:
    """Baseline is a single file — just join all segment texts."""
    segs = data.get("segments", [])
    parts = []
    for seg in segs:
        t = seg.get("text", "").strip()
        if t:
            parts.append(t)
    return " ".join(parts)


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="both",
                   choices=["whisper", "qwen", "both"])
    p.add_argument("--cat",   default="all",
                   choices=["model_level_bad", "audio_level_bad", "good", "all"])
    return p.parse_args()


def main():
    args     = parse_args()
    run_cats = CATS if args.cat == "all" else [args.cat]
    models   = ["whisper", "qwen"] if args.model == "both" else [args.model]
    routing  = json.loads(ROUTING.read_text()) if ROUTING.exists() else {}

    n_written = 0
    for cat in run_cats:
        print(f"\n=== {cat} ===")
        for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
            name = mf.parent.name
            m    = json.loads(mf.read_text())
            mc   = m["chunks"]                   # manifest chunk list, sorted by index
            gate = routing.get(f"{cat}/{name}", "processed")
            out_dir = STITCH / cat / name
            out_dir.mkdir(parents=True, exist_ok=True)

            for model_name in models:
                suffix = f".{model_name}.json"

                # ── processed (skip for baseline-routed files) ──
                if gate == "baseline":
                    print(f"  skip processed stitch (gate=baseline)  {model_name}/{cat}/{name}")
                else:
                    chunk_jsons = []
                    for ch in sorted(mc, key=lambda c: c["index"]):
                        p = PP_OUT / cat / name / f"{Path(ch['file']).stem}{suffix}"
                        if p.exists():
                            chunk_jsons.append((json.loads(p.read_text()), ch))
                    if chunk_jsons:
                        datas, metas = zip(*chunk_jsons)
                        text = stitch_chunks(list(datas), list(metas))
                        out  = out_dir / f"processed.{model_name}.txt"
                        out.write_text(text, encoding="utf-8")
                        n_written += 1
                        print(f"  processed/{model_name}/{cat}/{name}  "
                              f"chunks={len(chunk_jsons)}  chars={len(text)}")

                # ── baseline ──
                bp = PP_OUT / cat / name / f"baseline{suffix}"
                if bp.exists():
                    data = json.loads(bp.read_text())
                    text = stitch_baseline(data)
                    out  = out_dir / f"baseline.{model_name}.txt"
                    out.write_text(text, encoding="utf-8")
                    n_written += 1
                    print(f"  baseline/{model_name}/{cat}/{name}  chars={len(text)}")

    print(f"\n--- stage 6 done ---  files_written={n_written}")


if __name__ == "__main__":
    main()
