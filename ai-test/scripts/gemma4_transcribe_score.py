#!/usr/bin/env python3
"""
Standalone Gemma4 12B transcription + WER/CER scoring.

Transcribes every file in data/converted/ using 30s overlapping chunks
with LLM-based seam stitching (Gemma4 merges its own overlapping outputs).
Scores against references/ using the same Arabic text normalizer as the
main pipeline.

Outputs:
  results/gemma4_standalone/<cat>/<name>_chunks/  per-chunk .txt cache
  results/gemma4_standalone/<cat>/<name>.txt       final stitched transcript
  results/gemma4_standalone/scores.csv             WER / CER per file

RESUME: re-running skips files whose .txt already exists and is marked
complete. Delete a file's _chunks/ folder + .txt to force a redo.

Usage:
  python scripts/gemma4_transcribe_score.py
  python scripts/gemma4_transcribe_score.py --cat good
  python scripts/gemma4_transcribe_score.py --redo          # ignore cache
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

ROOT      = Path("/mnt/sdb/ai-test")
CONVERTED = ROOT / "data/converted"
REFS      = ROOT / "references"
OUT_ROOT  = ROOT / "results/gemma4_standalone"
CATS      = ["model_level_bad", "audio_level_bad", "good"]

MODEL_ID    = "google/gemma-4-12B-it"
HF_HOME     = "/mnt/sdb/hf_cache"
CHUNK_S     = 30
OVERLAP_S   = 5
MAX_NEW     = 512
STITCH_MAX  = 2048
SR          = 16000
GEN_GUARDS  = dict(do_sample=False, repetition_penalty=1.3, no_repeat_ngram_size=3)

TRANSCRIBE_PROMPT = (
    "Transcribe the audio verbatim in the original spoken language(s). "
    "The audio may contain Arabic, English, or code-switched Arabic-English medical speech. "
    "Do NOT translate. Do NOT add explanations, commentary, or headings. "
    "Output only the transcription text exactly as spoken."
)
STITCH_SYSTEM = (
    "You are given the TAIL of one speech transcript and the HEAD of the next. "
    "These two audio chunks overlapped by a few seconds, so the same speech appears "
    "at the end of TAIL and the start of HEAD. Remove the duplicated overlap so the "
    "text reads continuously. Rules: do NOT paraphrase, translate, summarize, correct, "
    "or add words. Preserve original wording verbatim. "
    "Output ONLY the merged seam text (the joined result, nothing else)."
)
SEAM_CHARS = 400   # chars from each side to feed; covers ~5 s of speech comfortably

sys.path.insert(0, str(ROOT / "scripts"))
from normalize_text import normalize


# ── Model ──────────────────────────────────────────────────────────────────────

def load_model():
    os.environ.setdefault("HF_HOME", HF_HOME)
    from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration
    print("Loading Gemma4 12B (BF16) …", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    # Note: bitsandbytes 4-bit quantization is incompatible with Gemma4's
    # multimodal masked_scatter_ op — crashes during inference, not loading.
    # BF16 with device_map="auto" offloads overflow layers to CPU and works reliably.
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map="auto", torch_dtype=torch.bfloat16,
    ).eval()
    print("  loaded: BF16", flush=True)
    return processor, model


def _infer(processor, model, messages, max_new) -> str:
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    for k, v in inputs.items():
        if torch.is_tensor(v) and v.dtype == torch.uint8:
            inputs[k] = v.to(torch.bfloat16)
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new, **GEN_GUARDS)
    return processor.decode(out[0][input_len:], skip_special_tokens=True).strip()


def transcribe_chunk(processor, model, wav_path: Path) -> str:
    messages = [{"role": "user", "content": [
        {"type": "text",  "text":  TRANSCRIBE_PROMPT},
        {"type": "audio", "audio": str(wav_path)},
    ]}]
    return _infer(processor, model, messages, MAX_NEW)


def llm_stitch_seam(processor, model, merged: str, next_chunk: str) -> str:
    """Merge only at the seam: last SEAM_CHARS of merged + first SEAM_CHARS of next_chunk."""
    tail = merged[-SEAM_CHARS:]
    head = next_chunk[:SEAM_CHARS]
    user = f"TAIL:\n{tail}\n\nHEAD:\n{head}\n\nMerged seam:"
    messages = [
        {"role": "system", "content": STITCH_SYSTEM},
        {"role": "user",   "content": user},
    ]
    seam = _infer(processor, model, messages, 256)
    # splice: prefix unchanged + seam + remainder of next_chunk
    prefix    = merged[:-SEAM_CHARS] if len(merged) > SEAM_CHARS else ""
    remainder = next_chunk[SEAM_CHARS:] if len(next_chunk) > SEAM_CHARS else ""
    return prefix + seam + (" " if remainder and not seam.endswith(" ") else "") + remainder


# ── Audio helpers ───────────────────────────────────────────────────────────────

def get_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-i", str(path), "-show_entries", "format=duration",
         "-v", "quiet", "-of", "csv=p=0"],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def slice_wav(src: Path, out: Path, start_s: float, dur_s: float):
    if out.exists() and out.stat().st_size > 0:
        return
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src),
         "-ss", str(start_s), "-t", str(dur_s),
         "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )


# ── Per-file transcription ──────────────────────────────────────────────────────

def is_complete(txt_path: Path, prog_path: Path) -> bool:
    if not txt_path.exists():
        return False
    if prog_path.exists():
        try:
            return json.loads(prog_path.read_text()).get("complete") is True
        except Exception:
            return False
    return True  # transcript exists, no progress file → older run, treat as done


def transcribe_file(audio_path: Path, out_dir: Path,
                    processor, model) -> str:
    chunks_dir = out_dir / (audio_path.stem + "_chunks")
    txt_path   = out_dir / (audio_path.stem + ".txt")
    prog_path  = out_dir / (audio_path.stem + ".progress")
    chunks_dir.mkdir(parents=True, exist_ok=True)

    duration = get_duration(audio_path)
    step     = CHUNK_S - OVERLAP_S
    n        = max(1, math.ceil((duration - OVERLAP_S) / step))

    raw_texts = []
    for i in range(n):
        chunk_txt = chunks_dir / f"chunk_{i:03d}.txt"
        if chunk_txt.exists() and chunk_txt.stat().st_size > 0:
            raw_texts.append(chunk_txt.read_text(encoding="utf-8").strip())
            continue

        chunk_wav = chunks_dir / f"chunk_{i:03d}.wav"
        start_s   = i * step
        slice_wav(audio_path, chunk_wav, start_s, CHUNK_S)

        txt = transcribe_chunk(processor, model, chunk_wav)
        chunk_txt.write_text(txt + "\n", encoding="utf-8")
        raw_texts.append(txt)
        prog_path.write_text(json.dumps({"chunks_done": i+1, "n": n, "complete": False}))

    if len(raw_texts) == 1:
        merged = raw_texts[0]
    else:
        merged = raw_texts[0]
        for i in range(1, len(raw_texts)):
            merged = llm_stitch_seam(processor, model, merged, raw_texts[i])

    txt_path.write_text(merged + "\n", encoding="utf-8")
    prog_path.write_text(json.dumps({"chunks_done": n, "n": n, "complete": True}))
    return merged


# ── Scoring ────────────────────────────────────────────────────────────────────

def score_file(ref_raw: str, hyp_raw: str) -> dict:
    import jiwer
    ref = normalize(ref_raw, "standard")
    hyp = normalize(hyp_raw, "standard")
    if not ref.strip():
        return dict(wer=None, cer=None, ref_words=0, hyp_words=0, error="empty_ref")
    if not hyp.strip():
        return dict(wer=1.0, cer=1.0,
                    ref_words=len(ref.split()), hyp_words=0, error=None)
    return dict(
        wer=round(jiwer.wer(ref, hyp), 4),
        cer=round(jiwer.cer(ref, hyp), 4),
        ref_words=len(ref.split()),
        hyp_words=len(hyp.split()),
        error=None,
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cat", default="all",
                   choices=["model_level_bad", "audio_level_bad", "good", "all"])
    p.add_argument("--redo", action="store_true",
                   help="Re-transcribe even if output already exists")
    return p.parse_args()


def main():
    args     = parse_args()
    run_cats = CATS if args.cat == "all" else [args.cat]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    processor, model = load_model()
    rows = []

    for cat in run_cats:
        cat_out = OUT_ROOT / cat
        cat_out.mkdir(exist_ok=True)
        print(f"\n=== {cat} ===")

        for audio_path in sorted((CONVERTED / cat).glob("*.flac")):
            name     = audio_path.stem
            ref_path = REFS / cat / f"{name}.txt"
            if not ref_path.exists():
                print(f"  WARN: no reference for {name}, skipping")
                continue

            txt_path  = cat_out / f"{name}.txt"
            prog_path = cat_out / f"{name}.progress"

            if not args.redo and is_complete(txt_path, prog_path):
                hyp_raw = txt_path.read_text(encoding="utf-8").strip()
            else:
                t0      = time.time()
                hyp_raw = transcribe_file(audio_path, cat_out, processor, model)
                elapsed = time.time() - t0

            ref_raw = ref_path.read_text(encoding="utf-8").strip()
            metrics = score_file(ref_raw, hyp_raw)
            metrics.update(cat=cat, file=name)
            rows.append(metrics)

            wer_s = f"{metrics['wer']:.1%}" if metrics["wer"] is not None else "n/a"
            cer_s = f"{metrics['cer']:.1%}" if metrics["cer"] is not None else "n/a"
            print(f"  {name:<30}  WER={wer_s:<8} CER={cer_s}", flush=True)

    # Write CSV
    csv_path = OUT_ROOT / "scores.csv"
    fields   = ["cat", "file", "wer", "cer", "ref_words", "hyp_words", "error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nScores → {csv_path}  ({len(rows)} files)")

    # Summary
    valid = [r for r in rows if r["wer"] is not None]
    if valid:
        mean_wer = sum(r["wer"] for r in valid) / len(valid)
        mean_cer = sum(r["cer"] for r in valid) / len(valid)
        print(f"\n=== Gemma4 12B — {len(valid)} files ===")
        print(f"  Mean WER: {mean_wer:.1%}")
        print(f"  Mean CER: {mean_cer:.1%}")
        for cat in run_cats:
            cr = [r for r in valid if r["cat"] == cat]
            if cr:
                print(f"  {cat:<20}  WER={sum(r['wer'] for r in cr)/len(cr):.1%}  "
                      f"({len(cr)} files)")

    print("\n--- done ---")


if __name__ == "__main__":
    main()
