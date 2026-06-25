#!/usr/bin/env python3
"""
Stage 4: ASR on both models, both conditions.

Models:
  whisper  — faster-whisper large-v3 (local GPU)
  qwen     — Qwen3-ASR-1.7B via vLLM OpenAI-compatible API at localhost:8000

Conditions:
  baseline  — whole data/converted/<cat>/<name>.flac fed to ASR
  processed — per-chunk data/processed/<cat>/<name>/chunk_NNN.flac fed to ASR

Outputs:
  results/asr/<cat>/<name>/baseline.<model>.json
  results/asr/<cat>/<name>/chunk_NNN.<model>.json   (processed path)

Segment JSON schema (per file):
  {source_audio, model, condition, chunk_index (processed only),
   language_detected, segments: [{id, start, end, text,
     avg_logprob, no_speech_prob, compression_ratio,  ← Whisper only
     words: [{word, start, end, probability}]}]}

Run flags:
  --model   whisper|qwen|both       (default: both)
  --cond    baseline|processed|both (default: both)
  --cat     model_level_bad|audio_level_bad|good|all (default: all)

Usage:
  python 04_asr.py
  python 04_asr.py --model whisper --cond processed
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT      = Path("/mnt/sdb/ai-test")
CHUNKS    = ROOT / "data/chunks"
CONVERTED = ROOT / "data/converted"
PROCESSED = ROOT / "data/processed"
ASR_OUT   = ROOT / "results/asr"
ROUTING   = ROOT / "data/routing.json"
SR        = 16000
CATS      = ["model_level_bad", "audio_level_bad", "good"]

WHISPER_MODEL_ID = "large-v3"
QWEN_BASE_URL    = "http://localhost:8000/v1"
QWEN_MODEL_ID    = "Qwen/Qwen3-ASR-1.7B"

# ── Whisper ────────────────────────────────────────────────────────────────────

def load_whisper():
    from faster_whisper import WhisperModel
    print("Loading Whisper large-v3 …", flush=True)
    return WhisperModel(WHISPER_MODEL_ID, device="cuda", compute_type="float16")


def transcribe_whisper(model, audio: np.ndarray, vad_filter: bool) -> dict:
    """Return segment list with all confidence fields."""
    segs, info = model.transcribe(
        audio,
        language=None,                       # auto-detect
        word_timestamps=True,
        condition_on_previous_text=False,    # REQUIRED — prevents hallucination cascades
        vad_filter=vad_filter,
        without_timestamps=False,
    )
    segments = []
    for i, s in enumerate(segs):
        words = []
        if s.words:
            words = [dict(word=w.word, start=round(w.start, 3),
                          end=round(w.end, 3), probability=round(w.probability, 4))
                     for w in s.words]
        segments.append(dict(
            id=i,
            start=round(s.start, 3),
            end=round(s.end, 3),
            text=s.text.strip(),
            avg_logprob=round(s.avg_logprob, 4),
            no_speech_prob=round(s.no_speech_prob, 4),
            compression_ratio=round(s.compression_ratio, 4),
            words=words,
        ))
    return dict(language_detected=info.language, segments=segments)


# ── Qwen3-ASR ──────────────────────────────────────────────────────────────────

def load_qwen():
    from openai import OpenAI
    print("Connecting to Qwen3-ASR vLLM at localhost:8000 …", flush=True)
    client = OpenAI(base_url=QWEN_BASE_URL, api_key="EMPTY")
    # Verify the server is up
    try:
        client.models.list()
    except Exception as e:
        print(f"ERROR: Could not connect to vLLM server: {e}", file=sys.stderr)
        sys.exit(1)
    return client


def transcribe_qwen(client, audio_path: Path) -> dict:
    """Transcribe via vLLM audio endpoint. Returns a single segment (no word timestamps)."""
    with open(audio_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model=QWEN_MODEL_ID,
            file=(audio_path.name, f, "audio/flac"),
            response_format="json",
        )
    text = (resp.text or "").strip() if hasattr(resp, "text") else ""
    # vLLM returns a single text blob; emit as one segment with no timing info.
    segments = []
    if text:
        segments.append(dict(
            id=0,
            start=0.0,
            end=0.0,
            text=text,
            avg_logprob=None,
            no_speech_prob=None,
            compression_ratio=None,
            words=[],
        ))
    return dict(language_detected=None, segments=segments)


# ── I/O helpers ────────────────────────────────────────────────────────────────

def load_audio(path: Path) -> np.ndarray:
    x, _ = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


def write_result(out_path: Path, payload: dict):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def already_done(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 10


# ── Per-condition runners ───────────────────────────────────────────────────────

def run_baseline_whisper(whisper, cat, name, mf_path):
    audio_path = CONVERTED / cat / f"{name}.flac"
    out_path   = ASR_OUT / cat / name / f"baseline.whisper.json"
    if already_done(out_path):
        print(f"    skip (exists)  baseline/whisper/{cat}/{name}")
        return
    audio = load_audio(audio_path)
    result = transcribe_whisper(whisper, audio, vad_filter=True)
    write_result(out_path, dict(
        source_audio=str(audio_path), model="whisper",
        condition="baseline", **result))
    print(f"    done  baseline/whisper/{cat}/{name}  "
          f"segs={len(result['segments'])}")


def run_baseline_qwen(qwen, cat, name):
    audio_path = CONVERTED / cat / f"{name}.flac"
    out_path   = ASR_OUT / cat / name / f"baseline.qwen.json"
    if already_done(out_path):
        print(f"    skip (exists)  baseline/qwen/{cat}/{name}")
        return
    result = transcribe_qwen(qwen, audio_path)
    write_result(out_path, dict(
        source_audio=str(audio_path), model="qwen",
        condition="baseline", **result))
    print(f"    done  baseline/qwen/{cat}/{name}  "
          f"segs={len(result['segments'])}")


def run_processed_whisper(whisper, cat, name, manifest):
    for ch in manifest["chunks"]:
        out_path = ASR_OUT / cat / name / f"{Path(ch['file']).stem}.whisper.json"
        if already_done(out_path):
            continue
        chunk_path = PROCESSED / cat / name / ch["file"]
        if not chunk_path.exists():
            print(f"    WARN: missing {chunk_path}", file=sys.stderr)
            continue
        audio  = load_audio(chunk_path)
        result = transcribe_whisper(whisper, audio, vad_filter=False)
        write_result(out_path, dict(
            source_audio=str(chunk_path), model="whisper",
            condition="processed", chunk_index=ch["index"], **result))
    print(f"    done  processed/whisper/{cat}/{name}  "
          f"chunks={len(manifest['chunks'])}")


def run_processed_qwen(qwen, cat, name, manifest):
    for ch in manifest["chunks"]:
        out_path = ASR_OUT / cat / name / f"{Path(ch['file']).stem}.qwen.json"
        if already_done(out_path):
            continue
        chunk_path = PROCESSED / cat / name / ch["file"]
        if not chunk_path.exists():
            print(f"    WARN: missing {chunk_path}", file=sys.stderr)
            continue
        result = transcribe_qwen(qwen, chunk_path)
        write_result(out_path, dict(
            source_audio=str(chunk_path), model="qwen",
            condition="processed", chunk_index=ch["index"], **result))
    print(f"    done  processed/qwen/{cat}/{name}  "
          f"chunks={len(manifest['chunks'])}")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="both",
                   choices=["whisper", "qwen", "both"])
    p.add_argument("--cond",  default="both",
                   choices=["baseline", "processed", "both"])
    p.add_argument("--cat",   default="all",
                   choices=["model_level_bad", "audio_level_bad", "good", "all"])
    return p.parse_args()


def main():
    args     = parse_args()
    run_cats = CATS if args.cat == "all" else [args.cat]
    routing  = json.loads(ROUTING.read_text()) if ROUTING.exists() else {}

    whisper = load_whisper() if args.model in ("whisper", "both") else None
    qwen    = load_qwen()    if args.model in ("qwen",    "both") else None

    for cat in run_cats:
        print(f"\n=== {cat} ===")
        for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
            name = mf.parent.name
            m    = json.loads(mf.read_text())
            gate = routing.get(f"{cat}/{name}", "processed")

            # Baseline-routed files: only need the baseline condition, never processed chunks
            if gate == "baseline" and args.cond == "processed":
                print(f"  skip processed (gate=baseline)  {cat}/{name}")
                continue

            if gate != "baseline" and not m["chunks"]:
                print(f"  skip (no chunks)  {cat}/{name}")
                continue

            print(f"  {cat}/{name}  gate={gate}")

            if args.cond in ("baseline", "both"):
                if whisper:
                    run_baseline_whisper(whisper, cat, name, mf)
                if qwen:
                    run_baseline_qwen(qwen, cat, name)

            if args.cond in ("processed", "both") and gate != "baseline":
                if whisper:
                    run_processed_whisper(whisper, cat, name, m)
                if qwen:
                    run_processed_qwen(qwen, cat, name, m)

    print("\n--- stage 4 done ---")


if __name__ == "__main__":
    main()
