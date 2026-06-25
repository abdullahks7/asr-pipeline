#!/usr/bin/env python3
"""
Stage 5: hallucination detection + salvage.

For each ASR output JSON (from Stage 4), flag segments that are likely hallucinated
using per-segment model signals (Whisper only) and VAD speech-overlap from the
pre-computed speech_map. Flagged segments are re-decoded in isolation at higher-
sensitivity VAD. Unsalvageable regions emit [inaudible] + needs_review=True.

Outputs mirror the asr/ layout under results/postprocessed/.

Run flags:
  --model   whisper|qwen|both
  --cond    baseline|processed|both
  --cat     model_level_bad|audio_level_bad|good|all
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT          = Path("/mnt/sdb/ai-test")
ASR_OUT       = ROOT / "results/asr"
PP_OUT        = ROOT / "results/postprocessed"
CHUNKS        = ROOT / "data/chunks"
CONVERTED     = ROOT / "data/converted"
PROCESSED     = ROOT / "data/processed"
ROUTING       = ROOT / "data/routing.json"
SR            = 16000
CATS          = ["model_level_bad", "audio_level_bad", "good"]

CONFIG = {
    "avg_logprob_min":         -0.80,
    "no_speech_prob_max":       0.50,
    "compression_ratio_max":    2.40,
    "min_speech_overlap":       0.20,
    "salvage_vad_threshold":    0.20,
    "salvage_min_silence_ms":   100,
    "salvage_min_speech_ms":    100,
    "salvage_speech_pad_ms":    30,
    "min_region_sec":           1.0,    # was 2.5; salvage now attempted on ≥1s gaps
    "max_salvage_depth":        2,
    "ngram_size":               3,
    "ngram_max_repeats":        3,
}

# Whisper-specific hallucination phrases (normalized lowercase, no diacritics).
# Any segment whose stripped text exactly matches one of these is flagged regardless
# of logprob — these are well-documented Whisper confabulations on near-silence audio.
HALLUCINATION_PHRASES = {
    "السلام عليكم ورحمة الله وبركاته",
    "السلام عليكم",
    "اشتركوا في القناة",
    "المترجم للقناة",
    "شكرا لمتابعتكم",
    "شكراً لمتابعتكم",
    "thank you for watching",
    "thank you very much",
    "thanks for watching",
    "i don't know what you're saying",
    "i don't know what you're talking about",
    "please subscribe",
    "subscribe to the channel",
}
GAP_TOKEN = "[inaudible]"
EPSILON   = 1e-6


# ── Detection helpers ──────────────────────────────────────────────────────────

def is_silence_hallucination(seg: dict) -> bool:
    lp = seg.get("avg_logprob")
    ns = seg.get("no_speech_prob")
    text = seg.get("text", "").strip().lower()
    # Exact-match blocklist: known Whisper confabulations independent of confidence scores
    if text in HALLUCINATION_PHRASES:
        return True
    if lp is None or ns is None:
        return False
    # AND logic: require both high no_speech_prob AND poor logprob. This is conservative
    # but necessary — Arabic medical audio with noise/code-switching has elevated
    # no_speech_prob on legitimate speech, so ns alone is not reliable.
    return ns > CONFIG["no_speech_prob_max"] and lp < CONFIG["avg_logprob_min"]


def max_consecutive_ngram_repeats(words: list, n: int) -> int:
    if len(words) < n:
        return 0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    best = run = 0
    prev = None
    for g in grams:
        run  = (run + 1) if g == prev else 1
        best = max(best, run)
        prev = g
    return best


def is_repetition_loop(seg: dict) -> bool:
    cr = seg.get("compression_ratio")
    if cr is not None and cr > CONFIG["compression_ratio_max"]:
        return True
    text  = seg.get("text", "")
    words = text.lower().split()
    return max_consecutive_ngram_repeats(words, CONFIG["ngram_size"]) > CONFIG["ngram_max_repeats"]


def speech_overlap_fraction(seg_start: float, seg_end: float, speech_map: list) -> float:
    dur = max(seg_end - seg_start, EPSILON)
    overlap = 0.0
    for region in speech_map:
        lo = max(seg_start, region["start"])
        hi = min(seg_end,   region["end"])
        if hi > lo:
            overlap += hi - lo
    return min(overlap / dur, 1.0)


def flag_segment(seg: dict, seg_start_f: float, seg_end_f: float,
                 speech_map: list, is_whisper: bool) -> dict:
    reasons = []
    if is_whisper:
        if is_silence_hallucination(seg):
            reasons.append("silence_hallucination")
        if is_repetition_loop(seg):
            reasons.append("repetition_loop")
    # Skip speech-overlap check when no timestamp info is available.
    # Qwen via vLLM returns start=end=0 per segment; after applying file_offset they
    # become equal but non-zero for chunks. Zero-duration → no timing info.
    has_timestamps = is_whisper or (seg_start_f != seg_end_f)
    if has_timestamps:
        sof = speech_overlap_fraction(seg_start_f, seg_end_f, speech_map)
        if sof < CONFIG["min_speech_overlap"]:
            reasons.append("no_speech_overlap")
        seg["speech_overlap_fraction"] = round(sof, 4)
    else:
        seg["speech_overlap_fraction"] = None
    seg["flagged"]      = len(reasons) > 0
    seg["flag_reasons"] = reasons
    return seg


# ── Salvage ────────────────────────────────────────────────────────────────────

def gap_segment(start: float, end: float, needs_review: bool = False) -> dict:
    # start/end are already in full-file coordinates
    return dict(
        start=round(start, 3), end=round(end, 3),
        start_file=round(start, 3), end_file=round(end, 3),
        text=GAP_TOKEN,
        avg_logprob=None, no_speech_prob=None, compression_ratio=None,
        words=[], speech_overlap_fraction=0.0,
        flagged=True, flag_reasons=["unsalvageable"],
        salvage_attempted=True, salvage_succeeded=False,
        needs_review=needs_review,
    )


def salvage_region(audio_full: np.ndarray, seg_start_f: float, seg_end_f: float,
                   speech_map: list, whisper_model, vad_model,
                   is_whisper: bool, depth: int) -> list:
    dur = seg_end_f - seg_start_f
    if depth >= CONFIG["max_salvage_depth"] or dur < CONFIG["min_region_sec"]:
        return [gap_segment(seg_start_f, seg_end_f, needs_review=True)]

    from silero_vad import get_speech_timestamps

    s_samp = int(seg_start_f * SR)
    e_samp = int(seg_end_f   * SR)
    clip   = audio_full[s_samp:e_samp]
    if len(clip) == 0:
        return [gap_segment(seg_start_f, seg_end_f, needs_review=True)]

    sub_regions = get_speech_timestamps(
        torch.from_numpy(clip), vad_model,
        sampling_rate=SR,
        threshold=CONFIG["salvage_vad_threshold"],
        min_silence_duration_ms=CONFIG["salvage_min_silence_ms"],
        min_speech_duration_ms=CONFIG["salvage_min_speech_ms"],
        speech_pad_ms=CONFIG["salvage_speech_pad_ms"],
        return_seconds=True,
    )

    if not sub_regions:
        return [gap_segment(seg_start_f, seg_end_f, needs_review=False)]

    results = []
    for region in sub_regions:
        rs = seg_start_f + region["start"]
        re = seg_start_f + region["end"]
        r_samp_s = int(region["start"] * SR)
        r_samp_e = int(region["end"]   * SR)
        sub_clip = clip[r_samp_s:r_samp_e]

        if is_whisper:
            from faster_whisper import WhisperModel
            sub_segs_raw, info = whisper_model.transcribe(
                sub_clip,
                language=None,
                word_timestamps=True,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            sub_segs = []
            for i, s in enumerate(sub_segs_raw):
                words = []
                if s.words:
                    words = [dict(word=w.word,
                                  start=round(rs + w.start, 3),
                                  end=round(rs + w.end,   3),
                                  probability=round(w.probability, 4))
                             for w in s.words]
                sub_segs.append(dict(
                    id=i,
                    start=round(rs + s.start, 3),
                    end=round(rs + s.end,   3),
                    start_file=round(rs + s.start, 3),
                    end_file=round(rs + s.end,   3),
                    text=s.text.strip(),
                    avg_logprob=round(s.avg_logprob, 4),
                    no_speech_prob=round(s.no_speech_prob, 4),
                    compression_ratio=round(s.compression_ratio, 4),
                    words=words,
                    salvage_attempted=True,
                    salvage_succeeded=None,
                    needs_review=False,
                ))
        else:
            # Qwen: no salvage re-decode (no local model); emit gap
            results.append(gap_segment(rs, re, needs_review=True))
            continue

        for s in sub_segs:
            s_f = s["start"]
            e_f = s["end"]
            flag_segment(s, s_f, e_f, speech_map, is_whisper=True)
            if not s["flagged"]:
                s["salvage_succeeded"] = True
                results.append(s)
            else:
                inner = salvage_region(
                    audio_full, s_f, e_f, speech_map,
                    whisper_model, vad_model, is_whisper=True,
                    depth=depth + 1,
                )
                results.extend(inner)

    return results if results else [gap_segment(seg_start_f, seg_end_f, needs_review=True)]


# ── File-level orchestrator ────────────────────────────────────────────────────

def process_asr_json(asr_path: Path, out_path: Path, speech_map: list,
                     file_offset: float, source_audio: np.ndarray,
                     whisper_model, vad_model, is_whisper: bool):
    data = json.loads(asr_path.read_text())
    segs = data.get("segments", [])

    processed_segs = []
    for seg in segs:
        seg_start_f = seg["start"] + file_offset
        seg_end_f   = seg["end"]   + file_offset
        seg["start_file"] = round(seg_start_f, 3)
        seg["end_file"]   = round(seg_end_f,   3)
        # Offset word timestamps to full-file coords so the stitcher's seam
        # comparison (word.end vs prev_chunk_end) works correctly.
        # Salvaged segments already carry file-coord word timestamps and are
        # added via processed_segs.extend(salvaged), bypassing this loop.
        for w in seg.get("words", []):
            w["start"] = round(w.get("start", 0.0) + file_offset, 3)
            w["end"]   = round(w.get("end",   0.0) + file_offset, 3)
        seg.setdefault("salvage_attempted", False)
        seg.setdefault("salvage_succeeded", None)
        seg.setdefault("needs_review",      False)

        flag_segment(seg, seg_start_f, seg_end_f, speech_map, is_whisper)

        if not seg["flagged"]:
            processed_segs.append(seg)
        else:
            seg["salvage_attempted"] = True
            salvaged = salvage_region(
                source_audio, seg_start_f, seg_end_f,
                speech_map, whisper_model, vad_model,
                is_whisper=is_whisper, depth=0,
            )
            processed_segs.extend(salvaged)

    # sort by start time (salvage may reorder slightly)
    processed_segs.sort(key=lambda s: s["start_file"])

    file_needs_review = any(s.get("needs_review") for s in processed_segs)
    out_data = dict(data)
    out_data["segments"]     = processed_segs
    out_data["needs_review"] = file_needs_review

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2, ensure_ascii=False))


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
    args    = parse_args()
    run_cats = CATS if args.cat == "all" else [args.cat]
    models   = (["whisper", "qwen"] if args.model == "both"
                else [args.model])
    conds    = (["baseline", "processed"] if args.cond == "both"
                else [args.cond])
    routing  = json.loads(ROUTING.read_text()) if ROUTING.exists() else {}

    # Load Whisper and Silero only if needed
    whisper_model = vad_model = None
    if "whisper" in models:
        from faster_whisper import WhisperModel
        from silero_vad import load_silero_vad
        print("Loading Whisper large-v3 for salvage …", flush=True)
        whisper_model = WhisperModel("large-v3", device="cuda", compute_type="float16")
        print("Loading Silero VAD …", flush=True)
        vad_model = load_silero_vad()

    n_processed = n_flagged = n_salvaged = n_gaps = 0

    for cat in run_cats:
        print(f"\n=== {cat} ===")
        for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
            name = mf.parent.name
            m    = json.loads(mf.read_text())
            speech_map = m.get("speech_map", [])
            gate = routing.get(f"{cat}/{name}", "processed")

            for model_name in models:
                is_whisper = (model_name == "whisper")
                suffix     = f".{model_name}.json"

                for cond in conds:
                    if cond == "processed" and gate == "baseline":
                        print(f"  skip processed (gate=baseline)  {model_name}/{cat}/{name}")
                        continue
                    if cond == "baseline":
                        asr_path = ASR_OUT / cat / name / f"baseline{suffix}"
                        out_path = PP_OUT  / cat / name / f"baseline{suffix}"
                        if not asr_path.exists():
                            continue
                        # baseline: segment timestamps already in full-file coords
                        audio_path = CONVERTED / cat / f"{name}.flac"
                        source_audio = np.zeros(0, dtype="float32")  # lazy-load for salvage
                        file_offset  = 0.0

                        # We need audio only if there's something to salvage; load it now
                        data_check = json.loads(asr_path.read_text())
                        has_flaggable = any(
                            (seg.get("no_speech_prob", 0) or 0) > CONFIG["no_speech_prob_max"]
                            or speech_overlap_fraction(
                                seg["start"], seg["end"], speech_map
                            ) < CONFIG["min_speech_overlap"]
                            for seg in data_check.get("segments", [])
                        )
                        if has_flaggable and audio_path.exists():
                            source_audio, _ = sf.read(str(audio_path), dtype="float32")
                            if source_audio.ndim > 1:
                                source_audio = source_audio.mean(axis=1)

                        process_asr_json(
                            asr_path, out_path, speech_map, file_offset,
                            source_audio, whisper_model, vad_model, is_whisper,
                        )
                        result = json.loads(out_path.read_text())
                        segs = result["segments"]
                        nf = sum(1 for s in segs if s.get("flagged"))
                        ng = sum(1 for s in segs if s.get("text") == GAP_TOKEN)
                        n_processed += 1; n_flagged += nf; n_gaps += ng
                        print(f"  {cond}/{model_name}/{cat}/{name}  "
                              f"segs={len(segs)}  flagged={nf}  gaps={ng}")

                    else:  # processed
                        for ch in m["chunks"]:
                            chunk_stem = Path(ch["file"]).stem
                            asr_path   = ASR_OUT / cat / name / f"{chunk_stem}{suffix}"
                            out_path   = PP_OUT  / cat / name / f"{chunk_stem}{suffix}"
                            if not asr_path.exists():
                                continue

                            file_offset = ch["start"] - ch["overlap_s"]
                            chunk_audio_path = PROCESSED / cat / name / ch["file"]
                            source_audio = np.zeros(0, dtype="float32")

                            data_check = json.loads(asr_path.read_text())
                            has_flaggable = any(
                                (seg.get("no_speech_prob", 0) or 0) > CONFIG["no_speech_prob_max"]
                                or speech_overlap_fraction(
                                    seg["start"] + file_offset,
                                    seg["end"]   + file_offset,
                                    speech_map,
                                ) < CONFIG["min_speech_overlap"]
                                for seg in data_check.get("segments", [])
                            )
                            if has_flaggable and chunk_audio_path.exists():
                                source_audio, _ = sf.read(str(chunk_audio_path), dtype="float32")
                                if source_audio.ndim > 1:
                                    source_audio = source_audio.mean(axis=1)

                            process_asr_json(
                                asr_path, out_path, speech_map, file_offset,
                                source_audio, whisper_model, vad_model, is_whisper,
                            )

                        # Count per file
                        result_files = list((PP_OUT / cat / name).glob(f"chunk_*{suffix}"))
                        total_segs = flagged = gaps = 0
                        for rf in result_files:
                            d = json.loads(rf.read_text())
                            for s in d["segments"]:
                                total_segs += 1
                                if s.get("flagged"):   flagged += 1
                                if s.get("text") == GAP_TOKEN: gaps += 1
                        n_processed += len(result_files)
                        n_flagged   += flagged
                        n_gaps      += gaps
                        print(f"  {cond}/{model_name}/{cat}/{name}  "
                              f"chunks={len(result_files)}  "
                              f"segs={total_segs}  flagged={flagged}  gaps={gaps}")

    print(f"\n--- stage 5 done ---  files={n_processed}  "
          f"flagged_segs={n_flagged}  gap_tokens={n_gaps}")


if __name__ == "__main__":
    main()
