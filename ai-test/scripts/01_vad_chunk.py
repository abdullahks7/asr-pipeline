#!/usr/bin/env python3
# Stage 1: Silero VAD analysis + chunking.
# Reads data/converted/<cat>/*.flac, writes chunks + a manifest per file into
# data/chunks/<cat>/<name>/. The manifest's speech map is reused by Stages 2 & 3.

import json
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

ROOT    = Path("/mnt/sdb/ai-test")
CONV    = ROOT / "data/converted"
OUT     = ROOT / "data/chunks"
ROUTING = ROOT / "data/routing.json"
SR      = 16000
CATS    = ["model_level_bad", "audio_level_bad", "good"]

# chunking params (from the preprocessing doc)
GAP_TRIGGER_MS = 600      # min silence that triggers a cut
MIN_CHUNK_S    = 4.0
MAX_CHUNK_S    = 20.0
MIN_SPEECH_MS  = 250      # ignore speech blips shorter than this
SPEECH_PAD_MS  = 30
OVERLAP_S      = 0.2      # 200ms acoustic lead-in prepended at each boundary
WINDOW         = 512      # silero window size at 16k


def per_window_probs(model, wav):
    model.reset_states()
    t = torch.from_numpy(wav)
    probs = []
    for i in range(0, len(wav), WINDOW):
        c = t[i:i + WINDOW]
        if len(c) < WINDOW:
            c = torch.nn.functional.pad(c, (0, WINDOW - len(c)))
        with torch.no_grad():
            probs.append(model(c, SR).item())
    return np.array(probs)


def adaptive_threshold(probs):
    # find the valley between the silence cluster (~0) and speech cluster (~1)
    hist, edges = np.histogram(probs, bins=20, range=(0, 1))
    k = np.array([1, 2, 3, 2, 1], float); k /= k.sum()
    sm = np.convolve(hist, k, mode="same")
    low_peak = int(np.argmax(sm[:7]))           # 0.00-0.35
    high_peak = 13 + int(np.argmax(sm[13:]))    # 0.65-1.00
    if sm[high_peak] < 1:                        # almost no speech-like frames
        return 0.30, "fallback_noisy"
    if high_peak <= low_peak:
        return 0.50, "default"
    valley = low_peak + int(np.argmin(sm[low_peak:high_peak + 1]))
    thr = min(0.60, max(0.30, float(edges[valley])))
    return thr, "adaptive"


def merge_to_chunks(speech):
    # silero already split at >=600ms gaps and capped at 20s; merge any chunk
    # under MIN_CHUNK_S with the next, as long as we stay under MAX_CHUNK_S.
    chunks, cur = [], None
    for seg in speech:
        if cur is None:
            cur = dict(start=seg["start"], end=seg["end"])
        elif (cur["end"] - cur["start"]) < MIN_CHUNK_S and (seg["end"] - cur["start"]) <= MAX_CHUNK_S:
            cur["end"] = seg["end"]
        else:
            chunks.append(cur); cur = dict(start=seg["start"], end=seg["end"])
    if cur:
        chunks.append(cur)
    return chunks


def main():
    routing = json.loads(ROUTING.read_text()) if ROUTING.exists() else {}
    model = load_silero_vad()
    total_files = total_chunks = empty = 0

    for cat in CATS:
        in_dir = CONV / cat
        if not in_dir.exists():
            continue
        for f in sorted(in_dir.glob("*.flac")):
            name = f.stem
            if routing.get(f"{cat}/{name}") == "baseline":
                print(f"  skip (gate=baseline)  {cat}/{name}")
                continue
            total_files += 1
            wav, _ = sf.read(f, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)

            probs = per_window_probs(model, wav)
            thr, mode = adaptive_threshold(probs)

            speech = get_speech_timestamps(
                torch.from_numpy(wav), model, sampling_rate=SR,
                threshold=thr,
                min_silence_duration_ms=GAP_TRIGGER_MS,
                max_speech_duration_s=MAX_CHUNK_S,
                min_speech_duration_ms=MIN_SPEECH_MS,
                speech_pad_ms=SPEECH_PAD_MS,
                return_seconds=True,
            )

            out_dir = OUT / cat / f.stem
            out_dir.mkdir(parents=True, exist_ok=True)

            if not speech:
                empty += 1
                (out_dir / "manifest.json").write_text(json.dumps(
                    dict(source=str(f), threshold=thr, mode=mode,
                         note="no speech detected", chunks=[], speech_map=[]),
                    indent=2))
                print(f"  [EMPTY] {cat}/{f.stem}  (thr={thr:.2f}, {mode})")
                continue

            chunks = merge_to_chunks(speech)
            manifest = []
            for ci, ch in enumerate(chunks):
                ov = OVERLAP_S if ci > 0 else 0.0
                start = max(0.0, ch["start"] - ov)
                s, e = int(start * SR), int(ch["end"] * SR)
                cpath = out_dir / f"chunk_{ci:03d}.flac"
                sf.write(cpath, wav[s:e], SR)
                manifest.append(dict(index=ci, file=cpath.name,
                                     start=round(start, 3), end=round(ch["end"], 3),
                                     overlap_s=ov,
                                     dur=round(ch["end"] - start, 3)))
            total_chunks += len(chunks)
            (out_dir / "manifest.json").write_text(json.dumps(
                dict(source=str(f), threshold=round(thr, 3), mode=mode,
                     chunks=manifest, speech_map=speech), indent=2))
            print(f"  ok  {cat}/{f.stem}  ->  {len(chunks)} chunk(s)  (thr={thr:.2f}, {mode})")

    print(f"\n--- stage 1 done ---  files={total_files}  chunks={total_chunks}  empty={empty}")


if __name__ == "__main__":
    main()
