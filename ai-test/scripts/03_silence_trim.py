#!/usr/bin/env python3
# Stage 3: adaptive per-chunk silence trimming.
# Collapses silence gaps > 2000ms to 300ms. Flags short gaps (< 800ms) between
# speech regions as high-risk (kept but logged). Reads data/processed_norm/,
# writes data/processed/ + trim_log.json.

import json
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT    = Path("/mnt/sdb/ai-test")
IN      = ROOT / "data/processed_norm"
OUT     = ROOT / "data/processed"
CHUNKS  = ROOT / "data/chunks"
ROUTING = ROOT / "data/routing.json"
SR      = 16000
CATS    = ["model_level_bad", "audio_level_bad", "good"]

FRAME_MS          = 10                          # analysis frame length
FRAME_SAMPLES     = int(SR * FRAME_MS / 1000)  # 160 samples per frame
FIXED_THRESH_DBFS = -50.0                       # starting / fallback silence threshold
ADAPT_STOP_DB     = 1.0                         # stop iterating when shift < this
MIN_SPEECH_FRAC   = 0.15                        # skip adaptive if speech < this fraction

GAP_TRIGGER_S     = 2.0    # collapse silences longer than this
KEEP_GAP_S        = 0.3    # replace collapsed silence with this much silence
HIGH_RISK_MIN_S   = 0.15   # high-risk flagging lower bound (normal word pauses below this)
HIGH_RISK_S       = 0.8    # short gaps between speech in [HIGH_RISK_MIN_S, HIGH_RISK_S) are flagged
REVIEW_FRAC       = 0.05   # flag file for review if > this fraction of duration collapsed


def rms_dbfs(frames):
    energy = np.mean(frames ** 2, axis=1)
    return 10.0 * np.log10(np.maximum(energy, 1e-10))


def adaptive_threshold(rms_db):
    thr = FIXED_THRESH_DBFS
    for _ in range(10):
        speech = rms_db >= thr
        if np.mean(speech) < MIN_SPEECH_FRAC:
            return FIXED_THRESH_DBFS, True   # skipped: too few speech frames
        silence_med = float(np.median(rms_db[~speech])) if np.any(~speech) else thr - 10.0
        speech_med  = float(np.median(rms_db[speech]))
        new_thr = float(np.clip((silence_med + speech_med) / 2.0, -70.0, -20.0))
        if abs(new_thr - thr) < ADAPT_STOP_DB:
            return new_thr, False
        thr = new_thr
    return thr, False


def get_segments(mask):
    if len(mask) == 0:
        return []
    segs, start, val = [], 0, mask[0]
    for i in range(1, len(mask)):
        if mask[i] != val:
            segs.append((start, i, bool(val)))
            start, val = i, mask[i]
    segs.append((start, len(mask), bool(val)))
    return segs


def process_chunk(x):
    """Returns (x_out, events, skipped_adaptive, needs_review)."""
    n_frames = len(x) // FRAME_SAMPLES
    if n_frames < 2:
        return x.copy(), [], False, False

    framed = x[:n_frames * FRAME_SAMPLES].reshape(n_frames, FRAME_SAMPLES)
    rms_db = rms_dbfs(framed)

    thr, skipped_adaptive = adaptive_threshold(rms_db)
    segments = get_segments(rms_db >= thr)

    keep_samples    = int(KEEP_GAP_S * SR)
    total_dur       = len(x) / SR
    total_collapsed = 0.0
    parts, events   = [], []

    for i, (fi_s, fi_e, is_speech) in enumerate(segments):
        s, e  = fi_s * FRAME_SAMPLES, fi_e * FRAME_SAMPLES
        dur_s = (fi_e - fi_s) * FRAME_SAMPLES / SR

        if is_speech:
            parts.append(x[s:e])
        elif dur_s > GAP_TRIGGER_S:
            parts.append(np.zeros(keep_samples, dtype=x.dtype))
            total_collapsed += dur_s - KEEP_GAP_S
            prev_sp = i > 0 and segments[i - 1][2]
            next_sp = i < len(segments) - 1 and segments[i + 1][2]
            events.append(dict(
                start=round(s / SR, 3), end=round(e / SR, 3),
                level_dB=round(float(np.mean(rms_db[fi_s:fi_e])), 1),
                reason="collapsed", high_risk=False,
                between_speech=bool(prev_sp and next_sp),
            ))
        else:
            parts.append(x[s:e])
            if HIGH_RISK_MIN_S <= dur_s < HIGH_RISK_S:
                prev_sp = i > 0 and segments[i - 1][2]
                next_sp = i < len(segments) - 1 and segments[i + 1][2]
                if prev_sp and next_sp:
                    events.append(dict(
                        start=round(s / SR, 3), end=round(e / SR, 3),
                        level_dB=round(float(np.mean(rms_db[fi_s:fi_e])), 1),
                        reason="short_between_speech", high_risk=True,
                        between_speech=True,
                    ))

    tail = x[n_frames * FRAME_SAMPLES:]
    if len(tail):
        parts.append(tail)

    x_out = np.concatenate(parts) if parts else np.zeros(0, dtype=x.dtype)
    needs_review = total_dur > 0 and total_collapsed / total_dur > REVIEW_FRAC
    return x_out, events, skipped_adaptive, needs_review


def main():
    routing = json.loads(ROUTING.read_text()) if ROUTING.exists() else {}
    n_chunks = n_collapsed = n_flagged = n_review_files = 0
    trim_log = []

    for cat in CATS:
        for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
            name    = mf.parent.name
            if routing.get(f"{cat}/{name}") == "baseline":
                print(f"  skip (gate=baseline)  {cat}/{name}")
                continue
            m       = json.loads(mf.read_text())
            in_dir  = IN  / cat / name
            out_dir = OUT / cat / name
            out_dir.mkdir(parents=True, exist_ok=True)

            file_review = False
            for ch in m["chunks"]:
                n_chunks += 1
                src = in_dir / ch["file"]
                x, _ = sf.read(src, dtype="float32")
                if x.ndim > 1:
                    x = x.mean(axis=1)

                x_out, events, skipped, review = process_chunk(x)
                sf.write(out_dir / ch["file"], x_out, SR)

                n_collapsed += sum(1 for e in events if e["reason"] == "collapsed")
                n_flagged   += sum(1 for e in events if e["high_risk"])
                if review:
                    file_review = True

                if events or skipped or review:
                    trim_log.append(dict(
                        cat=cat, file=f"{name}/{ch['file']}",
                        skipped_adaptive=skipped, needs_review=review,
                        events=events,
                    ))

            if file_review:
                n_review_files += 1
                print(f"  [REVIEW] {cat}/{name}")
            else:
                print(f"  ok  {cat}/{name}")

    (OUT / "trim_log.json").write_text(json.dumps(trim_log, indent=2))
    print(f"\n--- stage 3 done ---  chunks={n_chunks}  "
          f"collapsed_gaps={n_collapsed}  high_risk_flags={n_flagged}  "
          f"files_needing_review={n_review_files}")


if __name__ == "__main__":
    main()
