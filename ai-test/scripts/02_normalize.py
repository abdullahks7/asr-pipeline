#!/usr/bin/env python3
# Stage 2: loudness normalization per chunk to -23 LUFS (EBU R128),
# true-peak ceiling -1 dBTP. Skip gain if already within 1 dB of target.
# Reads data/chunks/<cat>/<name>/chunk_*.flac, writes data/processed_norm/...

import json
from pathlib import Path
import numpy as np
import soundfile as sf
import pyloudnorm as pyln

ROOT    = Path("/mnt/sdb/ai-test")
CHUNKS  = ROOT / "data/chunks"
OUT     = ROOT / "data/processed_norm"
ROUTING = ROOT / "data/routing.json"
SR = 16000
TARGET_LUFS = -23.0
SKIP_WINDOW = 1.0     # if |measured - target| <= this, skip gain
TP_CEIL_DB  = -1.0    # true-peak ceiling
CATS = ["model_level_bad", "audio_level_bad", "good"]

meter = pyln.Meter(SR)

def true_peak_db(x):
    # 4x oversample for an approximate true-peak estimate
    n = len(x)
    if n < 2:
        return 20*np.log10(max(np.max(np.abs(x)), 1e-9))
    up = np.interp(np.linspace(0, n-1, n*4), np.arange(n), x)
    return 20*np.log10(max(np.max(np.abs(up)), 1e-9))

def main():
    routing = json.loads(ROUTING.read_text()) if ROUTING.exists() else {}
    n_files = n_skip = n_clip = 0
    log = []
    for cat in CATS:
        for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
            name = mf.parent.name
            if routing.get(f"{cat}/{name}") == "baseline":
                print(f"  skip (gate=baseline)  {cat}/{name}")
                continue
            out_dir = OUT / cat / name
            out_dir.mkdir(parents=True, exist_ok=True)
            m = json.loads(mf.read_text())
            for ch in m["chunks"]:
                n_files += 1
                src = mf.parent / ch["file"]
                x, _ = sf.read(src, dtype="float32")
                if x.ndim > 1:
                    x = x.mean(axis=1)

                applied = 0.0
                if len(x) >= SR // 10:  # need ~0.1s for a loudness read
                    loud = meter.integrated_loudness(x)
                    if np.isfinite(loud) and abs(loud - TARGET_LUFS) > SKIP_WINDOW:
                        gain_db = TARGET_LUFS - loud
                        x = x * (10 ** (gain_db / 20))
                        applied = gain_db
                    else:
                        n_skip += 1

                # true-peak limiter
                tp = true_peak_db(x)
                if tp > TP_CEIL_DB:
                    x = x * (10 ** ((TP_CEIL_DB - tp) / 20))
                    n_clip += 1

                sf.write(out_dir / ch["file"], np.clip(x, -1.0, 1.0), SR)
                log.append(dict(cat=cat, file=f"{name}/{ch['file']}",
                                gain_db=round(applied, 2)))

    (OUT / "norm_log.json").write_text(json.dumps(log, indent=2))
    gains = [r["gain_db"] for r in log if r["gain_db"] != 0]
    print(f"--- stage 2 done ---  chunks={n_files}  "
          f"gain_applied={n_files - n_skip}  skipped(near target)={n_skip}  "
          f"peak_limited={n_clip}")
    if gains:
        g = np.array(gains)
        print(f"applied gain: median {np.median(g):+.1f} dB, "
              f"range {g.min():+.1f}..{g.max():+.1f} dB")

if __name__ == "__main__":
    main()
