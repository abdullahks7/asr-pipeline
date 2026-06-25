#!/usr/bin/env python3
"""
Stage 7: normalize text, compute WER/CER, write metrics table.

Reads:
  results/stitched/<cat>/<name>/<cond>.<model>.txt   (hypotheses)
  references/<cat>/<name>.txt                         (references)

Applies the shared text normalizer (standard level) to both sides, then
computes WER and CER via jiwer.

Also counts [inaudible] tokens in the raw hypothesis (before normalization)
and pulls needs_review from the postprocessed JSONs.

--use-routing  activates the quality gate:
  Reads data/routing.json (written by 00_quality_gate.py) and for each file:
    • 'baseline' route  → always use baseline result as primary
    • 'processed' route → use processed result, BUT fall back to baseline if
      processed_hyp_words / baseline_hyp_words < WORD_RATIO_MIN (safety net)
  Adds a 'gated' row to the CSV showing the chosen condition per file.

Outputs:
  results/scores/<cat>/<name>.<model>.json   one file per (file × model)
  results/scores/summary.csv                 one row per (file × model × condition)
  results/scores/summary_gated.csv           one row per (file × model) — best condition
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT          = Path("/mnt/sdb/ai-test")
STITCH        = ROOT / "results/stitched"
REFS          = ROOT / "references"
PP_OUT        = ROOT / "results/postprocessed"
SCORES        = ROOT / "results/scores"
CHUNKS        = ROOT / "data/chunks"
ROUTING_JSON  = ROOT / "data/routing.json"
CATS          = ["model_level_bad", "audio_level_bad", "good"]
WORD_RATIO_MIN = 0.97   # safety net threshold

sys.path.insert(0, str(ROOT / "scripts"))
from normalize_text import normalize

try:
    import jiwer
except ImportError:
    print("ERROR: jiwer not installed. Run: pip install jiwer", file=sys.stderr)
    sys.exit(1)


_INAUDIBLE_RE = re.compile(r"\[inaudible\]", re.IGNORECASE)


def count_inaudible(text: str) -> int:
    return len(_INAUDIBLE_RE.findall(text))


def needs_review_from_pp(cat: str, name: str, model: str, cond: str) -> bool:
    """Pull needs_review flag from any postprocessed segment for this file."""
    pp_dir = PP_OUT / cat / name
    suffix = f".{model}.json"
    if cond == "baseline":
        p = pp_dir / f"baseline{suffix}"
        if p.exists():
            return json.loads(p.read_text()).get("needs_review", False)
    else:
        for p in sorted(pp_dir.glob(f"chunk_*{suffix}")):
            if json.loads(p.read_text()).get("needs_review", False):
                return True
    return False


def score_pair(ref_raw: str, hyp_raw: str, level: str) -> dict:
    inaudible_count = count_inaudible(hyp_raw)
    ref_norm = normalize(ref_raw, level)
    hyp_norm = normalize(hyp_raw, level)

    if not ref_norm.strip():
        return dict(wer=None, cer=None, ref_words=0, hyp_words=0,
                    inaudible_count=inaudible_count, error="empty_reference")
    if not hyp_norm.strip():
        return dict(wer=1.0, cer=1.0,
                    ref_words=len(ref_norm.split()),
                    hyp_words=0,
                    inaudible_count=inaudible_count, error=None)

    wer = jiwer.wer(ref_norm, hyp_norm)
    cer = jiwer.cer(ref_norm, hyp_norm)
    return dict(
        wer=round(wer, 4),
        cer=round(cer, 4),
        ref_words=len(ref_norm.split()),
        hyp_words=len(hyp_norm.split()),
        inaudible_count=inaudible_count,
        error=None,
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="both",
                   choices=["whisper", "qwen", "both"])
    p.add_argument("--cat",   default="all",
                   choices=["model_level_bad", "audio_level_bad", "good", "all"])
    p.add_argument("--level", default="standard",
                   choices=["light", "standard", "heavy"])
    p.add_argument("--use-routing", action="store_true",
                   help="Apply quality gate routing and safety net; write summary_gated.csv")
    return p.parse_args()


def main():
    args     = parse_args()
    run_cats = CATS if args.cat == "all" else [args.cat]
    models   = ["whisper", "qwen"] if args.model == "both" else [args.model]
    SCORES.mkdir(parents=True, exist_ok=True)

    routing = {}
    if args.use_routing:
        if not ROUTING_JSON.exists():
            print("ERROR: data/routing.json not found. Run 00_quality_gate.py first.",
                  file=sys.stderr)
            sys.exit(1)
        routing = json.loads(ROUTING_JSON.read_text())
        print(f"Quality gate loaded: {sum(1 for v in routing.values() if v=='baseline')} baseline  "
              f"| {sum(1 for v in routing.values() if v=='processed')} processed")

    summary_rows  = []
    gated_rows    = []

    for cat in run_cats:
        cat_scores_dir = SCORES / cat
        cat_scores_dir.mkdir(exist_ok=True)
        print(f"\n=== {cat} ===")

        for mf in sorted((CHUNKS / cat).glob("*/manifest.json")):
            name    = mf.parent.name
            ref_path = REFS / cat / f"{name}.txt"
            if not ref_path.exists():
                print(f"  WARN: no reference for {cat}/{name}, skipping")
                continue
            ref_raw = ref_path.read_text(encoding="utf-8").strip()

            file_results = {}
            for model_name in models:
                for cond in ("baseline", "processed"):
                    hyp_path = STITCH / cat / name / f"{cond}.{model_name}.txt"
                    if not hyp_path.exists():
                        continue
                    hyp_raw = hyp_path.read_text(encoding="utf-8").strip()

                    metrics = score_pair(ref_raw, hyp_raw, args.level)
                    metrics["needs_review"] = needs_review_from_pp(
                        cat, name, model_name, cond)
                    metrics["norm_level"]   = args.level
                    metrics["condition"]    = cond
                    metrics["model"]        = model_name
                    metrics["cat"]          = cat
                    metrics["file"]         = name

                    key = f"{model_name}/{cond}"
                    file_results[key] = metrics

                    summary_rows.append(metrics)
                    wer_str = f"{metrics['wer']:.1%}" if metrics["wer"] is not None else "n/a"
                    cer_str = f"{metrics['cer']:.1%}" if metrics["cer"] is not None else "n/a"
                    print(f"  {cond}/{model_name}/{cat}/{name}  "
                          f"WER={wer_str}  CER={cer_str}  "
                          f"inaudible={metrics['inaudible_count']}")

            if file_results:
                out = cat_scores_dir / f"{name}.json"
                out.write_text(json.dumps(file_results, indent=2, ensure_ascii=False))

            # ── Quality-gate gated selection ──────────────────────────────────
            if args.use_routing and file_results:
                for model_name in models:
                    b_key = f"{model_name}/baseline"
                    p_key = f"{model_name}/processed"
                    if b_key not in file_results:
                        continue
                    b = file_results[b_key]

                    gate_route = routing.get(f"{cat}/{name}", "processed")

                    chosen_cond = gate_route   # start with gate decision
                    reason      = f"gate={gate_route}"

                    # Override: baseline routed but baseline itself was hallucinating badly.
                    # Whisper path: ≥3 [inaudible] flags → confabulation, use processed.
                    # Any model: baseline WER ≥ 150% → catastrophic hallucination, use processed.
                    if gate_route == "baseline" and p_key in file_results:
                        b_inaudible = b.get("inaudible_count", 0)
                        b_wer_val   = b.get("wer") or 0.0
                        if b_inaudible >= 3:
                            chosen_cond = "processed"
                            reason = f"gate=baseline overridden: baseline_inaudible={b_inaudible}>=3"
                        elif b_wer_val >= 1.5:
                            chosen_cond = "processed"
                            reason = f"gate=baseline overridden: baseline_wer={b_wer_val:.1%}>=150%"

                    # Safety net: even if processed is chosen, fall back if it lost too many words.
                    # Exception: skip safety net when baseline itself is catastrophically bad
                    # (WER > 1.5 means baseline hallucinated far more than reference — in that case
                    # a lower word count in processed is actually hallucination removal, not word loss).
                    if chosen_cond == "processed" and p_key in file_results:
                        p = file_results[p_key]
                        b_wc = b.get("hyp_words", 0) or 1
                        p_wc = p.get("hyp_words", 0)
                        ratio = p_wc / b_wc
                        b_wer_val = b.get("wer") or 0.0
                        baseline_catastrophic = b_wer_val >= 1.5
                        if ratio < WORD_RATIO_MIN and not baseline_catastrophic:
                            chosen_cond = "baseline"
                            reason = f"safety_net: ratio={ratio:.3f}<{WORD_RATIO_MIN} (was {gate_route})"

                    # If no processed result exists, fall back to baseline
                    if chosen_cond == "processed" and p_key not in file_results:
                        chosen_cond = "baseline"
                        reason += " (no processed result)"

                    chosen = file_results.get(f"{model_name}/{chosen_cond}", b)
                    gated_row = dict(chosen)
                    gated_row["condition"] = f"gated({chosen_cond})"
                    gated_row["gate_reason"] = reason
                    gated_rows.append(gated_row)

                    b_wer = b.get("wer", "?")
                    c_wer = chosen.get("wer", "?")
                    delta = (c_wer - b_wer) if isinstance(c_wer, float) and isinstance(b_wer, float) else "?"
                    delta_str = f"{delta*100:+.1f}%" if isinstance(delta, float) else "?"
                    print(f"    [gate] {cat}/{name}  route={chosen_cond:<10} "
                          f"WER={c_wer:.1%}  vs baseline={b_wer:.1%}  Δ={delta_str}")

    # Write summary CSV
    if summary_rows:
        csv_path = SCORES / "summary.csv"
        fieldnames = ["cat", "file", "model", "condition", "wer", "cer",
                      "ref_words", "hyp_words", "inaudible_count",
                      "needs_review", "norm_level", "error"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nSummary written → {csv_path}  ({len(summary_rows)} rows)")

    # Write gated summary
    if gated_rows:
        gated_path = SCORES / "summary_gated.csv"
        fieldnames_g = ["cat", "file", "model", "condition", "gate_reason",
                        "wer", "cer", "ref_words", "hyp_words",
                        "inaudible_count", "needs_review", "norm_level", "error"]
        with open(gated_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames_g, extrasaction="ignore")
            w.writeheader()
            w.writerows(gated_rows)
        print(f"Gated summary written → {gated_path}  ({len(gated_rows)} rows)")

    print("\n--- stage 7 done ---")


if __name__ == "__main__":
    main()
