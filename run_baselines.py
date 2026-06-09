#!/usr/bin/env python3
"""
run_baselines.py — Compute all 5 alternative evaluation methods (Table 8).

Loads results from Tier 1-2 experiments, then runs:
  1. ATC (Average Thresholded Confidence / Conformal Prediction)
  2. IW  (Importance Weighting via density ratio estimation)
  3. MA  (Model Agreement via classifier ensemble)
  4. AT  (Average Thresholding baseline)
  5. LLM-Judge (LLM-based quality assessment, Text only)

Usage:
  python run_baselines.py                          # use all_tier2_results.json
  python run_baselines.py --results results.json   # use custom results file
  python run_baselines.py --online                 # run with live classifiers (requires full pipeline)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
import ssl
import json
import argparse
import traceback
import numpy as np

os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
ssl._create_default_https_context = ssl._create_unverified_context

from lib.config import RESULTS, logger, DEVICE, SEED
from lib.alternative_methods import run_baselines_for_results


def main():
    parser = argparse.ArgumentParser(description="Baseline Methods (Table 8)")
    parser.add_argument("--results", type=str,
                        default=str(RESULTS / "all_tier2_results.json"),
                        help="Path to tier 1-2 results JSON")
    parser.add_argument("--output", type=str,
                        default=str(RESULTS / "table8_baselines.json"),
                        help="Output path for baseline results")
    parser.add_argument("--online", action="store_true",
                        help="Run with live classifiers (requires full experiment pipeline)")
    args = parser.parse_args()

    # Load experiment results
    results_path = Path(args.results)
    if not results_path.exists():
        logger.error(f"Results file not found: {results_path}")
        logger.info("Run Tier 1-2 first, or generate results with: python run_full.py --tiers 1 2")
        sys.exit(1)

    with open(results_path) as f:
        all_results = json.load(f)

    logger.info(f"Loaded {len(all_results)} experiment results")
    logger.info(f"Computing baselines for Table 8 comparison...")

    # Compute baselines
    baselines = run_baselines_for_results(all_results)

    # Save
    with open(args.output, 'w') as f:
        json.dump(baselines, f, indent=2, default=str)

    # Print summary (Table 8 format)
    print("\n" + "=" * 80)
    print("Table 8: Comparison of Label-Free Evaluation Methods")
    print("=" * 80)
    print(f"{'Method':<25} {'Tabular':>10} {'Image':>10} {'TimeSeries':>10} {'Text':>10}")
    print("-" * 80)

    methods = [
        ("ours_mae_pp", "Ours (Synthetic Eval)"),
        ("atc_mae_pp", "ATC (Conformal)"),
        ("iw_mae_pp", "Importance Weighting"),
        ("model_agreement_mae_pp", "Model Agreement"),
        ("average_threshold_mae_pp", "Average Thresholding"),
        ("llm_judge_mae_pp", "LLM-as-Judge"),
    ]

    for key, name in methods:
        row = f"{name:<25}"
        for mod in ["tabular", "image", "text", "time_series"]:
            mod_results = [
                b.get(key, np.nan) for b in baselines
                if b.get("modality") == mod
                and b.get(key) is not None
            ]
            if mod_results:
                avg = np.nanmean(mod_results)
                row += f" {avg:>9.2f}pp"
            else:
                row += f" {'N/A':>10}"
        print(row)

    print("=" * 80)
    logger.info(f"Baselines saved to {args.output}")


if __name__ == "__main__":
    import time
    t0 = time.time()
    try:
        main()
        logger.info(f"Completed in {time.time() - t0:.1f}s")
    except KeyboardInterrupt:
        logger.info("Interrupted")
    except Exception as e:
        logger.error(f"FATAL: {e}")
        traceback.print_exc()
