#!/usr/bin/env python3
"""
run_temperature.py — Temperature sweep for text LLM generators (Table 4).

Evaluates how synthetic text quality (MAE) varies with generation temperature
across GPT-2, Llama-3.2-1B, and Mistral-7B.

Usage:
  python run_temperature.py                              # all 3 generators x 3 temps x 3 datasets
  python run_temperature.py --gens gpt2                  # GPT-2 only
  python run_temperature.py --temps 0.3                  # single temperature
  python run_temperature.py --small                       # quick validation mode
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

from lib.config import (RESULTS, logger, DEVICE, GENERATORS, CLASSIFIERS,
                         DATASET_CONFIGS, LLM_TEMPERATURE_SWEEP, SEED,
                         FULL_GENERATOR_SAMPLES)
from lib.text import run_text_experiment


def main():
    parser = argparse.ArgumentParser(description="Temperature Sweep (Table 4)")
    parser.add_argument("--gens", type=str, nargs="+",
                        default=GENERATORS["text"],
                        help="LLM generators to sweep")
    parser.add_argument("--temps", type=float, nargs="+",
                        default=LLM_TEMPERATURE_SWEEP,
                        help=f"Temperature values (default: {LLM_TEMPERATURE_SWEEP})")
    parser.add_argument("--datasets", type=str, nargs="+",
                        default=["ag_news", "imdb", "sst2"],
                        help="Text datasets")
    parser.add_argument("--cls", type=str, nargs="+",
                        default=["distilbert"],
                        help="Classifier to use (default: distilbert)")
    parser.add_argument("--nG", type=int, default=10000,
                        help="Number of synthetic samples to generate")
    parser.add_argument("--small", action="store_true",
                        help="Small validation mode (fewer samples)")
    parser.add_argument("--output", type=str,
                        default=str(RESULTS / "temperature_sweep.json"))
    args = parser.parse_args()

    n_G = 500 if args.small else args.nG
    datasets = args.datasets
    gens = args.gens
    temps = args.temps
    classifiers = args.cls

    logger.info(f"Temperature sweep: {len(gens)} generators x {len(temps)} temps "
                f"x {len(datasets)} datasets = {len(gens)*len(temps)*len(datasets)} experiments")

    results = []
    for dataset in datasets:
        for gen in gens:
            # Skip heavy models in small mode
            if args.small and gen in ("llama3_1b", "mistral_7b"):
                logger.info(f"  Skipping {gen} (small mode)")
                continue
            for cls_name in classifiers:
                for T in temps:
                    try:
                        r = run_text_experiment(
                            dataset, gen, cls_name, n_G,
                            temperature=T, small=args.small
                        )
                        results.append(r)
                        logger.info(f"  [{dataset}] {gen}/{cls_name} T={T}: "
                                    f"MAE={r['mae_pp']:.2f}pp, Δn={r.get('delta_n','N/A')}")
                    except Exception as e:
                        logger.error(f"  [{dataset}] FAIL {gen}/{cls_name} T={T}: {e}")
                        traceback.print_exc()

    # Save
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Print Table 4 summary
    print("\n" + "=" * 80)
    print("Table 4: Impact of Generation Temperature on Synthetic Quality (MAE in pp)")
    print("=" * 80)

    for dataset in datasets:
        print(f"\n  Dataset: {dataset}")
        header = f"{'Generator':<20}"
        for T in temps:
            header += f" {'T=' + str(T):>10}"
        print(f"  {header}")
        print("  " + "-" * 60)

        for gen in gens:
            row = f"  {gen:<20}"
            for T in temps:
                matches = [r for r in results
                           if r.get("dataset") == dataset
                           and r.get("generator") == gen
                           and r.get("temperature") == T]
                if matches:
                    row += f" {matches[0]['mae_pp']:>9.2f}pp"
                else:
                    row += f" {'N/A':>10}"
            print(row)

    print("\n" + "=" * 80)
    logger.info(f"Done: {len(results)} experiments → {args.output}")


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
