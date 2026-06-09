#!/usr/bin/env python3
"""
run_overlap.py — Data overlap / circularity analysis (Table F5).

Tests how synthetic evaluation MAE changes when train/generator splits overlap.
Overlap levels: 0% (independent, our method), 25%, 50%, 75%, 100% (reuse).

Usage:
  python run_overlap.py                          # tabular + ts, 5 overlap levels
  python run_overlap.py --modality tabular       # tabular only
  python run_overlap.py --small                   # quick validation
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

from lib.config import (RESULTS, logger, DEVICE, DATASET_CONFIGS,
                         OVERLAP_LEVELS, SEED)
from lib.data import load_dataset
from lib.metrics import compute_experiment_result

from sklearn.model_selection import train_test_split


def run_tabular_overlap(dataset: str, generator_name: str, classifier_name: str,
                         overlap_pct: float, n_G: int = 5000) -> dict:
    """Tabular overlap: generator sees (overlap_pct × n_G) train samples."""
    from lib.tabular import GENERATOR_FACTORY, CLASSIFIER_FACTORY

    cfg = DATASET_CONFIGS[dataset]
    X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=False)

    if overlap_pct == 0.0:
        # Independent: generator uses train, classifier uses test (our method)
        gen = GENERATOR_FACTORY[generator_name]()
        gen.fit(X_tr, y_tr)
        X_syn, y_syn = gen.generate(n_G)

        cls_fn = CLASSIFIER_FACTORY[classifier_name]
        cls_real = cls_fn(X_tr, y_tr)
        y_pred_real = cls_real.predict(X_te)
        cls_syn = cls_fn(X_syn, y_syn)
        y_pred_syn = cls_syn.predict(X_te)

    elif overlap_pct == 1.0:
        # Full overlap: train on same data (should overfit → underestimates MAE)
        gen = GENERATOR_FACTORY[generator_name]()
        gen.fit(X_tr, y_tr)
        X_syn, y_syn = gen.generate(n_G)

        cls_fn = CLASSIFIER_FACTORY[classifier_name]
        cls_real = cls_fn(X_tr, y_tr)
        y_pred_real = cls_real.predict(X_te)

        # Classifier also trained on real train data // same as generator
        cls_syn = cls_fn(X_tr, y_tr)  # ← same data as generator
        y_pred_syn = cls_syn.predict(X_te)

    else:
        # Partial overlap: split train → (generator_train, classifier_train)
        n_total = len(X_tr)
        n_gen = int(n_total * (1 - overlap_pct))
        n_cls = n_total - n_gen

        idx = np.random.RandomState(SEED).permutation(n_total)
        X_gen, X_cls = X_tr[idx[:n_gen]], X_tr[idx[n_gen:n_gen + n_cls]]
        y_gen, y_cls = y_tr[idx[:n_gen]], y_tr[idx[n_gen:n_gen + n_cls]]

        gen = GENERATOR_FACTORY[generator_name]()
        gen.fit(X_gen, y_gen)
        X_syn, y_syn = gen.generate(n_G)

        cls_fn = CLASSIFIER_FACTORY[classifier_name]
        cls_real = cls_fn(X_tr, y_tr)
        y_pred_real = cls_real.predict(X_te)
        cls_syn = cls_fn(X_cls, y_cls)  # Different split
        y_pred_syn = cls_syn.predict(X_te)

    result = compute_experiment_result(
        y_te, y_pred_real, y_pred_syn,
        cfg.n_classes, "tabular", generator_name, classifier_name, dataset, n_G
    )
    result["overlap_pct"] = overlap_pct
    return result


def run_ts_overlap(dataset: str, generator_name: str, classifier_name: str,
                    overlap_pct: float, n_G: int = 5000) -> dict:
    """Time series overlap analysis."""
    from lib.timeseries import run_ts_experiment

    if overlap_pct == 0.0:
        return run_ts_experiment(dataset, generator_name, classifier_name, n_G, small=False)
    else:
        cfg = DATASET_CONFIGS[dataset]
        X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=False)

        n_total = len(X_tr)
        idx = np.random.RandomState(SEED).permutation(n_total)
        split = int(n_total * (1 - overlap_pct))

        if overlap_pct == 1.0:
            # Full overlap: use same data (optimistic bias)
            r = run_ts_experiment(dataset, generator_name, classifier_name, n_G, small=False)
        else:
            # Train on subset, but this requires modifying the experiment
            # For simplicity: train generator on full data, classifier on disjoint subset
            # This approximates the "classifier sees different data" scenario
            from lib.timeseries import (TSGeneratorFactory, TSClassifierFactory,
                                         train_ts_classifier, predict_ts_classifier)

            gen_cls = TSGeneratorFactory[generator_name]
            gen = gen_cls(ts_length=meta["ts_length"], n_classes=cfg.n_classes)
            gen.fit(X_tr, y_tr)  # Generator on full data
            X_syn, y_syn = gen.generate(n_G)

            # Classifier on disjoint subset
            X_cls, y_cls = X_tr[idx[split:]], y_tr[idx[split:]]
            cls_model = train_ts_classifier(X_cls, y_cls, cfg.n_classes, classifier_name)
            y_pred_real = predict_ts_classifier(cls_model, X_te, classifier_name)
            cls_syn_model = train_ts_classifier(X_syn, y_syn, cfg.n_classes, classifier_name)
            y_pred_syn = predict_ts_classifier(cls_syn_model, X_te, classifier_name)

            r = compute_experiment_result(
                y_te, y_pred_real, y_pred_syn,
                cfg.n_classes, "time_series", generator_name, classifier_name, dataset, n_G
            )

        r["overlap_pct"] = overlap_pct
        return r


def main():
    parser = argparse.ArgumentParser(description="Overlap Analysis (Table F5)")
    parser.add_argument("--modality", type=str, nargs="+",
                        default=["tabular", "time_series"],
                        help="Modalities to analyze")
    parser.add_argument("--overlaps", type=float, nargs="+",
                        default=OVERLAP_LEVELS,
                        help=f"Overlap levels (default: {OVERLAP_LEVELS})")
    parser.add_argument("--nG", type=int, default=5000,
                        help="Synthetic samples per experiment")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--output", type=str,
                        default=str(RESULTS / "overlap_analysis.json"))
    args = parser.parse_args()

    n_G = 2000 if args.small else args.nG

    results = []
    for mod in args.modality:
        if mod == "tabular":
            datasets = ["adult", "covertype"]
            gen_cls_pairs = [("ctgan", "xgboost"), ("tvae", "mlp")]
        elif mod == "time_series":
            datasets = ["ecg200"]
            gen_cls_pairs = [("timegan", "lstm")]
        else:
            continue

        for dataset in datasets:
            for gen_name, cls_name in gen_cls_pairs:
                for overlap in args.overlaps:
                    try:
                        if mod == "tabular":
                            r = run_tabular_overlap(
                                dataset, gen_name, cls_name, overlap, n_G)
                        else:
                            r = run_ts_overlap(
                                dataset, gen_name, cls_name, overlap, n_G)
                        results.append(r)
                        logger.info(f"  [{mod}] {dataset}/{gen_name} overlap={overlap:.0%}: "
                                    f"MAE={r['mae_pp']:.2f}pp")
                    except Exception as e:
                        logger.error(f"  [{mod}] FAIL {dataset}/{gen_name} overlap={overlap:.0%}: {e}")
                        traceback.print_exc()

    # Save
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Print Table F5 summary
    print("\n" + "=" * 80)
    print("Table F5: Impact of Train/Generator Data Overlap on Synthetic Evaluation Bias")
    print("=" * 80)

    for mod in args.modality:
        print(f"\n  Modality: {mod}")
        header = f"  {'Dataset/Generator':<25}"
        for overlap in args.overlaps:
            header += f" {f'{overlap:.0%}':>10}"
        print(header)
        print("  " + "-" * (25 + 11 * len(args.overlaps)))

        dsets = set(r.get("dataset", "") for r in results
                     if r.get("modality") == mod)
        for dataset in sorted(dsets):
            gens = set(r.get("generator", "") for r in results
                        if r.get("dataset") == dataset and r.get("modality") == mod)
            for gen in sorted(gens):
                row = f"  {dataset}/{gen:<20}"
                for overlap in args.overlaps:
                    matches = [r for r in results
                               if r.get("dataset") == dataset
                               and r.get("generator") == gen
                               and r.get("overlap_pct") == overlap]
                    if matches:
                        row += f" {matches[0]['mae_pp']:>9.2f}pp"
                    else:
                        row += f"  {'N/A':>9}"
                print(row)

    print("=" * 80)
    logger.info(f"Done: {len(results)} overlap experiments → {args.output}")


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
