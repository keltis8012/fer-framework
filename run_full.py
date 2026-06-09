#!/usr/bin/env python3
"""run_full.py — Orchestration for full-scale experiments on RTX 5090D 32GB."""

import sys, os, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ── Memory Defense: prevent joblib from forking 24 processes ──
# Threading instead of process-based parallelism (numpy/pandas release GIL anyway)
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import ssl
import json
import argparse
import traceback
import numpy as np
import torch
from datetime import timedelta

# ── SSL / Proxy Fix ──
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["HF_HUB_ENABLE_FILE_TRANSFER"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"  # Force local cache
os.environ.pop("CURL_CA_BUNDLE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)
ssl._create_default_https_context = ssl._create_unverified_context

from lib.config import (GENERATORS, CLASSIFIERS, DATASET_CONFIGS,
                         FULL_GENERATOR_SAMPLES, RESULTS, logger,
                         DEVICE, USE_AMP, SEED, LLM_TEMPERATURE_SWEEP,
                         DDPM_INFERENCE_STEPS, OVERLAP_LEVELS,
                         ACF_K_VALUES, SMALL_TABULAR_SAMPLES,
                         SMALL_IMAGE_SAMPLES, SMALL_TEXT_SAMPLES,
                         SMALL_TS_SAMPLES, DATASET_CLASSIFIERS,
                         SUBSAMPLE_SIZES, SUBSAMPLE_SENSITIVITY_SIZES)
from lib.tables import save_results as _save_results_incremental

def _save_inc(results: list, label: str = ""):
    """Incremental save — writes to disk periodically to prevent data loss."""
    try:
        gc.collect()
        _save_results_incremental(results)
        tag = f" [{label}]" if label else ""
        logger.info(f"[Save{tag}] {len(results)} results written to disk")
    except Exception as e:
        logger.warning(f"[Save] Incremental save failed (non-fatal): {e}")


class _AutoSaveList(list):
    """Result list that auto-saves to disk every N appended items.

    Drop-in replacement for `results = []` — zero changes needed in tier functions.
    On crash, at most `save_every` experiments are lost within a tier.
    """
    def __init__(self, save_every: int = 10, iterable=()):
        super().__init__(iterable)
        self._save_every = max(1, save_every)
        self._counter = 0

    def append(self, item):
        super().append(item)
        self._counter += 1
        if self._counter % self._save_every == 0:
            _save_inc(self, f"auto-{self._counter}/{len(self)}")

    def extend(self, iterable):
        for item in iterable:
            self.append(item)


def _make_key(result: dict) -> tuple:
    """Unique experiment key for deduplication on resume."""
    return (
        result.get("modality", ""),
        result.get("dataset", ""),
        result.get("generator", ""),
        result.get("classifier", ""),
        result.get("temperature", None),
        result.get("n_G", 0),
    )


def _resume_load(all_results: list, args) -> list:
    """Load the latest checkpoint if --resume is set; return completed keys."""
    if not hasattr(args, 'resume') or not args.resume:
        return all_results, set()

    tier_order = ["1a", "1b", "1c", "2", "2b", "3"]
    loaded = []
    completed_keys = set()
    resume_tier = args.resume

    for tier in tier_order:
        ckpt = load_checkpoint(tier)
        if ckpt is not None:
            loaded.append(tier)
            for r in ckpt:
                completed_keys.add(_make_key(r))
            # Use the most advanced checkpoint as baseline
            all_results = ckpt if len(ckpt) > len(all_results) else all_results
        if tier == resume_tier:
            break

    if loaded:
        logger.info(f"[Resume] Checkpoints loaded: {loaded}")
        logger.info(f"[Resume] {len(all_results)} results restored, "
                     f"{len(completed_keys)} unique experiment keys")
        # Convert to AutoSaveList if not already
        if not isinstance(all_results, _AutoSaveList):
            al = _AutoSaveList(save_every=getattr(args, 'save_every', 10))
            al.extend(all_results)
            all_results = al
    return all_results, completed_keys


def _set_seeds(seed: int):
    """Set all random seeds for reproducibility across trials."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    import random
    random.seed(seed)


def _run_trial(experiment_fn, trials: int, base_seed: int, **kwargs) -> dict:
    """Run experiment_fn for N independent trials and aggregate results.

    Returns a dict with mean/std/CI for MAE, plus per-trial raw values.
    Trial seed = base_seed + trial_index.
    """
    mae_values = []
    syn_accs = []
    real_accs = []
    all_trial_results = []

    for t in range(trials):
        trial_seed = base_seed + t
        _set_seeds(trial_seed)
        try:
            r = experiment_fn(seed=trial_seed, **kwargs)
            mae_values.append(r["mae_pp"])
            syn_accs.append(r["syn_accuracy"])
            real_accs.append(r["real_accuracy"])
            all_trial_results.append(r)
        except Exception as e:
            logger.error(f"  Trial {t+1}/{trials} FAILED: {e}")
            traceback.print_exc()

    if not mae_values:
        return None  # All trials failed

    mae_arr = np.array(mae_values)
    syn_arr = np.array(syn_accs)
    real_arr = np.array(real_accs)

    mean_mae = float(np.mean(mae_arr))
    std_mae = float(np.std(mae_arr, ddof=1)) if len(mae_arr) > 1 else 0.0
    # 95% CI via bootstrap or t-distribution
    if len(mae_arr) >= 5:
        ci_low, ci_high = np.percentile(
            [np.mean(np.random.choice(mae_arr, size=len(mae_arr), replace=True))
             for _ in range(2000)], [2.5, 97.5])
        ci_low = float(ci_low)
        ci_high = float(ci_high)
    elif len(mae_arr) >= 2:
        from scipy import stats
        se = std_mae / np.sqrt(len(mae_arr))
        t_val = stats.t.ppf(0.975, len(mae_arr) - 1)
        ci_low = mean_mae - t_val * se
        ci_high = mean_mae + t_val * se
    else:
        ci_low = mean_mae
        ci_high = mean_mae

    # Use the first trial's metadata dict as the base
    base = all_trial_results[0].copy()
    base["mae_pp"] = round(mean_mae, 2)
    base["mae_std"] = round(std_mae, 4)
    base["mae_ci_low"] = round(ci_low, 2)
    base["mae_ci_high"] = round(ci_high, 2)
    base["syn_accuracy"] = round(float(np.mean(syn_arr)), 2)
    base["real_accuracy"] = round(float(np.mean(real_arr)), 2)
    base["n_trials"] = len(mae_arr)
    base["trials_mae"] = [round(v, 4) for v in mae_values]
    return base

# ═══════════════════════════════════════════════════════════════════════════
# Tier 1: Tabular + Text + Time Series
# ═══════════════════════════════════════════════════════════════════════════

def _run_batch_trial(batch_fn, fn_args: tuple, trials: int,
                     base_seed: int = SEED):
    """Run a batch function (returns list of results) with trial support.
    Returns list of merged results (one per config, with mae_mean/mae_std from trials).
    """
    if trials <= 1:
        try:
            return batch_fn(*fn_args)
        except Exception as e:
            logger.error(f"[Batch] FAILED: {e}")
            return []

    # Multi-trial: run batch_fn `trials` times with different seeds
    trial_results = []
    for t in range(trials):
        seed = base_seed + t * 1000
        # Set seed for reproducibility
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        try:
            batch_t = batch_fn(*fn_args)
            for r in batch_t:
                r["_trial"] = t
            trial_results.extend(batch_t)
        except Exception as e:
            logger.error(f"[Batch] Trial {t} FAILED: {e}")
            continue

    if not trial_results:
        return []

    # Merge trials by (dataset, generator, classifier, n_G) key
    from collections import defaultdict
    groups = defaultdict(list)
    for r in trial_results:
        key = (r["dataset"], r["generator"], r["classifier"], r.get("n_samples", 0))
        groups[key].append(r["mae_pp"])

    merged = []
    for key, mae_values in groups.items():
        entry = {"dataset": key[0], "generator": key[1], "classifier": key[2],
                 "n_samples": key[3], "mae_pp": float(np.mean(mae_values)),
                 "mae_std": float(np.std(mae_values)) if len(mae_values) > 1 else 0.0,
                 "n_trials": len(mae_values),
                 "modality": trial_results[0].get("modality", "unknown")}
        # Carry over other metadata from first trial
        for r in trial_results:
            if (r["dataset"], r["generator"], r["classifier"], r.get("n_samples", 0)) == key:
                entry.update({k: v for k, v in r.items()
                              if k not in entry and not k.startswith("_")})
                break
        merged.append(entry)
    return merged


# ═══════════════════════════════════════════════════════════════════════════
# Tier 1: Tabular, Text, Time Series (train-once-sample-many batch pattern)
# ═══════════════════════════════════════════════════════════════════════════

def run_tier1_tabular(args, completed_keys=set()):
    """Tabular: adult, covertype, higgs × ALL generators × ALL classifiers.
    Uses train-once-sample-many batch pattern (§5.1.1)."""
    from lib.tabular import run_tabular_batch
    results = []
    datasets   = ["adult", "covertype", "higgs"]
    generators = args.tabular_gens or GENERATORS["tabular"]
    nG_values  = args.nG
    n_gpus = torch.cuda.device_count()
    skipped = 0

    logger.info(f"Tier 1a: {n_gpus} GPU(s), {args.trials} trial(s) per config")
    logger.info(f"  Subsampling: {', '.join(f'{k}={v}' for k,v in SUBSAMPLE_SIZES.items() if v)}")

    for ds_idx, ds in enumerate(datasets):
        classifiers = DATASET_CLASSIFIERS.get(ds, CLASSIFIERS["tabular"])
        gpu_id = ds_idx % max(n_gpus, 1) if n_gpus > 0 else None
        if gpu_id is not None:
            torch.cuda.set_device(gpu_id)
        logger.info(f"  [{ds}] → GPU:{gpu_id if gpu_id is not None else 'cpu'}")

        for gen in generators:
            # Check if all configs for this (ds, gen) are already done
            all_completed = all(
                ("tabular", ds, gen, cls, None, n_G) in completed_keys
                for cls in classifiers for n_G in nG_values
            )
            if all_completed:
                skipped += len(classifiers) * len(nG_values)
                continue

            batch_results = _run_batch_trial(
                run_tabular_batch, (ds, gen, classifiers, nG_values, False),
                trials=args.trials, base_seed=args.seed)
            results.extend(batch_results)
            n_configs = len(classifiers) * len(nG_values)
            logger.info(f"  [Tabular] {ds}/{gen}: {len(batch_results)} results "
                        f"({n_configs} configs × up to {args.trials} trials)")

    if skipped:
        logger.info(f"  [Tabular] Skipped {skipped} already-completed configs")
    _save_inc(results, "tabular")
    return results


def run_tier1_text(args, completed_keys=set()):
    """Text: ag_news, imdb, sst2 × ALL generators × ALL classifiers.
    Uses generate-once-subsample-many batch pattern."""
    from lib.text import run_text_batch
    results = []
    datasets    = ["ag_news", "imdb", "sst2"]
    generators  = args.text_gens  or GENERATORS["text"]
    classifiers = args.text_cls   or CLASSIFIERS["text"]
    nG_values   = args.nG
    temps       = args.text_temps or [0.7]
    skipped = 0

    for ds in datasets:
        for gen in generators:
            for T in temps:
                all_completed = all(
                    ("text", ds, gen, cls, T, n_G) in completed_keys
                    for cls in classifiers for n_G in nG_values
                )
                if all_completed:
                    skipped += len(classifiers) * len(nG_values)
                    continue
                try:
                    batch_results = run_text_batch(ds, gen, classifiers, nG_values,
                                                   temperature=T, small=False)
                    for r in batch_results:
                        r["temperature"] = T
                    results.extend(batch_results)
                    logger.info(f"  [Text] {ds}/{gen} T={T}: {len(batch_results)} results")
                except Exception as e:
                    logger.error(f"  [Text] FAILED batch {ds}/{gen} T={T}: {e}")
    if skipped:
        logger.info(f"  [Text] Skipped {skipped} already-completed configs")
    _save_inc(results, "text")
    return results


def run_tier1_timeseries(args, completed_keys=set()):
    """Time Series: ecg200, forda, etth1, weather × ALL generators × ALL classifiers.
    Uses train-once-sample-many batch pattern."""
    from lib.timeseries import run_ts_batch
    results = []
    skipped = 0
    datasets    = args.ts_datasets  or ["ecg200", "forda", "etth1", "weather"]
    generators  = args.ts_gens      or GENERATORS["time_series"]
    classifiers = args.ts_cls       or CLASSIFIERS["time_series"]
    nG_values   = args.nG

    for ds in datasets:
        for gen in generators:
            all_completed = all(
                ("time_series", ds, gen, cls, None, n_G) in completed_keys
                for cls in classifiers for n_G in nG_values
            )
            if all_completed:
                skipped += len(classifiers) * len(nG_values)
                continue
            try:
                batch_results = run_ts_batch(ds, gen, classifiers, nG_values, small=False)
                results.extend(batch_results)
                logger.info(f"  [TS] {ds}/{gen}: {len(batch_results)} results")
            except Exception as e:
                logger.error(f"  [TS] FAILED batch {ds}/{gen}: {e}")

    if skipped:
        logger.info(f"  [TS] Skipped {skipped} already-completed configs")
    _save_inc(results, "timeseries")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Tier 2: Image (GPU-heavy — ~4-8h on RTX 5090D)
# ═══════════════════════════════════════════════════════════════════════════

def run_tier2_image(args, completed_keys=set()):
    """Image: cifar10, tiny_imagenet, celeba, imagenet100 × ALL generators × ALL classifiers."""
    from lib.image import run_image_experiment
    results = []

    datasets    = args.img_datasets  or ["cifar10", "tiny_imagenet", "celeba", "imagenet100"]
    generators  = args.img_gens      or GENERATORS["image"]
    classifiers = args.img_cls       or CLASSIFIERS["image"]
    nG_values   = args.nG
    skipped = 0

    for ds in datasets:
        cfg = DATASET_CONFIGS.get(ds)
        if cfg is None:
            logger.warning(f"  [Image] {ds} not in DATASET_CONFIGS, skipping")
            continue
        ds_cls = DATASET_CLASSIFIERS.get(ds, classifiers)
        for gen in generators:
            for cls in ds_cls:
                for n_G in nG_values:
                    key = ("image", ds, gen, cls, None, n_G)
                    if key in completed_keys:
                        skipped += 1
                        continue
                    label = f"{ds}/{gen}/{cls} nG={n_G}"
                    r = _run_trial(
                        experiment_fn=lambda seed=None: run_image_experiment(
                            ds, gen, cls, n_G, small=False),
                        trials=args.trials, base_seed=args.seed)
                    if r is None:
                        logger.error(f"  [Image] ALL TRIALS FAILED: {label}")
                        continue
                    results.append(r)
                    trials_str = f"±{r['mae_std']:.2f}" if r.get('n_trials', 0) > 1 else ""
                    logger.info(f"  [Image] {label}: MAE={r['mae_pp']:.2f}pp {trials_str} "
                                f"FID={r.get('fid','N/A'):.1f}")

    # DDPM quality variants (Table F2)
    if args.run_ddpm_variants and "ddpm" in generators:
        for n_steps in DDPM_INFERENCE_STEPS:
            key = ("image", "cifar10", f"ddpm_{n_steps}steps", "resnet18", None, 10000)
            if key in completed_keys:
                skipped += 1
                continue
            label = f"cifar10/ddpm_{n_steps}steps/resnet18 nG=10000"
            r = _run_trial(
                experiment_fn=lambda seed=None, ns=n_steps: run_image_experiment(
                    "cifar10", "ddpm", "resnet18", 10000, small=False,
                    inference_steps=ns),
                trials=args.trials, base_seed=args.seed)
            if r is None:
                logger.error(f"  [Image] DDPM-{n_steps}steps ALL TRIALS FAILED")
                continue
            r["generator"] = f"ddpm_{n_steps}steps"
            r["inference_steps"] = n_steps
            results.append(r)
            logger.info(f"  [Image] DDPM-{n_steps}steps: MAE={r['mae_pp']:.2f}pp")

    if skipped:
        logger.info(f"  [Image] Skipped {skipped} already-completed configs")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Tier 2b: Domain-Specific Datasets (Table F4) — ~1-2h
# ═══════════════════════════════════════════════════════════════════════════

def run_tier2b_domains(args, completed_keys=set()):
    """Domain-specific: pathmnist, har, mnist_784."""
    from lib.image import run_image_experiment
    from lib.tabular import run_tabular_experiment
    from lib.timeseries import run_ts_experiment
    results = []

    # PathMNIST (medical imaging)
    key = ("image", "pathmnist", "ddpm", "resnet18", None, 10000)
    if key not in completed_keys:
        r = _run_trial(
            experiment_fn=lambda seed=None: run_image_experiment(
                "pathmnist", "ddpm", "resnet18", 10000, small=False),
            trials=args.trials, base_seed=args.seed)
        if r:
            results.append(r)
            logger.info(f"  [Domain] pathmnist/ddpm/resnet18: MAE={r['mae_pp']:.2f}pp")
        else:
            logger.error("  [Domain] pathmnist/ddpm/resnet18 ALL TRIALS FAILED")
    else:
        logger.info("  [Domain] pathmnist/ddpm/resnet18: already completed, skip")

    # HAR (human activity — time series)
    key = ("time_series", "har", "timegan", "lstm", None, 5000)
    if key not in completed_keys:
        r = _run_trial(
            experiment_fn=lambda seed=None: run_ts_experiment(
                "har", "timegan", "lstm", 5000, small=False),
            trials=args.trials, base_seed=args.seed)
        if r:
            results.append(r)
            logger.info(f"  [Domain] har/timegan/lstm: MAE={r['mae_pp']:.2f}pp")
        else:
            logger.error("  [Domain] har/timegan/lstm ALL TRIALS FAILED")
    else:
        logger.info("  [Domain] har/timegan/lstm: already completed, skip")

    # MNIST-784 (tabular benchmark)
    key = ("tabular", "mnist_784", "ctgan", "xgboost", None, 10000)
    if key not in completed_keys:
        r = _run_trial(
            experiment_fn=lambda seed=None: run_tabular_experiment(
                "mnist_784", "ctgan", "xgboost", 10000, small=False),
            trials=args.trials, base_seed=args.seed)
        if r:
            results.append(r)
            logger.info(f"  [Domain] mnist_784/ctgan/xgboost: MAE={r['mae_pp']:.2f}pp")
        else:
            logger.error("  [Domain] mnist_784/ctgan/xgboost ALL TRIALS FAILED")
    else:
        logger.info("  [Domain] mnist_784/ctgan/xgboost: already completed, skip")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Tier 3: Bound Computation + Baselines — ~10min
# ═══════════════════════════════════════════════════════════════════════════

def run_tier3_bounds_and_baselines(all_results):
    """Compute bounds for all results + run alternative method baselines."""
    from lib.bounds import compute_full_bound
    from lib.alternative_methods import run_baselines_for_results

    logger.info("=== Tier 3: Bound Computation ===")

    # Compute bound for each result
    calibration_factors = {}
    for r in all_results:
        try:
            bound = compute_full_bound(r)
            r["bound_total"] = bound.get("total_bound")
            r["bound_term_I"] = bound.get("term_I_shift")
            r["bound_term_II"] = bound.get("term_II_sample")
            r["B_mod"] = bound.get("B_mod")
            r["calibration_factor"] = bound.get("calibration_factor")

            mod = r.get("modality", "")
            if mod not in calibration_factors:
                calibration_factors[mod] = []
            cf = bound.get("calibration_factor")
            if cf is not None:
                calibration_factors[mod].append(cf)
        except Exception as e:
            logger.warning(f"Bound failed for {r.get('dataset')}/{r.get('generator')}: {e}")
            r["bound_total"] = None
            r["B_mod"] = None

    # Save calibration factors
    avg_factors = {}
    for mod, fs in calibration_factors.items():
        if fs:
            avg_factors[mod] = sum(fs) / len(fs)
        else:
            avg_factors[mod] = 1.0
    with open(RESULTS / "calibration_factors.json", 'w') as f:
        json.dump({
            "per_modality": avg_factors,
            "all": calibration_factors,
        }, f, indent=2, default=str)
    logger.info(f"Calibration factors: {json.dumps(avg_factors, indent=2)}")

    # Run baselines
    logger.info("=== Tier 3: Alternative Method Baselines ===")
    try:
        baselines_out = run_baselines_for_results(all_results)
        with open(RESULTS / "baseline_results.json", 'w') as f:
            json.dump(baselines_out, f, indent=2, default=str)
        logger.info(f"Baselines computed for {len(baselines_out)} results")
    except Exception as e:
        logger.error(f"Baselines failed: {e}")

    return all_results


# ═══════════════════════════════════════════════════════════════════════════
# Tier 4: Extended Analysis — Variable time
# ═══════════════════════════════════════════════════════════════════════════

def run_tier4_overlap_analysis(all_results):
    """Data overlap circularity analysis (Table F5)."""
    from lib.overlap_analysis import run_overlap_for_modality
    logger.info("=== Tier 4: Overlap Analysis (Table F5) ===")

    overlap_results = []
    for mod in ["tabular", "time_series"]:
        try:
            mod_results = run_overlap_for_modality(all_results, mod)
            overlap_results.extend(mod_results)
        except Exception as e:
            logger.error(f"Overlap analysis failed for {mod}: {e}")

    with open(RESULTS / "overlap_results.json", 'w') as f:
        json.dump(overlap_results, f, indent=2, default=str)
    logger.info(f"Overlap results saved: {len(overlap_results)} entries")


def run_tier4_acf_ablation(all_results):
    """ACF discrepancy ablation by lag cutoff K (Table A1)."""
    from lib.timeseries import TimeSeriesGenerator
    from lib.metrics import compute_acf_discrepancy
    import numpy as np
    logger.info("=== Tier 4: ACF Ablation (Table A1) ===")

    acf_results = []
    for r in all_results:
        if r.get("modality") != "time_series":
            continue
        ds_name = r.get("dataset", "")
        if ds_name not in ("ecg200", "forda", "har", "etth1", "weather"):
            continue

        try:
            # Load data to recompute ACF at different K values
            from lib.data import load_dataset
            X_tr, y_tr, X_te, y_te, meta = load_dataset(ds_name, small=False)

            # Generate synthetic data (use existing generator if available)
            gen_name = r.get("generator", "timegan")
            n_classes = DATASET_CONFIGS[ds_name].n_classes
            ts_len = meta.get("ts_length", X_tr.shape[2])
            gen = TimeSeriesGenerator(gen_name, ts_length=ts_len, n_classes=n_classes)
            gen.fit(X_tr, y_tr)
            syn_X, syn_y = gen.generate(min(2000, len(X_tr)))

            for K in ACF_K_VALUES:
                d_acf = compute_acf_discrepancy(X_te, syn_X, max_lag=K)
                acf_results.append({
                    "dataset": ds_name,
                    "generator": gen_name,
                    "K": K,
                    "d_acf": d_acf,
                    "mae_pp": r.get("mae_pp", 0),
                })
                logger.info(f"  [ACF] {ds_name} K={K}: d_acf={d_acf:.4f}")

        except Exception as e:
            logger.warning(f"ACF ablation failed for {ds_name}: {e}")

    with open(RESULTS / "acf_ablation_results.json", 'w') as f:
        json.dump(acf_results, f, indent=2, default=str)
    logger.info(f"ACF ablation: {len(acf_results)} entries")


def run_tier4_scaling(args):
    """Scaling law analysis (Table 5): fit E(n_G) = C * n_G^{-alpha}."""
    from lib.scaling import (run_all_scaling, generate_scaling_summary,
                              save_scaling_results)
    import time

    t0 = time.time()
    modalities = ["tabular", "text", "time_series"]  # image too slow for auto-include
    scaling_fits = run_all_scaling(small=False, modalities=modalities)
    save_scaling_results(scaling_fits)

    summary = generate_scaling_summary(scaling_fits)
    logger.info(summary)

    elapsed = time.time() - t0
    logger.info(f"Scaling analysis completed in {timedelta(seconds=int(elapsed))}")


def run_tier4_divergence_comparison():
    """Divergence comparison (§6.7): W1 vs MMD vs TV vs JS."""
    from lib.divergence_comparison import run_divergence_comparison
    import json

    div = run_divergence_comparison(small=False)
    with open(RESULTS / "divergence_comparison.json", 'w') as f:
        json.dump(div, f, indent=2, default=str)
    logger.info(f"Divergence comparison saved → divergence_comparison.json")


def run_tier4_fer_sensitivity(args):
    """FER sensitivity analysis (§3.6): proxy robustness."""
    from lib.fer_sensitivity import (run_fer_sensitivity,
                                      generate_sensitivity_summary)
    import json

    sens = run_fer_sensitivity(small=getattr(args, 'small', False))
    with open(RESULTS / "fer_sensitivity.json", 'w') as f:
        json.dump(sens, f, indent=2, default=str)

    summary = generate_sensitivity_summary(sens["tabular"], sens["time_series"])
    logger.info(summary)
    logger.info("FER sensitivity saved → fer_sensitivity.json")


# ═══════════════════════════════════════════════════════════════════════════
# Subsampling Sensitivity Analysis (§6.3, Appendix E)
# ═══════════════════════════════════════════════════════════════════════════

def run_subsample_sensitivity(args):
    """Generator training set size ablation across 3 modalities.
    Output → subsample_sensitivity.json for Table 5b / Appendix E.
    """
    import json
    from lib.data import load_dataset, stratified_subsample
    results_all = []

    # Tabular: Covertype × CTGAN
    logger.info("=== Subsampling Sensitivity: Tabular (Covertype × CTGAN) ===")
    from lib.tabular import run_tabular_subsample_sensitivity
    tab_results = run_tabular_subsample_sensitivity(
        "covertype", "ctgan", "xgboost",
        SUBSAMPLE_SENSITIVITY_SIZES["covertype"],
        n_G=10_000, small=False
    )
    results_all.extend(tab_results)
    _save_inc(tab_results, "sensitivity_tabular")
    logger.info(f"  Tabular sensitivity: {len(tab_results)} configs")

    # Image: CIFAR-10 × DDPM
    logger.info("=== Subsampling Sensitivity: Image (CIFAR-10 × DDPM) ===")
    try:
        from lib.image import run_image_experiment, create_image_generator
        from lib.data import stratified_subsample as ssample
        img_results = []
        X_tr_full, y_tr_full, X_te, y_te, meta = load_dataset("cifar10", small=False, subsample_size=None)
        for n_train in SUBSAMPLE_SENSITIVITY_SIZES["cifar10"]:
            if n_train >= len(y_tr_full):
                X_tr, y_tr = X_tr_full, y_tr_full
                label = "full"
            else:
                X_tr, y_tr = stratified_subsample(X_tr_full, y_tr_full, n_train)
                label = str(n_train)
            gen = create_image_generator("ddpm", 32, 3)
            gen.fit(X_tr, y_tr)
            r = run_image_experiment("cifar10", "ddpm", "resnet18", 10_000,
                                     X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, gen=gen)
            r["subsample_size"] = label
            r["n_train"] = min(n_train, len(y_tr_full))
            img_results.append(r)
        results_all.extend(img_results)
        _save_inc(img_results, "sensitivity_image")
        logger.info(f"  Image sensitivity: {len(img_results)} configs")
    except Exception as e:
        logger.warning(f"  Image sensitivity skipped: {e}")

    # Text: AG News × GPT-2
    logger.info("=== Subsampling Sensitivity: Text (AG News × GPT-2) ===")
    try:
        from lib.text import run_text_experiment, LLMTextGenerator
        text_results = []
        X_tr_text, y_tr_text, X_te_text, y_te_text, meta_t = load_dataset("ag_news", small=False, subsample_size=None)
        gen_text = LLMTextGenerator(model_key="gpt2", temperature=0.7)
        max_gen = 10_000
        texts_pool, labels_pool = gen_text.generate_labeled(X_tr_text.tolist(), y_tr_text, max_gen, "ag_news")
        for n_train in SUBSAMPLE_SENSITIVITY_SIZES["ag_news"]:
            if n_train >= len(y_tr_text):
                X_tr_t, y_tr_t = X_tr_text, y_tr_text
                label = "full"
            else:
                X_tr_t, y_tr_t = stratified_subsample(
                    np.array(X_tr_text), y_tr_text, n_train)
                label = str(n_train)
            r = run_text_experiment("ag_news", "gpt2", "distilbert", 10_000, temperature=0.7,
                                    X_tr=X_tr_t, y_tr=y_tr_t, X_te=X_te_text, y_te=y_te_text,
                                    texts_syn_pool=texts_pool, labels_syn_pool=labels_pool)
            r["subsample_size"] = label
            r["n_train"] = min(n_train, len(y_tr_text))
            text_results.append(r)
        results_all.extend(text_results)
        _save_inc(text_results, "sensitivity_text")
        logger.info(f"  Text sensitivity: {len(text_results)} configs")
    except Exception as e:
        logger.warning(f"  Text sensitivity skipped: {e}")

    # Save full results
    with open(RESULTS / "subsample_sensitivity.json", 'w') as f:
        json.dump(results_all, f, indent=2, default=str)
    logger.info(f"Subsampling sensitivity: {len(results_all)} total entries → subsample_sensitivity.json")
    return results_all


# ═══════════════════════════════════════════════════════════════════════════
# Checkpointing
# ═══════════════════════════════════════════════════════════════════════════

def save_checkpoint(results, tier):
    """Save incremental results."""
    ckpt_path = RESULTS / f"checkpoint_tier{tier}.json"
    with open(ckpt_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Checkpoint tier{tier}: {len(results)} results → {ckpt_path}")


def load_checkpoint(tier):
    """Load incremental results."""
    ckpt_path = RESULTS / f"checkpoint_tier{tier}.json"
    if ckpt_path.exists():
        with open(ckpt_path) as f:
            return json.load(f)
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Main Orchestration
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Full Experiment Pipeline")
    parser.add_argument("--tiers", type=int, nargs="+", default=[1, 2, 2, 2, 3, 4],
                        help="Tiers to run: 1=tabular+text+ts, 2=image, "
                             "2b=domains, 3=bounds+baselines, 4=extended")
    parser.add_argument("--nG", type=int, nargs="+",
                        default=FULL_GENERATOR_SAMPLES,
                        help=f"Generator sample sizes (default: {FULL_GENERATOR_SAMPLES})")
    parser.add_argument("--tabular-gens", type=str, nargs="+", default=None)
    parser.add_argument("--tabular-cls",  type=str, nargs="+", default=None)
    parser.add_argument("--text-gens",    type=str, nargs="+", default=None)
    parser.add_argument("--text-cls",     type=str, nargs="+", default=None)
    parser.add_argument("--text-temps",   type=float, nargs="+",
                        default=[0.7],
                        help=f"Temperature sweep (default: 0.7, full: {LLM_TEMPERATURE_SWEEP})")
    parser.add_argument("--ts-datasets",  type=str, nargs="+", default=None)
    parser.add_argument("--ts-gens",      type=str, nargs="+", default=None)
    parser.add_argument("--ts-cls",       type=str, nargs="+", default=None)
    parser.add_argument("--img-datasets", type=str, nargs="+", default=None)
    parser.add_argument("--img-gens",     type=str, nargs="+", default=None)
    parser.add_argument("--img-cls",      type=str, nargs="+", default=None)
    parser.add_argument("--run-ddpm-variants", action="store_true",
                        help="Run DDPM inference steps sweep (Table F2)")
    parser.add_argument("--skip-scaling", action="store_true",
                        help="Skip Tier 4c scaling analysis (Table 5)")
    parser.add_argument("--skip-divergence", action="store_true",
                        help="Skip Tier 4d divergence comparison (§6.7)")
    parser.add_argument("--skip-sensitivity", action="store_true",
                        help="Skip Tier 4e FER sensitivity (§3.6)")
    parser.add_argument("--trials", type=int, default=1,
                        help="Number of independent trials per config (paper: 5)")
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"Base random seed (default: {SEED})")
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint: '1a', '1b', '1c', '2', '2b', '3'. "
                             "Loads checkpoint and skips already-completed experiments.")
    parser.add_argument("--save-every", type=int, default=10,
                        help="Auto-save results every N experiments (default: 10, 0=disable)")
    parser.add_argument("--subsample-sensitivity", action="store_true",
                        help="Run subsampling sensitivity ablation only (§6.3, Appendix E)")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Subsampling sensitivity only (§6.3, Appendix E) ──
    if args.subsample_sensitivity:
        logger.info("===== SUBSAMPLE SENSITIVITY ABLATION (§6.3, Appendix E) =====")
        results = run_subsample_sensitivity(args)
        logger.info(f"===== DONE: {len(results)} entries → subsample_sensitivity.json =====")
        return

    logger.info(f"Device: {DEVICE}, AMP: {USE_AMP}")
    logger.info(f"Resilience: save-every={args.save_every}, resume={'❌' if not args.resume else args.resume}")

    # ── Setup: AutoSave list + resume from checkpoint ──
    all_results = _AutoSaveList(save_every=args.save_every) if args.save_every > 0 else []
    all_results, completed_keys = _resume_load(all_results, args)

    if completed_keys:
        # Convert to set of (modality, dataset, generator, classifier, temperature, nG)
        logger.info(f"[Resume] Will skip {len(completed_keys)} already-completed experiments")

    # ── Tier 1: Tabular ──
    if 1 in args.tiers:
        logger.info("=" * 60)
        logger.info("TIER 1a: Tabular experiments")
        logger.info(f"  Datasets: adult, covertype, higgs")
        logger.info(f"  Generators: {args.tabular_gens or GENERATORS['tabular']}")
        logger.info(f"  Classifiers: {args.tabular_cls or CLASSIFIERS['tabular']}")
        logger.info(f"  nG values: {args.nG}")
        tab_results = run_tier1_tabular(args, completed_keys)
        all_results.extend(tab_results)
        _save_inc(all_results, "tier-1a-final")
        if not args.skip_checkpoint:
            save_checkpoint(all_results, "1a")
        logger.info(f"TIER 1a done: {len(tab_results)} tabular results")

        # ── Tier 1: Text ──
        logger.info("=" * 60)
        logger.info("TIER 1b: Text experiments")
        temps_sweep = args.text_temps if len(args.text_temps) > 1 or args.text_temps != [0.7] else [0.7]
        logger.info(f"  Datasets: ag_news, imdb, sst2")
        logger.info(f"  Generators: {args.text_gens or GENERATORS['text']}")
        logger.info(f"  Classifiers: {args.text_cls or CLASSIFIERS['text']}")
        logger.info(f"  Temperatures: {temps_sweep}")
        text_results = run_tier1_text(args, completed_keys)
        all_results.extend(text_results)
        _save_inc(all_results, "tier-1b-final")
        if not args.skip_checkpoint:
            save_checkpoint(all_results, "1b")
        logger.info(f"TIER 1b done: {len(text_results)} text results")

        # ── Tier 1: Time Series ──
        logger.info("=" * 60)
        logger.info("TIER 1c: Time Series experiments")
        logger.info(f"  Datasets: {args.ts_datasets or ['ecg200','forda','etth1','weather']}")
        logger.info(f"  Generators: {args.ts_gens or GENERATORS['time_series']}")
        logger.info(f"  Classifiers: {args.ts_cls or CLASSIFIERS['time_series']}")
        ts_results = run_tier1_timeseries(args, completed_keys)
        all_results.extend(ts_results)
        _save_inc(all_results, "tier-1c-final")
        if not args.skip_checkpoint:
            save_checkpoint(all_results, "1c")
        logger.info(f"TIER 1c done: {len(ts_results)} time series results")

    # ── Tier 2: Image ──
    if 2 in args.tiers:
        logger.info("=" * 60)
        logger.info("TIER 2: Image experiments")
        logger.info(f"  Datasets: {args.img_datasets or ['cifar10','tiny_imagenet','celeba','imagenet100']}")
        logger.info(f"  Generators: {args.img_gens or GENERATORS['image']}")
        logger.info(f"  Classifiers: {args.img_cls or CLASSIFIERS['image']}")
        img_results = run_tier2_image(args, completed_keys)
        all_results.extend(img_results)
        _save_inc(all_results, "tier-2-final")
        if not args.skip_checkpoint:
            save_checkpoint(all_results, "2")
        logger.info(f"TIER 2 done: {len(img_results)} image results")

    # ── Tier 2b: Domain-specific ──
    run_domains = 2 in args.tiers
    if hasattr(args, 'skip_domains') and args.skip_domains:
        run_domains = False
    if run_domains:
        logger.info("=" * 60)
        logger.info("TIER 2b: Domain-specific experiments (Table F4)")
        domain_results = run_tier2b_domains(args, completed_keys)
        all_results.extend(domain_results)
        _save_inc(all_results, "tier-2b-final")
        if not args.skip_checkpoint:
            save_checkpoint(all_results, "2b")
        logger.info(f"TIER 2b done: {len(domain_results)} domain results")

    # ── Tier 3: Bounds & Baselines ──
    if 3 in args.tiers:
        logger.info("=" * 60)
        logger.info("TIER 3: Bound computation + baseline methods")
        all_results = run_tier3_bounds_and_baselines(all_results)
        _save_inc(all_results, "tier-3-final")
        if not args.skip_checkpoint:
            save_checkpoint(all_results, "3")
        logger.info(f"TIER 3 done: bounds computed for {len(all_results)} results")

    # ── Tier 4: Extended Analysis ──
    if 4 in args.tiers:
        logger.info("=" * 60)
        logger.info("TIER 4a: Overlap analysis (Table F5)")
        run_tier4_overlap_analysis(all_results)

        logger.info("TIER 4b: ACF ablation (Table A1)")
        run_tier4_acf_ablation(all_results)

        if not args.skip_scaling:
            logger.info("TIER 4c: Scaling analysis (Table 5)")
            run_tier4_scaling(args)
        else:
            logger.info("TIER 4c: Scaling analysis SKIPPED (--skip-scaling)")

        if not args.skip_divergence:
            logger.info("TIER 4d: Divergence comparison (§6.7)")
            run_tier4_divergence_comparison()
        else:
            logger.info("TIER 4d: Divergence comparison SKIPPED (--skip-divergence)")

        if not args.skip_sensitivity:
            logger.info("TIER 4e: FER sensitivity (§3.6)")
            run_tier4_fer_sensitivity(args)
        else:
            logger.info("TIER 4e: FER sensitivity SKIPPED (--skip-sensitivity)")

        logger.info("TIER 4 done")

    # ── Final Save & Table Generation ──
    logger.info("=" * 60)
    from lib.tables import save_results, generate_all_tables
    save_results(all_results)
    logger.info(f"Total experiments: {len(all_results)}")

    # Generate all LaTeX tables
    n_G = args.nG[-1] if args.nG else 10000
    generate_all_tables(all_results, n_G)
    logger.info("All tables generated ✓")

    # Quick summary
    logger.info("\n" + "=" * 50)
    logger.info("--- Quick Summary ---")
    for mod in ["tabular", "image", "text", "time_series"]:
        mod_results = [r for r in all_results
                       if r.get('modality') == mod and abs(r.get('n_G', 0) - n_G) < 100]
        if mod_results:
            best = min(mod_results, key=lambda r: r.get('mae_pp', 999))
            logger.info(f"  {mod:12s} | {best.get('generator',''):12s} | "
                        f"{best.get('classifier',''):12s} | "
                        f"{best.get('dataset',''):12s} | "
                        f"MAE={best.get('mae_pp',0):.2f}pp")
    logger.info("=" * 50)


if __name__ == "__main__":
    import time
    t0 = time.time()
    try:
        main()
        elapsed = time.time() - t0
        logger.info(f"Pipeline completed in {timedelta(seconds=int(elapsed))}")
    except KeyboardInterrupt:
        logger.info("=" * 50)
        logger.info("⏸  Interrupted by user — partial results already saved to disk")
        logger.info("   Resume with: python run_full.py --resume <tier> --tiers ...")
        logger.info("=" * 50)
    except Exception as e:
        logger.error("=" * 50)
        logger.error(f"FATAL: {e}")
        logger.error("Partial results already saved to disk (auto-save every N)")
        logger.error("Resume with: python run_full.py --resume <tier> --tiers ...")
        logger.error("=" * 50)
        traceback.print_exc()
