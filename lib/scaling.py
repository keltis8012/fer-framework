"""
=============================================================================
Sample Efficiency Scaling Analysis — Table 5
=============================================================================
Fits power-law E(n_G) = C × n_G^{−α} to measure how rapidly synthetic
evaluation error decays with generator sample size.

Theory (Theorem 1): E ≤ O(n_G^{−1/2}) → α_theoretical = 0.5
Empirical: varies by modality and generator quality.

Reference: paper §5.3 "Sample Efficiency & Scaling Laws"
=============================================================================
"""
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple
from scipy.optimize import curve_fit
from scipy.stats import linregress

from .config import (logger, SEED, RESULTS,
                     FULL_GENERATOR_SAMPLES)

# ═══════════════════════════════════════════════════════════════════════════
# Power-law fitting
# ═══════════════════════════════════════════════════════════════════════════

def power_law(x: np.ndarray, C: float, alpha: float) -> np.ndarray:
    """E(n_G) = C * n_G^{-alpha}"""
    return C * np.power(x, -alpha)


def fit_power_law(n_G_values: List[int], mae_values: List[float]) -> Dict:
    """
    Fit power law E = C × n_G^{−α} to (n_G, MAE) pairs.

    Returns:
        C:           Scale constant
        alpha:       Decay exponent (theoretical max: 0.5)
        R2_log:      R² in log-log space
        R2_linear:   R² in linear space
        rmse:        Root-mean-square error of fit
        predicted:   Predicted MAE at each n_G
    """
    x = np.array(n_G_values, dtype=np.float64)
    y = np.array(mae_values, dtype=np.float64)

    # Remove NaN/inf
    mask = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if mask.sum() < 3:
        return {"C": None, "alpha": None, "R2_log": None, "rmse": None,
                "status": f"insufficient data ({mask.sum()}/{len(y)} valid)"}

    x, y = x[mask], y[mask]

    # Weighted curve fit (weight ∝ √n_G — larger n_G more reliable)
    try:
        weights = np.sqrt(x)
        popt, _ = curve_fit(power_law, x, y, p0=[10.0, 0.5],
                           sigma=1.0/weights, maxfev=5000)
        C, alpha = popt
        alpha = max(alpha, 0.01)  # ensure positive
    except (RuntimeError, ValueError):
        # Fallback: linear fit in log-log space
        log_x = np.log(x[x > 0])
        log_y = np.log(y[x > 0])
        slope, intercept, r_val, p_val, std_err = linregress(log_x, log_y)
        alpha = -slope
        C = np.exp(intercept)

    # R² in log-log space
    log_x = np.log(x)
    log_y = np.log(y)
    log_pred = np.log(C) - alpha * log_x
    ss_res_log = np.sum((log_y - log_pred) ** 2)
    ss_tot_log = np.sum((log_y - log_y.mean()) ** 2)
    R2_log = 1.0 - ss_res_log / ss_tot_log if ss_tot_log > 0 else 0.0

    # R² in linear space
    y_pred = power_law(x, C, alpha)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    R2_linear = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    rmse = np.sqrt(np.mean((y - y_pred) ** 2))

    return {
        "C": round(C, 4),
        "alpha": round(alpha, 4),
        "alpha_ratio": round(alpha / 0.5, 4),  # relative to theoretical max
        "R2_log": round(R2_log, 4),
        "R2_linear": round(R2_linear, 4),
        "rmse": round(rmse, 4),
        "n_points": len(x),
        "n_G_values": x.tolist(),
        "mae_values": y.tolist(),
        "predicted": y_pred.tolist(),
    }

# ═══════════════════════════════════════════════════════════════════════════
# Scaling experiment runner
# ═══════════════════════════════════════════════════════════════════════════

def run_scaling_tabular(n_G_values: List[int] = None,
                         small: bool = False) -> Dict[str, Dict]:
    """
    Run tabular scaling experiments across all (dataset, generator, classifier)
    combos at every n_G value.

    Returns dict keyed by 'dataset/generator/classifier' with fit results.
    """
    from .tabular import run_tabular_experiment
    from .config import DATASET_CONFIGS, GENERATORS, CLASSIFIERS

    if n_G_values is None:
        n_G_values = FULL_GENERATOR_SAMPLES

    scaling_results = {}
    datasets = ["adult", "covertype", "higgs"]

    for ds in datasets:
        for gen in GENERATORS["tabular"]:
            for cls in CLASSIFIERS["tabular"]:
                key = f"{ds}/{gen}/{cls}"
                logger.info(f"  Scaling tabular: {key}")

                mae_series = []
                for n_G in n_G_values:
                    try:
                        r = run_tabular_experiment(ds, gen, cls, n_G, small=small)
                        mae_series.append(r.get("mae_pp", None))
                    except Exception as e:
                        logger.warning(f"    n_G={n_G} failed: {e}")
                        mae_series.append(None)

                valid_nG = [n for n, m in zip(n_G_values, mae_series) if m is not None]
                valid_mae = [m for m in mae_series if m is not None]

                fit = fit_power_law(valid_nG, valid_mae)
                fit["modality"] = "tabular"
                fit["dataset"] = ds
                fit["generator"] = gen
                fit["classifier"] = cls
                scaling_results[key] = fit
                logger.info(f"    α={fit['alpha']:.3f}, R²_log={fit['R2_log']:.3f}")

    return scaling_results


def run_scaling_text(n_G_values: List[int] = None,
                      small: bool = False) -> Dict[str, Dict]:
    """Run text scaling experiments."""
    from .text import run_text_experiment
    from .config import DATASET_CONFIGS, GENERATORS, CLASSIFIERS

    if n_G_values is None:
        n_G_values = FULL_GENERATOR_SAMPLES

    scaling_results = {}
    datasets = ["ag_news", "imdb", "sst2"]

    for ds in datasets:
        for gen in GENERATORS["text"]:
            for cls in CLASSIFIERS["text"]:
                key = f"{ds}/{gen}/{cls}"
                logger.info(f"  Scaling text: {key}")

                mae_series = []
                for n_G in n_G_values:
                    try:
                        r = run_text_experiment(ds, gen, cls, n_G, small=small, temperature=0.7)
                        mae_series.append(r.get("mae_pp", None))
                    except Exception as e:
                        logger.warning(f"    n_G={n_G} failed: {e}")
                        mae_series.append(None)

                valid_nG = [n for n, m in zip(n_G_values, mae_series) if m is not None]
                valid_mae = [m for m in mae_series if m is not None]

                fit = fit_power_law(valid_nG, valid_mae)
                fit["modality"] = "text"
                fit["dataset"] = ds
                fit["generator"] = gen
                fit["classifier"] = cls
                scaling_results[key] = fit
                logger.info(f"    α={fit['alpha']:.3f}, R²_log={fit['R2_log']:.3f}")

    return scaling_results


def run_scaling_image(n_G_values: List[int] = None,
                       small: bool = False) -> Dict[str, Dict]:
    """Run image scaling experiments (CIFAR-10 with DDPM)."""
    from .image import run_image_experiment
    from .config import DATASET_CONFIGS, GENERATORS, CLASSIFIERS

    if n_G_values is None:
        # Image at 10000 is expensive — use fewer points
        n_G_values = [1000, 3000, 5000, 10000]

    scaling_results = {}
    datasets = ["cifar10"]
    generators = ["ddpm"]  # DDPM is the primary image generator
    classifiers_list = CLASSIFIERS["image"]

    for ds in datasets:
        for gen in generators:
            for cls_name in classifiers_list:
                key = f"{ds}/{gen}/{cls_name}"
                logger.info(f"  Scaling image: {key}")

                mae_series = []
                for n_G in n_G_values:
                    try:
                        r = run_image_experiment(ds, gen, cls_name, n_G, small=small)
                        mae_series.append(r.get("mae_pp", None))
                    except Exception as e:
                        logger.warning(f"    n_G={n_G} failed: {e}")
                        mae_series.append(None)

                valid_nG = [n for n, m in zip(n_G_values, mae_series) if m is not None]
                valid_mae = [m for m in mae_series if m is not None]

                fit = fit_power_law(valid_nG, valid_mae)
                fit["modality"] = "image"
                fit["dataset"] = ds
                fit["generator"] = gen
                fit["classifier"] = cls_name
                scaling_results[key] = fit
                logger.info(f"    α={fit['alpha']:.3f}, R²_log={fit['R2_log']:.3f}")

    return scaling_results


def run_scaling_time_series(n_G_values: List[int] = None,
                             small: bool = False) -> Dict[str, Dict]:
    """Run time series scaling experiments."""
    from .timeseries import run_ts_experiment
    from .config import DATASET_CONFIGS, GENERATORS, CLASSIFIERS

    if n_G_values is None:
        n_G_values = [500, 1000, 3000, 5000]

    scaling_results = {}
    datasets = ["ecg200", "forda", "har", "etth1", "weather"]
    generators = GENERATORS["time_series"]
    classifiers_list = CLASSIFIERS["time_series"]

    for ds in datasets:
        for gen in generators:
            for cls_name in classifiers_list:
                key = f"{ds}/{gen}/{cls_name}"
                logger.info(f"  Scaling TS: {key}")

                mae_series = []
                for n_G in n_G_values:
                    try:
                        r = run_ts_experiment(ds, gen, cls_name, n_G, small=small)
                        mae_series.append(r.get("mae_pp", None))
                    except Exception as e:
                        logger.warning(f"    n_G={n_G} failed: {e}")
                        mae_series.append(None)

                valid_nG = [n for n, m in zip(n_G_values, mae_series) if m is not None]
                valid_mae = [m for m in mae_series if m is not None]

                fit = fit_power_law(valid_nG, valid_mae)
                fit["modality"] = "time_series"
                fit["dataset"] = ds
                fit["generator"] = gen
                fit["classifier"] = cls_name
                scaling_results[key] = fit
                logger.info(f"    α={fit['alpha']:.3f}, R²_log={fit['R2_log']:.3f}")

    return scaling_results

# ═══════════════════════════════════════════════════════════════════════════
# Full orchestration
# ═══════════════════════════════════════════════════════════════════════════

def run_all_scaling(small: bool = False,
                     modalities: List[str] = None) -> Dict:
    """
    Run scaling analysis across all modalities.

    Returns:
        dict with per-modality keys, each containing per-(ds/gen/cls) fit dicts
    """
    if modalities is None:
        modalities = ["tabular", "text", "time_series"]  # image is slow

    all_fits = {}

    if "tabular" in modalities:
        logger.info("=" * 50)
        logger.info("SCALING: Tabular")
        all_fits["tabular"] = run_scaling_tabular(small=small)

    if "text" in modalities:
        logger.info("=" * 50)
        logger.info("SCALING: Text")
        all_fits["text"] = run_scaling_text(small=small)

    if "image" in modalities:
        logger.info("=" * 50)
        logger.info("SCALING: Image")
        all_fits["image"] = run_scaling_image(small=small)

    if "time_series" in modalities:
        logger.info("=" * 50)
        logger.info("SCALING: Time Series")
        all_fits["time_series"] = run_scaling_time_series(small=small)

    return all_fits


def generate_scaling_summary(all_fits: Dict) -> str:
    """
    Generate a human-readable scaling law summary (Table 5 format).

    Lines: modality | generator | dataset | α exponent | R²_log | α/α_theory
    """
    lines = []
    header = f"{'Modality':12s} {'Generator':15s} {'Dataset':12s} "
    header += f"{'α':>6s} {'α/0.5':>7s} {'R²_log':>8s} {'n_pts':>6s}"
    lines.append(header)
    lines.append("-" * 72)

    summary = []
    for modality, fits in all_fits.items():
        for key, fit in fits.items():
            if fit.get("alpha") is None:
                continue
            lines.append(
                f"{modality:12s} {fit['generator']:15s} {fit['dataset']:12s} "
                f"{fit['alpha']:6.3f} {fit['alpha_ratio']:7.3f} "
                f"{fit['R2_log']:8.4f} {fit['n_points']:6d}"
            )
            summary.append({
                "modality": modality,
                "key": key,
                "alpha": fit["alpha"],
                "alpha_ratio": fit["alpha_ratio"],
                "R2_log": fit["R2_log"],
            })

    # Modality-level averages
    lines.append("")
    lines.append("--- Modality Averages ---")
    for modality in ["tabular", "text", "time_series", "image"]:
        mod_fits = [f for f in summary if f["modality"] == modality]
        if not mod_fits:
            continue
        avg_alpha = np.mean([f["alpha"] for f in mod_fits])
        avg_r2 = np.mean([f["R2_log"] for f in mod_fits])
        lines.append(f"  {modality:12s}: mean α={avg_alpha:.3f}, "
                     f"mean R²={avg_r2:.3f} across {len(mod_fits)} fits")

    return "\n".join(lines)


def save_scaling_results(all_fits: Dict, output_path: Path = None):
    """Save scaling fits to JSON."""
    if output_path is None:
        output_path = RESULTS / "scaling_results.json"

    # Convert numpy types for JSON serialization
    clean = {}
    for mod, fits in all_fits.items():
        clean[mod] = {}
        for key, fit in fits.items():
            clean[mod][key] = {
                k: (v.item() if hasattr(v, 'item') else v)
                for k, v in fit.items()
            }

    with open(output_path, 'w') as f:
        json.dump(clean, f, indent=2)
    logger.info(f"Scaling results saved → {output_path}")
