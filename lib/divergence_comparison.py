"""
=============================================================================
Divergence Comparison — §6.7 Wasserstein vs MMD vs TV
=============================================================================
Computes three distributional divergences between real and synthetic data
to validate W₁ as the optimal quality proxy for FER:

  W₁:     1-Wasserstein distance   (paper's primary metric)
  MMD:    Maximum Mean Discrepancy  (RBF kernel)
  TV:     Total Variation distance  (binned histogram)

Each is computed per (dataset, generator, n_G) and the correlation
between divergence magnitude and FER accuracy (MAE) is measured.

Reference: paper §6.7 "Divergence Metric Comparison"
=============================================================================
"""
import numpy as np
from typing import Dict, List, Tuple
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import r2_score, mean_squared_error

from .config import logger, RESULTS, SEED
from .metrics import compute_sliced_wasserstein

# ═══════════════════════════════════════════════════════════════════════════
# Divergence metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_mmd(X_real: np.ndarray, X_syn: np.ndarray,
                kernel: str = "rbf", gamma: float = None,
                n_samples: int = 2000) -> float:
    """
    Maximum Mean Discrepancy (MMD) with RBF kernel.

    MMD² = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]

    Uses subsampling for memory efficiency.
    """
    n_r = min(n_samples, X_real.shape[0])
    n_s = min(n_samples, X_syn.shape[0])

    idx_r = np.random.RandomState(SEED).choice(X_real.shape[0], n_r, replace=False)
    idx_s = np.random.RandomState(SEED).choice(X_syn.shape[0], n_s, replace=False)

    Xr = X_real[idx_r]
    Xs = X_syn[idx_s]

    if gamma is None:
        # Median heuristic
        Xr_flat = Xr.reshape(n_r, -1)
        Xs_flat = Xs.reshape(n_s, -1)
        all_data = np.vstack([Xr_flat[:min(500, n_r)], Xs_flat[:min(500, n_s)]])
        dists = np.sum(all_data**2, axis=1)[:, None] + np.sum(all_data**2, axis=1)[None] - 2 * all_data @ all_data.T
        np.fill_diagonal(dists, 0)
        gamma = 1.0 / (np.median(dists[dists > 0]) + 1e-8)

    # Flatten for kernel computation
    Xr_flat = Xr.reshape(n_r, -1)
    Xs_flat = Xs.reshape(n_s, -1)

    # K_xx: within-real kernel
    xx_norm = np.sum(Xr_flat**2, axis=1)
    K_xx = xx_norm[:, None] + xx_norm[None] - 2 * Xr_flat @ Xr_flat.T
    K_xx = np.exp(-gamma * K_xx)
    np.fill_diagonal(K_xx, 0)
    term_xx = K_xx.sum() / (n_r * (n_r - 1))

    # K_yy: within-synthetic kernel
    yy_norm = np.sum(Xs_flat**2, axis=1)
    K_yy = yy_norm[:, None] + yy_norm[None] - 2 * Xs_flat @ Xs_flat.T
    K_yy = np.exp(-gamma * K_yy)
    np.fill_diagonal(K_yy, 0)
    term_yy = K_yy.sum() / (n_s * (n_s - 1))

    # K_xy: cross kernel
    K_xy = xx_norm[:, None] + yy_norm[None] - 2 * Xr_flat @ Xs_flat.T
    K_xy = np.exp(-gamma * K_xy)
    term_xy = -2.0 * K_xy.sum() / (n_r * n_s)

    mmd2 = max(term_xx + term_yy + term_xy, 0.0)
    return float(np.sqrt(mmd2))


def compute_total_variation(X_real: np.ndarray, X_syn: np.ndarray,
                             n_bins: int = 50) -> float:
    """
    Total Variation distance via binned histograms.
    TV(P,Q) = 0.5 × Σ|p_i - q_i| per dimension, averaged.

    Bins data into n_bins quantile-based buckets per feature,
    then averages TV across features.
    """
    Xr = X_real.reshape(X_real.shape[0], -1)
    Xs = X_syn.reshape(X_syn.shape[0], -1)
    n_features = Xr.shape[1]

    tv_values = []
    for f in range(min(n_features, 100)):  # cap at 100 features
        combined = np.concatenate([Xr[:, f], Xs[:, f]])
        lo, hi = np.percentile(combined, [1, 99])
        if hi - lo < 1e-8:
            continue
        bins = np.linspace(lo, hi, n_bins + 1)
        hist_r, _ = np.histogram(Xr[:, f], bins=bins, density=True)
        hist_s, _ = np.histogram(Xs[:, f], bins=bins, density=True)
        tv_f = 0.5 * np.sum(np.abs(hist_r - hist_s)) * (hi - lo) / n_bins
        tv_values.append(tv_f)

    return float(np.mean(tv_values)) if tv_values else 0.0


def compute_jensen_shannon(X_real: np.ndarray, X_syn: np.ndarray,
                            n_bins: int = 50) -> float:
    """
    Jensen-Shannon divergence via binned histograms.
    JS(P,Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M) where M = (P+Q)/2
    Averaged across features.
    """
    Xr = X_real.reshape(X_real.shape[0], -1)
    Xs = X_syn.reshape(X_syn.shape[0], -1)
    n_features = Xr.shape[1]

    js_values = []
    for f in range(min(n_features, 100)):
        combined = np.concatenate([Xr[:, f], Xs[:, f]])
        lo, hi = np.percentile(combined, [1, 99])
        if hi - lo < 1e-8:
            continue
        bins = np.linspace(lo, hi, n_bins + 1)
        hist_r, _ = np.histogram(Xr[:, f], bins=bins, density=True)
        hist_s, _ = np.histogram(Xs[:, f], bins=bins, density=True)
        hist_r = np.clip(hist_r, 1e-12, None)
        hist_s = np.clip(hist_s, 1e-12, None)
        js_f = jensenshannon(hist_r, hist_s) ** 2  # squared JS divergence
        js_values.append(js_f)

    return float(np.mean(js_values)) if js_values else 0.0

# ═══════════════════════════════════════════════════════════════════════════
# Comparison experiment
# ═══════════════════════════════════════════════════════════════════════════

def run_divergence_comparison_tabular(
    n_G_values: List[int] = None,
    small: bool = False
) -> Dict[str, List[Dict]]:
    """
    Compute W₁, MMD, TV, JS for tabular experiments.

    For each (dataset, generator, classifier, n_G):
      1. Load data, train generator, generate synthetic
      2. Compute all 4 divergences
      3. Record MAE for correlation analysis

    Returns dict with 'results' list and 'correlations' dict.
    """
    from .tabular import GENERATOR_FACTORY, CLASSIFIER_FACTORY
    from .config import DATASET_CONFIGS, GENERATORS, CLASSIFIERS
    from .data import load_dataset
    from .metrics import compute_experiment_result

    if n_G_values is None:
        n_G_values = [1000, 5000]

    comparison_results = []
    rng = np.random.RandomState(SEED)

    for ds in ["adult", "covertype", "higgs"]:
        X_tr, y_tr, X_te, y_te, meta = load_dataset(ds, small=small)
        cfg = DATASET_CONFIGS[ds]

        for gen_name in GENERATORS["tabular"]:
            gen = GENERATOR_FACTORY[gen_name]()
            gen.fit(X_tr, y_tr)

            for n_G in n_G_values:
                X_syn, y_syn = gen.generate(n_G)

                # Subsample to common size for fair comparison
                sample_size = min(2000, len(X_syn), len(X_tr))
                idx_r = rng.choice(len(X_tr), sample_size, replace=False)
                idx_s = rng.choice(len(X_syn), sample_size, replace=False)

                Xr_use = X_tr[idx_r]
                Xs_use = X_syn[idx_s]

                # Compute all divergences
                w1 = compute_sliced_wasserstein(
                    Xr_use.reshape(sample_size, -1),
                    Xs_use.reshape(sample_size, -1))

                mmd = compute_mmd(Xr_use, Xs_use)

                tv = compute_total_variation(Xr_use, Xs_use)

                js = compute_jensen_shannon(Xr_use, Xs_use)

                # Train classifiers and get MAE
                for cls_name in CLASSIFIERS["tabular"]:
                    cls_fn = CLASSIFIER_FACTORY[cls_name]
                    cls_real = cls_fn(X_tr, y_tr)
                    y_pred_real = cls_real.predict(X_te)

                    cls_syn = cls_fn(X_syn, y_syn)
                    y_pred_syn = cls_syn.predict(X_te)

                    result = compute_experiment_result(
                        y_te, y_pred_real, y_pred_syn,
                        cfg.n_classes, "tabular", gen_name, cls_name, ds, n_G)

                    comparison_results.append({
                        "dataset": ds,
                        "generator": gen_name,
                        "classifier": cls_name,
                        "n_G": n_G,
                        "mae_pp": result["mae_pp"],
                        "w1": float(w1),
                        "mmd": float(mmd),
                        "tv": float(tv),
                        "js": float(js),
                    })

                    logger.info(f"[DivCmp] {ds}/{gen_name}/nG={n_G}: "
                                f"W1={w1:.4f} MMD={mmd:.4f} TV={tv:.4f} "
                                f"JS={js:.4f} MAE={result['mae_pp']:.2f}pp")

    # Compute correlation between each divergence and MAE
    if comparison_results:
        mae = np.array([r["mae_pp"] for r in comparison_results])
        correlations = {}
        for div_name in ["w1", "mmd", "tv", "js"]:
            div = np.array([r[div_name] for r in comparison_results])
            if np.std(div) > 0:
                corr = np.corrcoef(div, mae)[0, 1]
                r2 = r2_score(mae, _normalize(div))
            else:
                corr, r2 = 0.0, 0.0
            correlations[div_name] = {
                "pearson_r": round(float(corr), 4),
                "r2_score": round(float(r2), 4),
            }
    else:
        correlations = {}

    return {
        "results": comparison_results,
        "correlations": correlations,
        "summary": _summarize_correlations(correlations),
    }


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0,1]."""
    mi, ma = arr.min(), arr.max()
    if ma - mi < 1e-10:
        return np.zeros_like(arr)
    return (arr - mi) / (ma - mi)


def _summarize_correlations(corr: Dict) -> str:
    """Generate text summary of divergence-MAE correlations."""
    if not corr:
        return "No correlations computed"
    lines = ["Divergence vs MAE correlations:"]
    lines.append(f"  {'Metric':6s} {'Pearson r':>10s} {'R²':>8s}")
    lines.append("  " + "-" * 28)
    for name in ["w1", "mmd", "tv", "js"]:
        if name in corr:
            lines.append(f"  {name:6s} {corr[name]['pearson_r']:10.4f} {corr[name]['r2_score']:8.4f}")
    return "\n".join(lines)

# ═══════════════════════════════════════════════════════════════════════════
# Main runner
# ═══════════════════════════════════════════════════════════════════════════

def run_divergence_comparison(small: bool = False) -> Dict:
    """Run full divergence comparison across all modalities."""
    logger.info("=" * 50)
    logger.info("DIVERGENCE COMPARISON: W₁ vs MMD vs TV vs JS")

    tabular = run_divergence_comparison_tabular(small=small)

    results = {
        "tabular": tabular,
    }
    logger.info(tabular["summary"])
    return results
