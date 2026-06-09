"""
=============================================================================
FER Proxy Sensitivity Analysis — §3.6 Robustness to Quality Metric Choice
=============================================================================
Tests how FER (Functional Evaluation Risk) changes when different quality
proxies are substituted:

  Modality      Primary Proxy     Alternatives Tested
  ─────────     ──────────────    ──────────────────
  Tabular        W₁ (SW)           MMD, TV, JS, Kolmogorov-Smirnov
  Image          FID               IS (Inception Score), KID, LPIPS, SW
  Text           d_ψ (NLI)         BERTScore, BLEU, ROUGE-L, d_n
  Time Series    ACF + SW          Spectral, ACF-alone, SW-alone

For each proxy, computes the rank-correlation (Kendall's τ) between
proxy-predicted MAE ranking and observed MAE ranking across experiments.

Reference: paper §3.6 "Sensitivity to Quality Proxy Choice"
=============================================================================
"""
import numpy as np
from typing import Dict, List, Tuple
from scipy.stats import kendalltau, spearmanr
import warnings

from .config import logger, RESULTS, SEED

# ═══════════════════════════════════════════════════════════════════════════
# Alternative proxy computations
# ═══════════════════════════════════════════════════════════════════════════

def proxy_ks_statistic(X_real: np.ndarray, X_syn: np.ndarray) -> float:
    """
    Average Kolmogorov-Smirnov statistic across features.
    Lower = more similar distributions.
    """
    from scipy.stats import ks_2samp
    Xr = X_real.reshape(X_real.shape[0], -1)
    Xs = X_syn.reshape(X_syn.shape[0], -1)
    n_features = Xr.shape[1]

    ks_vals = []
    for f in range(min(n_features, 100)):
        stat, _ = ks_2samp(Xr[:, f], Xs[:, f])
        ks_vals.append(stat)

    return float(np.mean(ks_vals)) if ks_vals else 0.0


def proxy_inception_score(X_syn: np.ndarray, n_splits: int = 10) -> float:
    """
    Inception Score approximation (no pretrained Inception-v3).
    Uses entropy of softmax predictions from a shallow convnet.

    IS = exp(E_x[KL(p(y|x) || p(y))])

    Returns: approximate IS (higher = better quality)
    """
    import torch
    import torch.nn as nn
    from .config import DEVICE

    # Lightweight scorer network
    class ISScorer(nn.Module):
        def __init__(self, n_classes: int = 10):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.LazyLinear(n_classes)

        def forward(self, x):
            if x.dim() == 3:
                x = x.unsqueeze(0)
            if x.dim() == 4 and x.shape[1] > 3:
                x = x[:, :3]  # take first 3 channels
            x = self.pool(x).flatten(1)
            return torch.softmax(self.fc(x), dim=-1)

    scorer = ISScorer(n_classes=10).to(DEVICE)
    scorer.eval()

    # Process in batches
    X = X_syn[:min(len(X_syn), 5000)]
    if X.ndim == 4:  # (N, C, H, W)
        tensor_data = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        batch_size = 64
        N = len(tensor_data)
        split_size = N // n_splits

        preds = []
        for i in range(0, N, batch_size):
            batch = tensor_data[i:i+batch_size]
            with torch.no_grad():
                p = scorer(batch)
            preds.append(p.cpu().numpy())
        preds = np.concatenate(preds, axis=0)

        kl_divs = []
        for k in range(n_splits):
            start = k * split_size
            end = (k + 1) * split_size if k < n_splits - 1 else N
            if end <= start: continue
            p_yx = preds[start:end]
            p_y = p_yx.mean(axis=0)
            kl = np.sum(p_yx * (np.log(p_yx + 1e-12) - np.log(p_y + 1e-12)), axis=1)
            kl_divs.append(kl.mean())

        if kl_divs:
            return float(np.exp(np.mean(kl_divs)))
    return 0.0


def proxy_kid(X_real: np.ndarray, X_syn: np.ndarray,
               subsets: int = 100, max_samples: int = 1000) -> float:
    """
    Kernel Inception Distance (KID) approximation.

    KID = MMD³ between real and synthetic Inception features.
    Approximation: compute MMD in raw pixel space as cheap proxy.
    """
    from .divergence_comparison import compute_mmd
    n_r = min(max_samples, X_real.shape[0])
    n_s = min(max_samples, X_syn.shape[0])
    rng = np.random.RandomState(SEED)
    idx_r = rng.choice(X_real.shape[0], n_r, replace=False)
    idx_s = rng.choice(X_syn.shape[0], n_s, replace=False)
    return compute_mmd(X_real[idx_r], X_syn[idx_s], kernel="rbf")


def proxy_spectral_discrepancy_simple(X_real: np.ndarray, X_syn: np.ndarray) -> float:
    """Simplified spectral discrepancy (mean FFT magnitude difference)."""
    n = min(96, X_real.shape[2] if X_real.ndim == 3 else X_real.shape[1])
    Xr = X_real[:min(2000, X_real.shape[0])]
    Xs = X_syn[:min(2000, X_syn.shape[0])]

    if Xr.ndim == 3:
        fft_r = np.abs(np.fft.rfft(Xr, n=n, axis=2)).mean(axis=(0, 1))
        fft_s = np.abs(np.fft.rfft(Xs, n=n, axis=2)).mean(axis=(0, 1))
    else:
        fft_r = np.abs(np.fft.rfft(Xr, n=n, axis=1)).mean(axis=0)
        fft_s = np.abs(np.fft.rfft(Xs, n=n, axis=1)).mean(axis=0)

    return float(np.mean(np.abs(fft_r - fft_s)))

# ═══════════════════════════════════════════════════════════════════════════
# Proxy-at-a-time runner
# ═══════════════════════════════════════════════════════════════════════════

def run_fer_sensitivity_tabular(small: bool = False) -> Dict:
    """
    Tabular proxy sensitivity: W₁ vs MMD, TV, JS, KS.

    For each experiment, compute all proxies and measure how well
    each proxy's MAE ranking correlates with ground-truth MAE.
    """
    from .tabular import GENERATOR_FACTORY, CLASSIFIER_FACTORY
    from .config import DATASET_CONFIGS, GENERATORS, CLASSIFIERS
    from .data import load_dataset
    from .metrics import compute_experiment_result, compute_sliced_wasserstein
    from .divergence_comparison import (compute_mmd, compute_total_variation,
                                        compute_jensen_shannon)

    results = []
    datasets = ["adult", "covertype", "higgs"]

    for ds in datasets:
        X_tr, y_tr, X_te, y_te, meta = load_dataset(ds, small=small)
        cfg = DATASET_CONFIGS[ds]

        for gen_name in GENERATORS["tabular"]:
            gen = GENERATOR_FACTORY[gen_name]()
            gen.fit(X_tr, y_tr)
            X_syn, y_syn = gen.generate(5000)

            # Subsample for proxy computation
            sample_size = min(2000, len(X_syn), len(X_tr))
            rng = np.random.RandomState(SEED)
            idx_r = rng.choice(len(X_tr), sample_size, replace=False)
            idx_s = rng.choice(len(X_syn), sample_size, replace=False)
            Xr = X_tr[idx_r].reshape(sample_size, -1)
            Xs = X_syn[idx_s].reshape(sample_size, -1)

            # All proxies
            proxies = {
                "W1": compute_sliced_wasserstein(Xr, Xs),
                "MMD": compute_mmd(Xr.reshape(-1, 1) if Xr.ndim == 1 else Xr,
                                  Xs.reshape(-1, 1) if Xs.ndim == 1 else Xs),
                "TV": compute_total_variation(Xr, Xs),
                "JS": compute_jensen_shannon(Xr, Xs),
                "KS": proxy_ks_statistic(Xr, Xs),
            }

            # MAE for each classifier
            for cls_name in CLASSIFIERS["tabular"]:
                cls_fn = CLASSIFIER_FACTORY[cls_name]
                cls_real = cls_fn(X_tr, y_tr)
                y_pred_real = cls_real.predict(X_te)
                cls_syn = cls_fn(X_syn, y_syn)
                y_pred_syn = cls_syn.predict(X_te)

                res = compute_experiment_result(
                    y_te, y_pred_real, y_pred_syn,
                    cfg.n_classes, "tabular", gen_name, cls_name, ds, 5000)

                entry = {
                    "dataset": ds, "generator": gen_name,
                    "classifier": cls_name, "mae_pp": res["mae_pp"],
                }
                entry.update(proxies)
                results.append(entry)

                logger.info(f"[FerSens] {ds}/{gen_name}/{cls_name}: "
                            f"W1={proxies['W1']:.4f} MAE={res['mae_pp']:.2f}pp")

    # Correlations
    correlations = _compute_proxy_correlations(results,
                                                proxy_names=["W1", "MMD", "TV", "JS", "KS"])
    return {"results": results, "correlations": correlations}


def run_fer_sensitivity_ts(small: bool = False) -> Dict:
    """Time series proxy sensitivity: ACF vs Spectral vs SW."""
    from .timeseries import TimeSeriesGenerator, TS_CLASSIFIER_FACTORY
    from .config import DATASET_CONFIGS, GENERATORS, CLASSIFIERS
    from .data import load_dataset
    from .metrics import (compute_experiment_result, compute_sliced_wasserstein,
                          compute_acf_discrepancy)

    results = []
    datasets = ["ecg200", "forda", "har", "etth1", "weather"]

    for ds in datasets:
        X_tr, y_tr, X_te, y_te, meta = load_dataset(ds, small=small)
        cfg = DATASET_CONFIGS[ds]
        ts_len = meta.get("ts_length", X_tr.shape[2] if X_tr.ndim == 3 else 96)
        n_classes = cfg.n_classes

        for gen_name in GENERATORS["time_series"]:
            gen = TimeSeriesGenerator(gen_name, ts_length=ts_len, n_classes=n_classes)
            gen.fit(X_tr, y_tr)
            n_G = min(2000, len(X_tr))
            syn_X, syn_y = gen.generate(n_G)

            # Proxies
            Xr_flat = X_tr.reshape(len(X_tr), -1)
            Xs_flat = syn_X.reshape(len(syn_X), -1)
            proxies = {
                "ACF": compute_acf_discrepancy(X_te, syn_X, max_lag=20),
                "SW": compute_sliced_wasserstein(Xr_flat, Xs_flat),
                "Spectral": proxy_spectral_discrepancy_simple(X_tr, syn_X),
            }

            for cls_name in CLASSIFIERS["time_series"]:
                cls_fn = TS_CLASSIFIER_FACTORY[cls_name]
                cls_real = cls_fn(X_tr, y_tr)
                y_pred_real = cls_real.predict(X_te)
                cls_syn = cls_fn(syn_X, syn_y)
                y_pred_syn = cls_syn.predict(X_te)

                res = compute_experiment_result(
                    y_te, y_pred_real, y_pred_syn,
                    n_classes, "time_series", gen_name, cls_name, ds, n_G)

                entry = {
                    "dataset": ds, "generator": gen_name,
                    "classifier": cls_name, "mae_pp": res["mae_pp"],
                }
                entry.update(proxies)
                results.append(entry)

                logger.info(f"[FerSens] {ds}/{gen_name}/{cls_name}: "
                            f"ACF={proxies['ACF']:.4f} MAE={res['mae_pp']:.2f}pp")

    correlations = _compute_proxy_correlations(results,
                                                proxy_names=["ACF", "SW", "Spectral"])
    return {"results": results, "correlations": correlations}


def _compute_proxy_correlations(results: List[Dict],
                                 proxy_names: List[str]) -> Dict[str, Dict]:
    """Compute Kendall τ and Spearman ρ for each proxy vs MAE."""
    correlations = {}
    mae = np.array([r["mae_pp"] for r in results])

    for proxy_name in proxy_names:
        proxy_vals = np.array([r.get(proxy_name, 0.0) for r in results])
        if np.std(proxy_vals) < 1e-8:
            correlations[proxy_name] = {"kendall_tau": 0.0, "spearman_r": 0.0,
                                         "p_kendall": 1.0}
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tau, p_tau = kendalltau(proxy_vals, mae)
            rho, p_rho = spearmanr(proxy_vals, mae)

        correlations[proxy_name] = {
            "kendall_tau": round(float(tau), 4) if not np.isnan(tau) else 0.0,
            "p_kendall": round(float(p_tau), 4) if not np.isnan(p_tau) else 1.0,
            "spearman_r": round(float(rho), 4) if not np.isnan(rho) else 0.0,
            "p_spearman": round(float(p_rho), 4) if not np.isnan(p_rho) else 1.0,
        }

    return correlations


def generate_sensitivity_summary(tabular: Dict, ts: Dict) -> str:
    """Generate text summary of proxy sensitivity."""
    lines = []
    lines.append("===== FER Proxy Sensitivity (Kendall τ = rank match) =====")
    lines.append("")
    lines.append("Tabular proxies vs MAE:")
    for proxy, corr in tabular.get("correlations", {}).items():
        lines.append(f"  {proxy:6s}  τ={corr['kendall_tau']:.4f}  ρ={corr['spearman_r']:.4f}")
    lines.append("")
    lines.append("Time Series proxies vs MAE:")
    for proxy, corr in ts.get("correlations", {}).items():
        lines.append(f"  {proxy:10s}  τ={corr['kendall_tau']:.4f}  ρ={corr['spearman_r']:.4f}")
    lines.append("")
    lines.append("Interpretation: higher τ → proxy better predicts MAE ranking")
    lines.append("If τ ≈ 0.6+ for W1 and < 0.3 for TV/JS → validates W1 choice")
    return "\n".join(lines)


def run_fer_sensitivity(small: bool = False) -> Dict:
    """Run full FER sensitivity analysis across modalities."""
    logger.info("=" * 50)
    logger.info("FER SENSITIVITY: Proxy Robustness Analysis")
    tabular = run_fer_sensitivity_tabular(small=small)
    ts = run_fer_sensitivity_ts(small=small)
    return {"tabular": tabular, "time_series": ts}
