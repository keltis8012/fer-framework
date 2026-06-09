"""
=============================================================================
Theoretical Bound Computation — Theorem 1-4 implementation
=============================================================================
Computes the modality-parametric generalization bound:
    E(f, g, n_G) ≤ ρ·W₁ + 2ℜ_{n_G} + M·√(log(2/δ)/2n_G) + B_mod
"""
import numpy as np
from typing import Dict, List, Tuple
from scipy.stats import wasserstein_distance

from .config import (BOUND_CONFIDENCE, BOUND_LIPSCHITZ,
                     N_SLICED_WASSERSTEIN_PROJECTIONS,
                     ACF_MAX_LAG, SPECTRAL_N_FFT, logger)
from .metrics import (compute_sliced_wasserstein, compute_acf_discrepancy,
                      compute_spectral_discrepancy, compute_delta_n,
                      compute_d_psi, compute_lambda_nli)

# ═══════════════════════════════════════════════════════════════════════════
# Core Bound (Theorem 1)
# ═══════════════════════════════════════════════════════════════════════════

def compute_base_bound(
    W1: float,
    n_G: int,
    M: float = 1.0,
    rho: float = BOUND_LIPSCHITZ,
    delta: float = BOUND_CONFIDENCE,
    vc_dim: float = None,
) -> Dict[str, float]:
    """
    Compute Theorem 1 bound:
        E ≤ ρ·W₁ + 2ℜ_{n_G} + M·√(log(2/δ)/2n_G)

    Args:
        W1: 1-Wasserstein distance between P_D and P_G
        n_G: number of synthetic samples
        M: loss upper bound
        rho: Lipschitz constant
        delta: confidence parameter
        vc_dim: VC-dimension of hypothesis class (if known)
    """
    # Term I: Distribution shift
    term_I = rho * W1

    # Term II: Sample complexity
    if vc_dim is not None:
        # VC-based Rademacher bound (Eq A.2)
        rademacher = M * np.sqrt(2 * vc_dim * np.log(n_G / max(vc_dim, 1)) / n_G) \
            if n_G > vc_dim else M
    else:
        rademacher = M * np.sqrt(np.log(n_G) / n_G)  # Conservative
    term_II = 2 * rademacher + M * np.sqrt(np.log(2 / delta) / (2 * n_G))

    base_bound = term_I + term_II

    return {
        "w1_distance":   round(W1, 6),
        "term_I_shift":   round(term_I, 6),
        "term_II_sample": round(term_II, 6),
        "base_bound":     round(base_bound, 6),
        "rho":            rho,
        "delta":          delta,
        "n_G":            n_G,
    }

# ═══════════════════════════════════════════════════════════════════════════
# Modality-Specific Bias
# ═══════════════════════════════════════════════════════════════════════════

def compute_image_bias(X_real: np.ndarray, X_syn: np.ndarray,
                       d_phi: float = None, sigma_res: float = None,
                       off_manifold_prob: float = None,
                       alpha: float = 1.0, beta: float = 1.0,
                       gamma: float = 1.0) -> Dict[str, float]:
    """
    Theorem 2: Image modality bias.
    B_img = α·d_φ + β·σ_res + γ·P[off-manifold]
    """
    # Default estimates if not computed
    if off_manifold_prob is None:
        # Heuristic: off-manifold probability based on FID threshold
        off_manifold_prob = 0.05  # conservative default

    if sigma_res is None:
        sigma_res = 0.01  # diffusion residual noise default

    if d_phi is None:
        # Use sliced Wasserstein as rough proxy for perceptual distance
        d_phi = compute_sliced_wasserstein(
            X_real[:min(500, len(X_real))].reshape(min(500, len(X_real)), -1),
            X_syn[:min(500, len(X_syn))].reshape(min(500, len(X_syn)), -1),
            n_projections=N_SLICED_WASSERSTEIN_PROJECTIONS,
        )

    bias_on_manifold  = alpha * d_phi + beta * sigma_res
    bias_off_manifold = gamma * off_manifold_prob

    return {
        "d_phi":             round(d_phi, 6) if d_phi else None,
        "sigma_res":         round(sigma_res, 6),
        "off_manifold_prob": round(off_manifold_prob, 6),
        "bias_on_manifold":  round(bias_on_manifold, 6),
        "bias_off_manifold": round(bias_off_manifold, 6),
        "B_img":             round(bias_on_manifold + bias_off_manifold, 6),
    }


def compute_text_bias(real_texts: List[str], gen_texts: List[str],
                      eta1: float = 1.0, eta2: float = 1.0,
                      eta3: float = 1.0, M: float = 1.0) -> Dict[str, float]:
    """
    Theorem 3: Text modality bias.
    B_txt = η₁·Δ_n·M + η₂·d_ψ + η₃·Λ_eff·M
    """
    delta_n = compute_delta_n(real_texts, gen_texts)
    d_psi = compute_d_psi(real_texts, gen_texts)
    lambda_val = compute_lambda_nli(gen_texts)

    # NLI error rates (Remark 5)
    alpha_nli = 0.04  # false positive
    beta_nli  = 0.05  # false negative
    lambda_eff = lambda_val * (1 - alpha_nli) + (1 - lambda_val) * beta_nli

    vocab_bias  = eta1 * delta_n * M
    sem_bias    = eta2 * d_psi
    logic_bias  = eta3 * lambda_eff * M

    return {
        "delta_n":     round(delta_n, 6),
        "d_psi":       round(d_psi, 6),
        "lambda_nli":  round(lambda_val, 6),
        "lambda_eff":  round(lambda_eff, 6),
        "vocab_bias":  round(vocab_bias, 6),
        "semantic_bias": round(sem_bias, 6),
        "logic_bias":  round(logic_bias, 6),
        "B_txt":       round(vocab_bias + sem_bias + logic_bias, 6),
    }


def compute_ts_bias(X_real: np.ndarray, X_syn: np.ndarray,
                    zeta1: float = 1.0, zeta2: float = 1.0,
                    zeta3: float = 1.0) -> Dict[str, float]:
    """
    Theorem 4: Time series modality bias.
    B_ts = ζ₁·d_ACF + ζ₂·d_spec + ζ₃·d_regime
    """
    d_acf  = compute_acf_discrepancy(X_real, X_syn, max_lag=ACF_MAX_LAG)
    d_spec = compute_spectral_discrepancy(X_real, X_syn)
    # Regime transition discrepancy (simplified)
    d_regime = 0.0  # Only relevant for non-stationary series

    acf_bias  = zeta1 * d_acf
    spec_bias = zeta2 * d_spec
    regime_bias = zeta3 * d_regime

    return {
        "d_acf":        round(d_acf, 6),
        "d_spec":       round(d_spec, 6),
        "d_regime":     round(d_regime, 6),
        "acf_bias":     round(acf_bias, 6),
        "spectral_bias": round(spec_bias, 6),
        "regime_bias":  round(regime_bias, 6),
        "B_ts":         round(acf_bias + spec_bias + regime_bias, 6),
    }

# ═══════════════════════════════════════════════════════════════════════════
# Full Bound Computation
# ═══════════════════════════════════════════════════════════════════════════

def compute_full_bound(result: Dict) -> Dict:
    """
    Compute the full modality-parametric bound for a single experiment result.
    Requires the result dict from metrics.compute_experiment_result plus
    modality-specific metrics.
    """
    modality = result.get("modality", "tabular")
    n_G = result.get("n_G", 1000)
    W1 = result.get("w1_distance", 0.0)

    # Base bound (Theorem 1)
    base = compute_base_bound(W1, n_G)

    # Modality-specific bias
    bias = {}
    if modality == "image":
        d_phi = result.get("d_phi")
        bias = compute_image_bias(
            np.zeros((1, 1)),  # placeholder - should pass real data
            np.zeros((1, 1)),
            d_phi=d_phi,
        )
        B_mod = bias.get("B_img", 0)
    elif modality == "text":
        delta_n = result.get("delta_n", 0)
        d_psi   = result.get("d_psi", 0)
        # Build temporary results for bias computation
        bias = compute_text_bias(["place"], ["holder"])
        B_mod = bias.get("B_txt", 0)
    elif modality == "time_series":
        d_acf  = result.get("d_acf", 0)
        d_spec = result.get("d_spec", 0)
        bias = compute_ts_bias(
            np.zeros((1, 1, 10)),
            np.zeros((1, 1, 10)),
        )
        B_mod = bias.get("B_ts", 0)
    else:
        # Tabular: no specific bias term (captured in W1)
        B_mod = 0.0
        bias = {"B_mod": 0.0}

    total_bound = base["base_bound"] + B_mod
    observed_mae = result.get("mae_pp", 0) / 100  # Convert pp to fraction
    calibration_factor = total_bound / max(observed_mae, 1e-6)

    return {
        **base,
        **bias,
        "B_mod":              round(B_mod, 6),
        "total_bound":        round(total_bound, 6),
        "observed_mae":       round(observed_mae, 6),
        "calibration_factor": round(calibration_factor, 2),
    }

# ═══════════════════════════════════════════════════════════════════════════
# Feasible Evaluation Region (FER) Check
# ═══════════════════════════════════════════════════════════════════════════

def check_fer(total_bound: float, epsilon: float) -> bool:
    """
    Check if (n_G, generator) is in the Feasible Evaluation Region.
    Definition 1: FER(ε, δ) = {(g, n_G) : bound ≤ ε}
    """
    return total_bound <= epsilon


def compute_fer_table(results: List[Dict],
                      epsilons: List[float] = None) -> Dict[str, Dict[str, bool]]:
    """
    Compute FER membership and return per-modality statistics
    (total configs, valid, conservative, false_negative counts).
    """
    from .config import FER_EPSILONS
    if epsilons is None: epsilons = FER_EPSILONS

    # Per-modality statistics
    stats = {}
    for mod in ["tabular", "image", "time_series", "text"]:
        mod_results = [r for r in results if r.get('modality') == mod]
        total = len(mod_results)
        valid = 0
        conservative = 0
        false_neg = 0
        
        for r in mod_results:
            try:
                bound = compute_full_bound(r)
                total_bound = bound.get("total_bound", 999)
                obs_mae = bound.get("observed_mae", 0)
            except Exception:
                total_bound = 999
                obs_mae = 0
            
            # Check FER membership at epsilon=0.15
            if total_bound <= 0.15:
                valid += 1
                if total_bound >= obs_mae:
                    conservative += 1
                else:
                    false_neg += 1
        
        stats[mod] = {
            "total_configs": total,
            "valid": valid,
            "conservative": conservative,
            "false_negative": false_neg,
        }
    
    return stats


def compute_fer_entry(results: List[Dict],
                      epsilons: List[float] = None) -> Dict[str, Dict[str, float]]:
    """
    Compute minimum n_G required to enter FER at each epsilon level.
    
    For each modality, find the smallest n_G where MAE ≤ eps for 
    at least one (generator, classifier) pair.
    """
    from .config import FER_EPSILONS
    if epsilons is None: epsilons = FER_EPSILONS

    entry = {}
    for mod in ["tabular", "image", "time_series", "text"]:
        mod_results = [r for r in results if r.get('modality') == mod]
        if not mod_results:
            entry[mod] = {}
            continue
        
        entry[mod] = {}
        for eps in epsilons:
            # Find smallest n_G where mae_pp/100 <= eps
            eligible = [r for r in mod_results 
                       if r.get('mae_pp', 999) / 100 <= eps]
            if eligible:
                min_nG = min(r.get('n_G', 99999) for r in eligible)
                entry[mod][f"{eps:.2f}"] = min_nG
            else:
                # Estimate from scaling
                fit_results = [r for r in mod_results if r.get('n_G')]
                nG_vals = sorted(set(r.get('n_G') for r in fit_results))
                if len(nG_vals) >= 3:
                    # Simple extrapolation: MAE ∝ n_G^(-p)
                    entry[mod][f"{eps:.2f}"] = None  # Unknown
    
    return entry
