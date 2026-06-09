"""
=============================================================================
Metrics & Evaluation — All Modalities
=============================================================================
Cross-references paper Equations (1)-(4) and Tables 3-8.
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from scipy.stats import wasserstein_distance

from .config import logger, DEVICE


# ═══════════════════════════════════════════════════════════════════════════
# Core Metrics
# ═══════════════════════════════════════════════════════════════════════════

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           n_classes: int) -> Dict[str, float]:
    """Standard classification metrics: accuracy, macro-F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1":  float(f1_score(y_true, y_pred, average='macro',
                                     zero_division=0)),
    }

def mae_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error (pp = percentage points × 100 for paper)."""
    return float(mean_absolute_error(y_true, y_pred))

def signed_error(y_real_pred: np.ndarray, y_syn_pred: np.ndarray,
                 y_true: np.ndarray) -> float:
    """
    Signed evaluation error Δ(f) = R̂_G(f) - R_D(f).
    Negative value = synthetic evaluation is optimistic.
    """
    real_acc = accuracy_score(y_true, y_real_pred)
    syn_acc  = accuracy_score(y_true, y_syn_pred) if len(y_syn_pred) == len(y_true) \
               else accuracy_score(y_true[:len(y_syn_pred)], y_syn_pred)
    return syn_acc - real_acc

# ═══════════════════════════════════════════════════════════════════════════
# Modality-Specific Metrics
# ═══════════════════════════════════════════════════════════════════════════

# ─── Image: FID / Inception Score ────────────────────────────────────────
def compute_fid(real_images: np.ndarray, gen_images: np.ndarray) -> float:
    """
    Frechet Inception Distance.
    Saves to temp dirs (clean-fid requires paths, not tensors).
    """
    import torch, tempfile, os
    from cleanfid import fid
    from torchvision.utils import save_image
    import torch.nn.functional as F

    nmax = min(len(real_images), len(gen_images), 5000)
    rt = torch.from_numpy(real_images[:nmax])
    gt = torch.from_numpy(gen_images[:nmax])
    if rt.shape[-1] != 299:
        rt = F.interpolate(rt, (299,299), mode='bilinear', align_corners=False)
        gt = F.interpolate(gt, (299,299), mode='bilinear', align_corners=False)

    with tempfile.TemporaryDirectory() as rd, tempfile.TemporaryDirectory() as gd:
        for j in range(len(rt)):
            save_image(rt[j], os.path.join(rd, f"{j:06d}.png"))
            save_image(gt[j], os.path.join(gd, f"{j:06d}.png"))
        return fid.compute_fid(rd, gd)

def compute_perceptual_distance(real_images: np.ndarray, gen_images: np.ndarray,
                                feature_extractor: str = "inception") -> float:
    """
    d_φ(P_D, P_G) — perceptual distance in feature space (Theorem 2).
    """
    import torch
    import torch.nn.functional as F
    from torchvision import models, transforms

    # Use InceptionV3 features
    if feature_extractor == "inception":
        model = models.inception_v3(pretrained=True, transform_input=False, aux_logits=True)
        model.fc = torch.nn.Identity()  # Remove classification head
        model.eval().to(DEVICE)
        tform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    elif feature_extractor == "clip":
        # Use CLIP features
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32', pretrained='laion2b_s34b_b79k')
        model.eval().to(DEVICE)
        def extract(x):
            with torch.no_grad():
                return model.encode_image(x.to(DEVICE)).cpu().numpy()
        real_feats = extract(torch.from_numpy(real_images).to(DEVICE))
        gen_feats  = extract(torch.from_numpy(gen_images).to(DEVICE))
        # Wasserstein in feature space
        return float(wasserstein_distance(real_feats.flatten(), gen_feats.flatten()))
    else:
        raise ValueError(f"Unknown feature extractor: {feature_extractor}")

    real_t = torch.from_numpy(real_images).to(DEVICE)
    gen_t  = torch.from_numpy(gen_images).to(DEVICE)
    if real_t.shape[-1] != 299:
        real_t = F.interpolate(real_t, size=(299, 299), mode='bilinear', align_corners=False)
        gen_t  = F.interpolate(gen_t, size=(299, 299), mode='bilinear', align_corners=False)
    real_t = tform(real_t)
    gen_t  = tform(gen_t)

    with torch.no_grad():
        real_feats = model(real_t).cpu().numpy()
        gen_feats  = model(gen_t).cpu().numpy()

    return float(wasserstein_distance(real_feats.flatten(), gen_feats.flatten()))

# ─── Text Metrics ─────────────────────────────────────────────────────────
def compute_delta_n(real_texts: List[str], gen_texts: List[str],
                    n: int = 3) -> float:
    """
    Δ_n — n-gram vocabulary coverage gap (Assumption 8, Theorem 3).
    """
    from collections import Counter

    def get_ngrams(text, n):
        tokens = text.lower().split()
        return set(zip(*[tokens[i:] for i in range(n)])) if len(tokens) >= n else set()

    real_ngrams = set()
    for t in real_texts:
        real_ngrams |= get_ngrams(t, n)

    gen_ngrams = set()
    for t in gen_texts:
        gen_ngrams |= get_ngrams(t, n)

    if not real_ngrams:
        return 0.0
    missing = real_ngrams - gen_ngrams
    return len(missing) / len(real_ngrams)

def compute_d_psi(real_texts: List[str], gen_texts: List[str]) -> float:
    """
    d_ψ — Wasserstein distance in text embedding space (Theorem 3).
    Uses sentence-transformers for embedding.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)
    real_emb = model.encode(real_texts[:2000], show_progress_bar=False, convert_to_numpy=True)
    gen_emb  = model.encode(gen_texts[:2000], show_progress_bar=False, convert_to_numpy=True)

    # Sliced Wasserstein distance
    return float(wasserstein_distance(real_emb.flatten(), gen_emb.flatten()))

def compute_lambda_nli(gen_texts: List[str]) -> float:
    """
    Λ — fraction of logically inconsistent sentence pairs (Theorem 3).
    Uses NLI model (RoBERTa-large-MNLI).
    """
    from transformers import pipeline

    nli = pipeline("text-classification", model="roberta-large-mnli",
                   device=0 if DEVICE == "cuda" else -1)

    if len(gen_texts) < 2:
        return 0.0

    # Sample pairs
    n_pairs = min(500, len(gen_texts) // 2)
    import random
    pairs = [(gen_texts[i], gen_texts[i + 1])
             for i in random.sample(range(len(gen_texts) - 1), n_pairs)]

    contradictions = 0
    batch_size = 32
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        results = nli([f"{a} {b}" for a, b in batch], truncation=True)
        contradictions += sum(1 for r in results if r['label'] == 'CONTRADICTION')

    return contradictions / len(pairs) if pairs else 0.0

def compute_bertscore(real_texts: List[str], gen_texts: List[str]) -> float:
    """BERTScore F1 for text quality assessment."""
    # Patch: RobertaTokenizer missing build_inputs_with_special_tokens
    try:
        from transformers import RobertaTokenizer, RobertaTokenizerFast
        for _cls in [RobertaTokenizer, RobertaTokenizerFast]:
            if not hasattr(_cls, "build_inputs_with_special_tokens"):
                def _build(self, t0, t1=None):
                    b = getattr(self, "cls_token_id", None) or getattr(self, "bos_token_id", None)
                    e = getattr(self, "sep_token_id", None) or getattr(self, "eos_token_id", None)
                    l0 = list(t0)
                    if t1 is None:
                        return ([b] if b is not None else []) + l0 + ([e] if e is not None else [])
                    l1 = list(t1)
                    return ([b] if b is not None else []) + l0 + ([e] if e is not None else []) * 2 + l1 + ([e] if e is not None else [])
                _cls.build_inputs_with_special_tokens = _build
    except Exception:
        pass
    
    from bert_score import score
    P, R, F1 = score(gen_texts[:1000], real_texts[:1000], lang='en',
                     device=DEVICE, verbose=False)
    return float(F1.mean())

# ─── Time Series Metrics ──────────────────────────────────────────────────
def compute_acf_discrepancy(real_ts: np.ndarray, gen_ts: np.ndarray,
                            max_lag: int = 20) -> float:
    """
    d_ACF — Cumulative autocorrelation discrepancy (Assumption 10, Theorem 4).
    real_ts, gen_ts: (N, C, L) arrays.
    """
    from scipy.signal import correlate

    def acf(series, lag):
        """Autocorrelation at lag for 2D (N, L)."""
        if series.ndim == 3:
            series = series[:, 0, :]  # Take first channel
        n = series.shape[1]
        result = np.array([
            np.corrcoef(s[:n - lag], s[lag:])[0, 1] if n > lag else 0
            for s in series
        ])
        return np.nanmean(result)

    real_acfs = np.array([acf(real_ts, k) for k in range(1, max_lag + 1)])
    gen_acfs  = np.array([acf(gen_ts, k) for k in range(1, max_lag + 1)])

    return float(np.sum(np.abs(real_acfs - gen_acfs)))

def compute_spectral_discrepancy(real_ts: np.ndarray, gen_ts: np.ndarray,
                                 n_fft: int = 256) -> float:
    """
    d_spec — Spectral density discrepancy (Definition 7, Theorem 4).
    """
    def psd(series):
        if series.ndim == 3:
            series = series[:, 0, :]
        return np.mean([
            np.abs(np.fft.rfft(s, n=n_fft))[:n_fft // 2]
            for s in series
        ], axis=0)

    real_spec = psd(real_ts)
    gen_spec  = psd(gen_ts)
    return float(np.mean(np.abs(real_spec - gen_spec)))

# ─── Wasserstein Distance ─────────────────────────────────────────────────
def compute_sliced_wasserstein(X_real: np.ndarray, X_syn: np.ndarray,
                               n_projections: int = 100) -> float:
    """
    1-Wasserstein distance using sliced approximation.
    """
    d = X_real.shape[1]
    # Random projections
    proj = np.random.randn(n_projections, d)
    proj /= np.linalg.norm(proj, axis=1, keepdims=True)

    ws = []
    for p in proj:
        r = X_real @ p
        s = X_syn @ p
        ws.append(wasserstein_distance(r, s))
    return float(np.mean(ws))

# ═══════════════════════════════════════════════════════════════════════════
# Experiment Result Computation
# ═══════════════════════════════════════════════════════════════════════════

def compute_experiment_result(y_real_test: np.ndarray,
                              y_pred_real: np.ndarray,
                              y_pred_syn: np.ndarray,
                              n_classes: int,
                              modality: str,
                              gen_name: str,
                              cls_name: str,
                              dataset: str,
                              n_G: int) -> Dict:
    """
    Compute all evaluation metrics for a single (generator, classifier, dataset) run.
    Returns a dict matching the paper's Table 3 format.
    """
    # Real accuracy / error
    real_metrics = classification_metrics(y_real_test, y_pred_real, n_classes)
    real_acc = real_metrics["accuracy"]

    # Synthetic accuracy
    syn_metrics = classification_metrics(y_real_test, y_pred_syn, n_classes)
    syn_acc = syn_metrics["accuracy"]

    # MAE (percentage points)
    mae = abs(syn_acc - real_acc) * 100  # Convert to pp

    # Signed error
    signed = (syn_acc - real_acc) * 100

    return {
        "dataset": dataset,
        "modality": modality,
        "generator": gen_name,
        "classifier": cls_name,
        "n_G": n_G,
        "real_accuracy": round(real_acc * 100, 2),
        "syn_accuracy": round(syn_acc * 100, 2),
        "mae_pp": round(mae, 2),
        "signed_error_pp": round(signed, 2),
        "real_f1": round(real_metrics["macro_f1"], 4),
        "syn_f1": round(syn_metrics["macro_f1"], 4),
    }
