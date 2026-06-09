"""
=============================================================================
Text Experiments — Generators (LLMs) + Classifiers + Evaluation
=============================================================================
"""
import os
import ssl

# ── SSL bypass for corporate firewalls ──
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["HF_HUB_ENABLE_FILE_TRANSFER"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # Force local cache, no network
os.environ.pop("CURL_CA_BUNDLE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          AutoModelForCausalLM, pipeline, set_seed,
                          BitsAndBytesConfig)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings("ignore")

from .config import SEED, SMALL_EPOCHS, DEVICE, logger, DATASET_CONFIGS, LLM_GEN_PARAMS
from .data import load_dataset
from .metrics import (compute_experiment_result, compute_delta_n,
                      compute_d_psi, compute_lambda_nli, compute_bertscore)

# Check bitsandbytes for 4-bit quantization
try:
    import bitsandbytes as bnb  # noqa: F401
    HAS_BNB = True
except ImportError:
    HAS_BNB = False
    logger.warning("bitsandbytes not installed — Mistral-7B will use float16")

set_seed(SEED)

# ═══════════════════════════════════════════════════════════════════════════
# Text Dataset for PyTorch
# ═══════════════════════════════════════════════════════════════════════════

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])[:2000]
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ═══════════════════════════════════════════════════════════════════════════
# LLM-based Text Generator
# ═══════════════════════════════════════════════════════════════════════════


def _resolve_model_path(model_name: str, model_key: str) -> str:
    """Try HF hub name first; if request fails, use local path (offline env)."""
    import os as _os
    from pathlib import Path as _Path

    # If user explicitly set a local path override, use it
    env_key = f"LOCAL_{model_key.upper()}_PATH"
    env_path = _os.environ.get(env_key)
    if env_path and _os.path.isdir(env_path):
        return env_path

    # If online, return HF hub name so transformers downloads normally
    try:
        import requests
        requests.head("https://huggingface.co", timeout=2)
        return model_name
    except Exception:
        pass

    # Offline: use bundled local model
    # text.py is at <root>/source_code/lib/text.py, gpt2 is at <root>/huggingface/gpt2/
    _local_root = _Path(__file__).resolve().parent.parent.parent / "huggingface"
    local = str(_local_root / model_key)
    if _os.path.isdir(local):
        logger.info(f"[LLM-Gen] Using local model: {local}")
        return local

    return model_name  # Last resort


def _resolve_hf_cache_path(model_name: str):
    """Resolve a HF model name to a local cache snapshot path.
    
    e.g. "distilbert-base-uncased" → "huggingface/hub/models--distilbert-base-uncased/snapshots/<hash>"
    Returns the original model_name if not found in local cache.
    """
    import os as _os
    from pathlib import Path as _Path
    # Resolve relative to project root (text.py is at source_code/lib/text.py)
    _hub = _Path(__file__).resolve().parent.parent.parent / "huggingface" / "hub"
    # HuggingFace cache naming: replace / with --
    _cache_name = "models--" + model_name.replace("/", "--")
    _cache_dir = _hub / _cache_name / "snapshots"
    if _cache_dir.is_dir():
        for snap in _cache_dir.iterdir():
            if snap.is_dir():
                # Verify it has a config.json (valid snapshot)
                if (snap / "config.json").exists():
                    logger.info(f"[Resolve] {model_name} → {snap}")
                    return str(snap)
    return model_name


class LLMTextGenerator:
    """
    Generate synthetic text using LLMs with class-conditional prompting.
    Uses GPT-2, Llama, or Mistral for generation.
    
    For large models (Mistral-7B, Llama-3.2-1B), uses 4-bit quantization (bitsandbytes)
    to fit within RTX 5090D 32GB VRAM.
    """
    def __init__(self, model_key: str = "gpt2", temperature: float = 0.7):
        self.model_key = model_key
        self.temperature = temperature
        params = LLM_GEN_PARAMS.get(model_key, LLM_GEN_PARAMS["gpt2"])
        model_name = params["model_name"]
        self.max_new_tokens = params["max_new_tokens"]

        # Resolve model path: try HF hub first, fall back to local if offline
        resolved_name = _resolve_model_path(model_name, model_key)
        # Mistral's fast tokenizer may be incompatible with older tokenizer.json;
        # use slow (sentencepiece) tokenizer as fallback
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(resolved_name)
        except (ValueError, OSError):
            from transformers import AutoTokenizer as _AT
            self.tokenizer = _AT.from_pretrained(resolved_name, use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = 'left'

        # Determine quantization strategy
        use_4bit = model_key in ("llama3_1b", "mistral_7b") and DEVICE == "cuda" and HAS_BNB
        use_fp16 = model_key == "gpt2" or not use_4bit

        if use_4bit:
            logger.info(f"[LLM-Gen] Loading {resolved_name} with 4-bit quantization")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                resolved_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            dtype = torch.float16 if use_fp16 and DEVICE == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                resolved_name,
                torch_dtype=dtype,
                device_map="auto" if DEVICE == "cuda" else None,
                trust_remote_code=True,
            )
            if DEVICE != "cuda":
                self.model = self.model.to(DEVICE)
        self.model.eval()

        logger.info(f"[LLM-Gen] Loaded {resolved_name} (4bit={use_4bit})")

    def generate_batch(self, prompts: List[str],
                       batch_size: int = 8) -> List[str]:
        """Generate text conditioned on prompts."""
        results = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            inputs = self.tokenizer(batch, return_tensors='pt', padding=True,
                                    truncation=True, max_length=64)
            if DEVICE == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            for j, out in enumerate(outputs):
                gen_text = self.tokenizer.decode(
                    out[inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                results.append(gen_text)
        return results

    def generate_labeled(self, texts: List[str], labels: np.ndarray,
                         n: int, dataset_name: str) -> Tuple[List[str], np.ndarray]:
        """
        Generate n synthetic text samples with labels, using class-conditional prompting.
        """
        # Build class-conditional prompts
        unique_labels = np.unique(labels)
        n_per_class = max(1, n // len(unique_labels))

        prompt_templates = {
            "ag_news": [
                "News article about {class_name}: ",
                "Breaking news: ",
                "Latest report: ",
            ],
            "imdb": [
                "Movie review: ",
                "Film review: ",
                "Review: ",
            ],
            "sst2": [
                "Movie review: ",
                "Film sentiment: ",
                "Review: ",
            ],
        }
        templates = prompt_templates.get(dataset_name, ["Text: "])

        gen_texts, gen_labels = [], []
        for label in unique_labels:
            # Sample real texts of this class as few-shot prompts
            class_texts = [str(t) for t, l in zip(texts, labels) if l == label]
            if not class_texts:
                class_texts = [str(t) for t in texts[:10]]

            # Build prompts by prepending a short prefix
            prefix = f"Class {label}: " if dataset_name not in prompt_templates else ""
            prompts = []
            for _ in range(n_per_class):
                template = np.random.choice(templates)
                example = np.random.choice(class_texts)[:50]
                prompts.append(f"{prefix}{template}{example[:30]}...")

            generated = self.generate_batch(prompts)
            gen_texts.extend(generated)
            gen_labels.extend([label] * len(generated))

        # Trim to exactly n
        gen_texts = gen_texts[:n]
        gen_labels = np.array(gen_labels[:n], dtype=np.int64)
        return gen_texts, gen_labels


# ═══════════════════════════════════════════════════════════════════════════
# Transformer Classifier
# ═══════════════════════════════════════════════════════════════════════════

def train_transformer_classifier(texts, labels, model_name: str,
                                 n_classes: int, epochs: int = SMALL_EPOCHS,
                                 batch_size: int = 16):
    """Fine-tune a transformer model for text classification."""
    local_path = _resolve_hf_cache_path(model_name)
    tokenizer = AutoTokenizer.from_pretrained(local_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        local_path, num_labels=n_classes)
    model.to(DEVICE)

    dataset = TextDataset(texts, labels, tokenizer,
                          max_length=DATASET_CONFIGS.get("imdb",
                          DATASET_CONFIGS["ag_news"]).max_seq_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()

    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            inputs = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**inputs)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % max(1, epochs // 5) == 0:
            logger.debug(f"[Classifier] Epoch {epoch}/{epochs} loss={total_loss/len(loader):.4f}")

    model.eval()
    return model, tokenizer

def predict_transformer(model, tokenizer, texts, batch_size=32):
    """Predict labels using a fine-tuned transformer."""
    ds = TextDataset(texts, np.zeros(len(texts), dtype=np.int64),
                     tokenizer, max_length=128)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    predictions = []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(DEVICE) for k, v in batch.items()
                      if k not in ('label', 'labels')}
            outputs = model(**inputs)
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            predictions.extend(preds)
    return np.array(predictions)


def train_lstm_cnn_classifier(texts, labels, n_classes: int, max_features=10000):
    """Simple LSTM/CNN classifier using TF-IDF features + sklearn MLP."""
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english',
                                 ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts).toarray()
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128), max_iter=50,
        random_state=SEED, early_stopping=True,
    )
    model.fit(X, labels)
    return model, vectorizer

def predict_lstm_cnn(model, vectorizer, texts):
    X = vectorizer.transform(texts).toarray()
    return model.predict(X)


# ═══════════════════════════════════════════════════════════════════════════
# Text Classifier Registry
# ═══════════════════════════════════════════════════════════════════════════

TEXT_CLS_MODEL_NAMES = {
    "distilbert": "distilbert-base-uncased",
    "roberta_base": "roberta-base",
}

def create_text_classifier(cls_name: str, n_classes: int):
    """Create a text classifier based on the paper's naming conventions."""
    if cls_name in ["distilbert", "roberta_base"]:
        model_name = TEXT_CLS_MODEL_NAMES[cls_name]
        local_path = _resolve_hf_cache_path(model_name)
        tokenizer = AutoTokenizer.from_pretrained(local_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            local_path, num_labels=n_classes)
        model.to(DEVICE)
        return model, tokenizer
    elif cls_name == "lstm_cnn":
        # Using sklearn MLP + TF-IDF as a lightweight substitute
        return None, None  # Will be initialized in train function
    else:
        raise ValueError(f"Unknown text classifier: {cls_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main Text Experiment
# ═══════════════════════════════════════════════════════════════════════════

def run_text_experiment(dataset: str, generator_name: str,
                        classifier_name: str, n_G: int,
                        temperature: float = 0.7,
                        small: bool = False,
                        X_tr = None, y_tr = None, X_te = None, y_te = None,
                        gen = None,
                        texts_syn_pool = None, labels_syn_pool = None) -> Dict:
    """
    Run a full text experiment with LLM-based generation.
    
    If `gen` and `texts_syn_pool` are provided (train-once-many pattern),
    the generator is reused and synthetic texts are subsampled from a pre-generated pool.
    """
    cfg = DATASET_CONFIGS[dataset]
    epochs = 1 if small else 3  # transformer fine-tuning epochs

    if X_tr is None:
        X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)
    else:
        X_tr = np.array(X_tr) if isinstance(X_tr, list) else X_tr
        y_tr = np.array(y_tr) if isinstance(y_tr, list) else y_tr
        X_te = np.array(X_te) if isinstance(X_te, list) else X_te
        y_te = np.array(y_te) if isinstance(y_te, list) else y_te

    # 1) Generate synthetic text (use pool if provided, otherwise generate fresh)
    if texts_syn_pool is not None and len(texts_syn_pool) >= n_G:
        idx = np.random.choice(len(texts_syn_pool), n_G, replace=False)
        texts_syn = [texts_syn_pool[i] for i in idx]
        labels_syn = [labels_syn_pool[i] for i in idx]
    elif gen is not None:
        texts_syn, labels_syn = gen.generate_labeled(
            X_tr.tolist(), y_tr, n_G, dataset)
    else:
        gen = LLMTextGenerator(model_key=generator_name, temperature=temperature)
        texts_syn, labels_syn = gen.generate_labeled(
            X_tr.tolist(), y_tr, n_G, dataset)

    # 2) Train classifier on real data
    if classifier_name in ["distilbert", "roberta_base"]:
        cls_model, cls_tokenizer = train_transformer_classifier(
            X_tr.tolist(), y_tr,
            TEXT_CLS_MODEL_NAMES[classifier_name],
            cfg.n_classes, epochs=epochs,
        )
        y_pred_real = predict_transformer(cls_model, cls_tokenizer, X_te.tolist())
    elif classifier_name == "lstm_cnn":
        cls_model, vectorizer = train_lstm_cnn_classifier(
            X_tr.tolist(), y_tr, cfg.n_classes)
        y_pred_real = predict_lstm_cnn(cls_model, vectorizer, X_te.tolist())
    else:
        raise ValueError(f"Unknown classifier: {classifier_name}")

    # 3) Train classifier on synthetic data → evaluate on real test
    if classifier_name in ["distilbert", "roberta_base"]:
        cls_syn_model, cls_syn_tokenizer = train_transformer_classifier(
            texts_syn, labels_syn,
            TEXT_CLS_MODEL_NAMES[classifier_name],
            cfg.n_classes, epochs=epochs,
        )
        y_pred_syn = predict_transformer(
            cls_syn_model, cls_syn_tokenizer, X_te.tolist())
    else:
        cls_syn_model, syn_vectorizer = train_lstm_cnn_classifier(
            texts_syn, labels_syn, cfg.n_classes)
        y_pred_syn = predict_lstm_cnn(cls_syn_model, syn_vectorizer, X_te.tolist())

    # 4) Compute standard metrics
    result = compute_experiment_result(
        y_te, y_pred_real, y_pred_syn,
        cfg.n_classes, "text", generator_name, classifier_name, dataset, n_G
    )

    # 5) Modality-specific metrics
    logger.info(f"[Debug] n_syn={len(texts_syn)}, n_real={len(X_tr.tolist())}, "
                f"syn_type={type(texts_syn)}, real_type={type(X_tr)}")
    try:
        result["delta_n"] = round(
            compute_delta_n(X_tr.tolist(), texts_syn), 4)
    except Exception as e:
        logger.error(f"[Text] delta_n FAILED: {e}")
        result["delta_n"] = float('nan')
    try:
        result["d_psi"] = round(
            compute_d_psi(X_tr.tolist(), texts_syn), 4)
    except Exception as e:
        logger.error(f"[Text] d_psi FAILED: {e}")
        result["d_psi"] = float('nan')
    try:
        result["lambda_nli"] = round(
            compute_lambda_nli(texts_syn), 4)
    except Exception as e:
        logger.error(f"[Text] lambda_nli FAILED: {e}")
        result["lambda_nli"] = float('nan')
    try:
        min_len = min(len(texts_syn), len(X_tr.tolist()))
        logger.info(f"[Debug] bertscore: n_cand={min_len}, n_ref={min_len} (syn={len(texts_syn)}, real={len(X_tr.tolist())})")
        result["bertscore"] = round(
            compute_bertscore(X_tr.tolist()[:min_len], texts_syn[:min_len]), 4)
    except Exception as e:
        logger.error(f"[Text] bertscore FAILED: {e}")
        result["bertscore"] = float('nan')
    result["temperature"] = temperature

    logger.info(f"[Text] {dataset}/{generator_name}/{classifier_name} "
                f"nG={n_G}: MAE={result['mae_pp']}pp, Δn={result['delta_n']}, "
                f"dψ={result['d_psi']}, Λ={result['lambda_nli']}")

    return result


def run_text_batch(dataset: str, generator_name: str,
                   classifier_names: List[str], n_G_values: List[int],
                   temperature: float = 0.7,
                   small: bool = False) -> List[Dict]:
    """
    Text batch: load LLM once, generate max_n_G synthetic texts once,
    then subsample for smaller n_G values.
    """
    X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)

    # Initialize LLM once
    gen = LLMTextGenerator(model_key=generator_name, temperature=temperature)

    # Generate maximum n_G samples once, then subsample
    max_n_G = max(n_G_values)
    logger.info(f"[Text] Generating {max_n_G} samples with {generator_name} on {dataset}")
    texts_syn_pool, labels_syn_pool = gen.generate_labeled(
        X_tr.tolist(), y_tr, max_n_G, dataset)

    results = []
    for cls_name in classifier_names:
        for n_G in n_G_values:
            try:
                r = run_text_experiment(
                    dataset, generator_name, cls_name, n_G,
                    temperature=temperature,
                    X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te,
                    texts_syn_pool=texts_syn_pool, labels_syn_pool=labels_syn_pool
                )
                results.append(r)
            except Exception as e:
                logger.error(f"[Text] FAILED {dataset}/{generator_name}/{cls_name}/nG={n_G}: {e}")

    return results


def run_text_all(datasets: List[str] = None, n_G_values: List[int] = None,
                 small: bool = False) -> List[Dict]:
    """Run all text experiments using generate-once-subsample-many pattern."""
    from .config import GENERATORS

    if datasets is None: datasets = ["ag_news", "imdb", "sst2"]
    if n_G_values is None: n_G_values = [1000] if small else [500, 1000, 3000, 5000, 10000]

    results = []
    for dataset in datasets:
        classifiers = ["distilbert", "roberta_base", "lstm_cnn"]  # paper Table 2
        for gen_name in GENERATORS["text"]:
            if small and gen_name in ["llama3_1b", "mistral_7b"]:
                continue
            try:
                batch_results = run_text_batch(dataset, gen_name, classifiers, n_G_values,
                                               small=small)
                results.extend(batch_results)
            except Exception as e:
                logger.error(f"[Text] FAILED batch {dataset}/{gen_name}: {e}")

    return results
