"""
=============================================================================
Tabular Experiments — Generators + Classifiers + Evaluation
=============================================================================
"""
import numpy as np
import pandas as pd
import gc
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

from .config import SEED, SMALL_EPOCHS, DEVICE, logger, DATASET_CONFIGS
from .data import load_dataset
from .metrics import compute_experiment_result, compute_sliced_wasserstein

# ═══════════════════════════════════════════════════════════════════════════
# Generator Wrappers
# ═══════════════════════════════════════════════════════════════════════════

class CTGANGenerator:
    """CTGAN: Conditional Tabular GAN for synthetic tabular data."""
    def __init__(self, epochs: int = SMALL_EPOCHS):
        self.epochs = epochs
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray, discrete_columns: List[str] = None):
        from sdv.single_table import CTGANSynthesizer
        from sdv.metadata import SingleTableMetadata
        import pandas as pd

        # Combine features and target
        df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
        df['label'] = y
        discrete = discrete_columns or []

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)
        self.model = CTGANSynthesizer(metadata, epochs=self.epochs, cuda=DEVICE == "cuda")
        self.model.fit(df)
        logger.info(f"[CTGAN] Trained with {self.epochs} epochs on {len(df)} samples")

    def generate(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        syn_df = self.model.sample(n)
        y_col = 'label'
        y = syn_df[y_col].values.astype(np.int64)
        X = syn_df.drop(columns=[y_col]).values.astype(np.float32)
        return X, y


class TVAEGenerator:
    """TVAE: Tabular Variational Autoencoder."""
    def __init__(self, epochs: int = SMALL_EPOCHS):
        self.epochs = epochs
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray, discrete_columns: List[str] = None):
        from sdv.single_table import TVAESynthesizer
        from sdv.metadata import SingleTableMetadata
        import pandas as pd

        df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
        df['label'] = y

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)
        self.model = TVAESynthesizer(metadata, epochs=self.epochs, cuda=DEVICE == "cuda")
        self.model.fit(df)
        logger.info(f"[TVAE] Trained with {self.epochs} epochs on {len(df)} samples")

    def generate(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        syn_df = self.model.sample(n)
        y = syn_df['label'].values.astype(np.int64)
        X = syn_df.drop(columns=['label']).values.astype(np.float32)
        return X, y


class GReaTGenerator:
    """GReaT: Language Models Are Realistic Tabular Data Generators."""
    def __init__(self, epochs: int = SMALL_EPOCHS):
        self.epochs = epochs
        self.model = None
        self.column_names = None

    def fit(self, X: np.ndarray, y: np.ndarray, discrete_columns: List[str] = None):
        try:
            from be_great import GReaT
        except ImportError:
            logger.warning("be_great not installed. Using fallback (CTGAN).")
            self._fallback = CTGANGenerator(epochs=self.epochs)
            self._fallback.fit(X, y)
            self.model = self._fallback
            return

        import pandas as pd
        self.column_names = [f"feat_{i}" for i in range(X.shape[1])] + ['label']
        data = np.column_stack([X, y])
        df = pd.DataFrame(data, columns=self.column_names)

        # GReaT uses LLM-based approach
        self.model = GReaT(
            llm='distilgpt2',  # Small model for feasibility
            epochs=min(self.epochs // 2, 20),
            batch_size=32,
        )
        self.model.fit(df)
        logger.info(f"[GReaT] Trained on {len(df)} samples")

    def generate(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if hasattr(self, '_fallback'):
            return self._fallback.generate(n)
        syn_df = self.model.sample(n)
        y = syn_df['label'].values.astype(np.int64)
        X_cols = [c for c in syn_df.columns if c != 'label']
        X = syn_df[X_cols].values.astype(np.float32)
        return X, y


# ═══════════════════════════════════════════════════════════════════════════
# Classifier Wrappers
# ═══════════════════════════════════════════════════════════════════════════

def train_xgboost(X_train, y_train) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        objective='multi:softmax' if len(np.unique(y_train)) > 2 else 'binary:logistic',
        random_state=SEED, use_label_encoder=False, eval_metric='mlogloss',
    )
    model.fit(X_train, y_train)
    return model

def train_mlp(X_train, y_train) -> MLPClassifier:
    n_classes = len(np.unique(y_train))
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation='relu',
        max_iter=100, random_state=SEED, early_stopping=True,
    )
    model.fit(X_train, y_train)
    return model

def train_logreg(X_train, y_train) -> LogisticRegression:
    model = LogisticRegression(
        max_iter=500, random_state=SEED, multi_class='multinomial',
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model

def train_rf(X_train, y_train) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model

CLASSIFIER_FACTORY = {
    "xgboost": train_xgboost,
    "mlp":     train_mlp,
    "logreg":  train_logreg,
    "rf":      train_rf,
}

GENERATOR_FACTORY = {
    "ctgan": CTGANGenerator,
    "tvae":  TVAEGenerator,
    "great": GReaTGenerator,
}

# ═══════════════════════════════════════════════════════════════════════════
# Main Experiment
# ═══════════════════════════════════════════════════════════════════════════

def _get_epochs(generator_name: str, small: bool) -> int:
    """Resolve training epochs for a generator."""
    from .config import GENERATOR_EPOCHS, SMALL_EPOCHS
    if small:
        return SMALL_EPOCHS
    return GENERATOR_EPOCHS.get(generator_name, SMALL_EPOCHS)


def _normalize_labels(y_tr, y_te, dataset):
    """Shift class labels to start at 0 if needed."""
    y_min = int(np.min(y_tr))
    if y_min > 0:
        shift = y_min
        logger.info(f"[LabelFix] {dataset}: shifting labels by -{shift} (min={y_min})")
        return y_tr - shift, y_te - shift
    return y_tr, y_te


def train_tabular_generator(dataset: str, generator_name: str,
                            X_tr: np.ndarray, y_tr: np.ndarray,
                            small: bool = False):
    """Train a single tabular generator. Returns the trained generator instance."""
    gen_cls = GENERATOR_FACTORY[generator_name]
    epochs = _get_epochs(generator_name, small)
    gen = gen_cls(epochs=epochs)
    logger.info(f"[Fit] {generator_name} on {dataset} ({X_tr.shape[0]} rows, {epochs} epochs)")
    gen.fit(X_tr, y_tr)
    return gen


def run_tabular_experiment(dataset: str, generator_name: str,
                           classifier_name: str, n_G: int,
                           small: bool = False,
                           X_tr: np.ndarray = None, y_tr: np.ndarray = None,
                           X_te: np.ndarray = None, y_te: np.ndarray = None,
                           gen: object = None) -> Dict:
    """
    Run a single tabular experiment (one generator × classifier × n_G).
    If `gen` is provided, uses the pre-trained generator (train-once-many pattern).
    Otherwise trains a new generator from scratch.

    Returns a dict with all metrics for paper tables.
    """
    cfg = DATASET_CONFIGS[dataset]

    # Load data if not provided
    if X_tr is None:
        X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)
        y_tr, y_te = _normalize_labels(y_tr, y_te, dataset)
    else:
        y_tr_c, y_te_c = y_tr, y_te

    # Train generator if not provided
    if gen is None:
        gen = train_tabular_generator(dataset, generator_name, X_tr, y_tr, small)

    # Generate synthetic data
    X_syn, y_syn = gen.generate(n_G)

    # Train classifier on REAL training data → evaluate on real test
    cls_fn = CLASSIFIER_FACTORY[classifier_name]
    cls_real = cls_fn(X_tr, y_tr)
    y_pred_real = cls_real.predict(X_te)

    # Train classifier on SYNTHETIC data → evaluate on real test
    cls_syn = cls_fn(X_syn, y_syn)
    y_pred_syn = cls_syn.predict(X_te)

    # Compute metrics
    result = compute_experiment_result(
        y_te, y_pred_real, y_pred_syn,
        cfg.n_classes, "tabular", generator_name, classifier_name, dataset, n_G
    )

    del cls_real, cls_syn
    gc.collect()

    # Additional modality metrics
    W1 = compute_sliced_wasserstein(X_tr.reshape(X_tr.shape[0], -1),
                                    X_syn.reshape(X_syn.shape[0], -1))
    result["w1_distance"] = round(W1, 4)

    logger.info(f"[Tabular] {dataset}/{generator_name}/{classifier_name} "
                f"nG={n_G}: MAE={result['mae_pp']}pp, W1={W1:.4f}")

    return result


def run_tabular_batch(dataset: str, generator_name: str,
                      classifier_names: List[str], n_G_values: List[int],
                      small: bool = False) -> List[Dict]:
    """
    Train the tabular generator ONCE, then evaluate at all (classifier × n_G) combos.
    This is the primary entry point for full-scale experiments (§5.1.1).
    """
    X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)
    y_tr, y_te = _normalize_labels(y_tr, y_te, dataset)

    # Train generator once
    gen = train_tabular_generator(dataset, generator_name, X_tr, y_tr, small)

    results = []
    for cls_name in classifier_names:
        for n_G in n_G_values:
            try:
                r = run_tabular_experiment(
                    dataset, generator_name, cls_name, n_G,
                    X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, gen=gen
                )
                results.append(r)
            except Exception as e:
                logger.error(f"[Tabular] FAILED {dataset}/{generator_name}/{cls_name}/nG={n_G}: {e}")

    del gen
    gc.collect()
    return results


def run_tabular_subsample_sensitivity(dataset: str, generator_name: str,
                                      classifier_name: str,
                                      subset_sizes: List[int],
                                      n_G: int = 10_000,
                                      small: bool = False) -> List[Dict]:
    """
    Subsampling sensitivity ablation (§6.3, Appendix E).
    Trains generator at multiple subset sizes and compares MAE.
    Each size uses the SAME test set for fair comparison.
    """
    # Load full data first, get the test set
    cfg = DATASET_CONFIGS[dataset]
    from .config import SUBSAMPLE_SEED

    X_tr_full, y_tr_full, X_te, y_te, meta = load_dataset(dataset, small=small, subsample_size=None)
    y_tr_full, y_te = _normalize_labels(y_tr_full, y_te, dataset)

    results = []
    rng = np.random.RandomState(SUBSAMPLE_SEED)

    for n_train in subset_sizes:
        if n_train >= len(y_tr_full):
            X_tr, y_tr = X_tr_full, y_tr_full
            label = "full"
        else:
            from .data import stratified_subsample
            X_tr, y_tr = stratified_subsample(X_tr_full, y_tr_full, n_train, seed=SUBSAMPLE_SEED)
            label = str(n_train)

        gen = train_tabular_generator(dataset, generator_name, X_tr, y_tr, small)

        # Evaluate at n_G
        r = run_tabular_experiment(
            dataset, generator_name, classifier_name, n_G,
            X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, gen=gen
        )
        r["subsample_size"] = label
        r["n_train"] = min(n_train, len(y_tr_full))
        results.append(r)

        del gen
        gc.collect()
        logger.info(f"[Sensitivity] {dataset}/{generator_name} n_train={label}: MAE={r['mae_pp']}pp")

    return results


def run_tabular_all(datasets: List[str] = None, n_G_values: List[int] = None,
                    small: bool = False) -> List[Dict]:
    """Run all tabular experiments using train-once-sample-many pattern."""
    from .config import GENERATORS, DATASET_CLASSIFIERS, FULL_GENERATOR_SAMPLES

    if datasets is None: datasets = ["adult", "covertype", "higgs"]
    if n_G_values is None: n_G_values = [1000] if small else FULL_GENERATOR_SAMPLES

    results = []
    for dataset in datasets:
        classifiers = DATASET_CLASSIFIERS.get(dataset, ["xgboost", "mlp", "logreg"])
        for gen_name in GENERATORS["tabular"]:
            try:
                batch_results = run_tabular_batch(dataset, gen_name, classifiers, n_G_values, small)
                results.extend(batch_results)
            except Exception as e:
                logger.error(f"[Tabular] FAILED batch {dataset}/{gen_name}: {e}")

    return results
