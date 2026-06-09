"""
=============================================================================
Central Configuration — ML Paper Experiments
=============================================================================
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --- Paths ----------------------------------------------------------------
# Auto-detect: config.py lives in source_code/lib/ → project root (new0602/)
BASE_DIR   = Path(__file__).resolve().parent.parent.parent  # lib → source_code → new0602
DATASETS   = BASE_DIR / "datasets0602"
RESULTS    = BASE_DIR / "experiments" / "results"
HF_CACHE   = BASE_DIR / "huggingface" / "hub"
PAPER_SRC  = BASE_DIR / "paper_revised_v7.md"

RESULTS.mkdir(parents=True, exist_ok=True)

# Force HuggingFace to use local cache (offline-friendly)
os.environ["HF_HOME"] = str(BASE_DIR / "huggingface")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE)
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# --- Random Seed ----------------------------------------------------------
SEED = 42

# --- Small-Scale Validation Config ----------------------------------------
SMALL_TABULAR_SAMPLES = 2000    # per dataset
SMALL_IMAGE_SAMPLES   = 2000    # CIFAR-10 subset
SMALL_TEXT_SAMPLES    = 500     # per dataset
SMALL_TS_SAMPLES      = None    # use full (ECG200 is small)
SMALL_GENERATOR_SAMPLES = 1000 # synthetic samples to generate
SMALL_EPOCHS          = 5      # training epochs

# --- Full-Scale Config (Cloud) --------------------------------------------
FULL_GENERATOR_SAMPLES = [500, 1000, 3000, 5000, 10000, 20000, 30000, 50000]  # n_G values
FULL_EPOCHS_IMAGE      = 200   # DDPM, LatentDiffusion, StyleGAN2 (paper: 200)
FULL_EPOCHS_TABULAR    = 300   # CTGAN, TVAE (paper: 300)
FULL_EPOCHS_GREAT      = 50    # GReaT (distilgpt2, paper: 50)
FULL_EPOCHS_TS         = 200   # TimeGAN, DiffTS, TimeVAE (paper: 200)
FULL_EPOCHS_TEXT_CLS   = 5     # transformer classifier fine-tuning

# --- Datasets Configuration -----------------------------------------------
@dataclass
class DatasetConfig:
    name: str
    modality: str          # tabular | image | text | time_series
    path: Path
    n_classes: int
    metric: str            # accuracy | f1 | mae (for regression)
    test_split_ratio: float = 0.2
    # Tabular-specific
    target_column: Optional[str] = None
    label_column_index: Optional[int] = None  # index of label in headerless files (0=first, -1=last)
    categorical_columns: List[str] = field(default_factory=list)
    # Image-specific
    image_size: Tuple[int, int] = (32, 32)
    channels: int = 3
    # Text-specific
    max_seq_length: int = 512
    text_columns: List[str] = field(default_factory=list)
    # Time series-specific
    ts_length: Optional[int] = None
    ts_channels: Optional[int] = None

DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    # --- Tabular -------------------------------------------------------
    "adult": DatasetConfig(
        name="adult", modality="tabular",
        path=DATASETS / "adult",
        n_classes=2, metric="accuracy",
        target_column="class",
        categorical_columns=["workclass", "education", "marital-status",
                             "occupation", "relationship", "race",
                             "sex", "native-country"],
    ),
    "covertype": DatasetConfig(
        name="covertype", modality="tabular",
        path=DATASETS / "covertype",
        n_classes=7, metric="accuracy",
        target_column="Cover_Type",
    ),
    "higgs": DatasetConfig(
        name="higgs", modality="tabular",
        path=DATASETS / "higgs",
        n_classes=2, metric="accuracy",
        target_column="label",
        label_column_index=0,  # label is first column in headerless CSV
    ),
    # --- Image ----------------------------------------------------------
    "cifar10": DatasetConfig(
        name="cifar10", modality="image",
        path=DATASETS / "cifar10",
        n_classes=10, metric="accuracy",
        image_size=(32, 32), channels=3,
    ),
    "tiny_imagenet": DatasetConfig(
        name="tiny_imagenet", modality="image",
        path=DATASETS / "tiny_imagenet",
        n_classes=200, metric="accuracy",
        image_size=(64, 64), channels=3,
    ),
    # --- Text -----------------------------------------------------------
    "ag_news": DatasetConfig(
        name="ag_news", modality="text",
        path=DATASETS / "ag_news",
        n_classes=4, metric="accuracy",
        max_seq_length=128,
        text_columns=["text"],
    ),
    "imdb": DatasetConfig(
        name="imdb", modality="text",
        path=DATASETS / "imdb",
        n_classes=2, metric="accuracy",
        max_seq_length=512,
        text_columns=["text"],
    ),
    "sst2": DatasetConfig(
        name="sst2", modality="text",
        path=DATASETS / "sst2",
        n_classes=2, metric="accuracy",
        max_seq_length=128,
        text_columns=["sentence"],
    ),
    # --- Time Series ----------------------------------------------------
    "ecg200": DatasetConfig(
        name="ecg200", modality="time_series",
        path=DATASETS / "ECG200",
        n_classes=2, metric="accuracy",
        ts_length=96, ts_channels=1,
    ),
    "forda": DatasetConfig(
        name="forda", modality="time_series",
        path=DATASETS / "FordA",
        n_classes=2, metric="accuracy",
        ts_length=500, ts_channels=1,
    ),
    "har": DatasetConfig(
        name="har", modality="time_series",
        path=DATASETS / "har" / "UCI HAR Dataset",
        n_classes=6, metric="accuracy",
        ts_length=128, ts_channels=9,
    ),
    # --- Medical Imaging (Domain-Specific, Table F4) --------------------
    "pathmnist": DatasetConfig(
        name="pathmnist", modality="image",
        path=DATASETS / "medmnist",
        n_classes=9, metric="accuracy",
        image_size=(28, 28), channels=3,
    ),
    # --- MNIST-784 (Tabular benchmark) ----------------------------------
    "mnist_784": DatasetConfig(
        name="mnist_784", modality="tabular",
        path=DATASETS / "mnist_784",
        n_classes=10, metric="accuracy",
        target_column="label",
        label_column_index=-1,
    ),
    # --- ETTh1 (Time Series, Table A1) ----------------------------------
    "etth1": DatasetConfig(
        name="etth1", modality="time_series",
        path=DATASETS / "ETTh1",
        n_classes=2, metric="accuracy",  # binarized: above/below median
        ts_length=96, ts_channels=7,
    ),
    # --- Weather (Time Series, Table 2) — Jena Climate 2009-2016 ---------
    "weather": DatasetConfig(
        name="weather", modality="time_series",
        path=DATASETS / "weather",
        n_classes=2, metric="accuracy",  # binarized: above/below median
        ts_length=96, ts_channels=14,
    ),
    # --- CelebA (Image, Table 2) ----------------------------------------
    "celeba": DatasetConfig(
        name="celeba", modality="image",
        path=DATASETS / "celeba",
        n_classes=2, metric="accuracy",
        image_size=(64, 64), channels=3,
    ),
    # --- ImageNet-100 (Image, §6.9) — 100-class subset, replaces ImageNet-1K
    "imagenet100": DatasetConfig(
        name="imagenet100", modality="image",
        path=DATASETS / "imagenet100",
        n_classes=100, metric="accuracy",
        image_size=(224, 224), channels=3,
    ),
    # --- ImageNet-1K (Image, §6.9) — requires manual download -----------
    "imagenet": DatasetConfig(
        name="imagenet", modality="image",
        path=DATASETS / "imagenet",
        n_classes=1000, metric="accuracy",
        image_size=(256, 256), channels=3,
    ),
}

# --- Generator Configurations (per modality) ------------------------------
GENERATORS = {
    "tabular": ["ctgan", "tvae", "great"],
    "image":   ["ddpm", "latent_diffusion", "stylegan2"],
    "text":    ["gpt2", "llama3_1b"],  # Mistral-7B removed for speed
    "time_series": ["timegan", "diffts", "timevae"],
}

# --- Dataset-Specific Classifiers (matching paper Table 2) ---------------->
DATASET_CLASSIFIERS: Dict[str, List[str]] = {
    # Tabular
    "adult":      ["xgboost", "mlp", "logreg"],
    "covertype":  ["xgboost", "mlp", "rf"],
    "higgs":      ["xgboost", "mlp", "logreg"],
    "mnist_784":  ["xgboost", "mlp", "logreg"],
    # Image
    "cifar10":       ["resnet18", "vit_tiny", "rbf_svm"],
    "tiny_imagenet": ["resnet18", "vit_tiny", "rbf_svm"],
    "celeba":        ["resnet18", "vit_tiny", "rbf_svm"],
    "pathmnist":     ["resnet18", "vit_tiny", "rbf_svm"],
    "imagenet100":   ["resnet18", "vit_tiny"],
    "imagenet":      ["resnet18", "vit_tiny"],
    # Text
    "ag_news": ["distilbert", "roberta_base", "cnn", "lstm"],
    "imdb":    ["distilbert", "roberta_base", "cnn", "lstm"],
    "sst2":    ["distilbert", "roberta_base", "cnn", "lstm"],
    # Time Series
    "ecg200":  ["lstm", "tcn", "rocket"],
    "forda":   ["lstm", "tcn", "rocket"],
    "har":     ["lstm", "tcn", "rocket"],
    "etth1":   ["lstm", "tcn", "rocket"],
    "weather": ["lstm", "tcn", "rocket"],
}

# --- Generator-Specific Epoch Budgets ------------------------------------>
GENERATOR_EPOCHS: Dict[str, int] = {
    "ctgan":  FULL_EPOCHS_TABULAR,
    "tvae":   FULL_EPOCHS_TABULAR,
    "great":  FULL_EPOCHS_GREAT,
    "ddpm":   FULL_EPOCHS_IMAGE,
    "latent_diffusion": FULL_EPOCHS_IMAGE,
    "stylegan2": FULL_EPOCHS_IMAGE,
    "timegan":  FULL_EPOCHS_TS,
    "diffts":   FULL_EPOCHS_TS,
    "timevae":  FULL_EPOCHS_TS,
}

# --- Subsampling Configuration (§5.1.1) ------------------------------------
# Stratified random subsampling for generator training on large datasets.
# Subset sizes chosen to balance: (1) estimation error << approximation error,
# (2) Hoeffding class-proportion bound < 0.1 for rarest class at δ=0.05.
# Key: dataset_name → n_train_subset (None = use full training set)

SUBSAMPLE_SIZES: Dict[str, Optional[int]] = {
    "adult":         None,       # 48K → full
    "covertype":     25_000,     # 465K → 25K
    "higgs":         50_000,     # 8.8M → 50K
    "mnist_784":     None,       # 70K → full
    "cifar10":       None,       # 50K → full
    "tiny_imagenet": 20_000,     # 99K → 20K
    "celeba":        None,       # skip or full
    "pathmnist":     None,       # 107K → full (or 30K if DDPM too slow)
    "imagenet100":   None,
    "imagenet":      None,
    "ag_news":       15_000,     # 120K → 15K
    "imdb":          10_000,     #  24K → 10K
    "sst2":          10_000,     #  67K → 10K
    "ecg200":        None,       # 200 → full
    "forda":         None,       # 4.9K → full
    "har":           None,       # 10K → full
    "etth1":         None,       # 17K → full
    "weather":       None,       # small → full
}

# Sensitivity ablation: per-modality representative datasets × subset sizes
# Used by §6.3 / Appendix E — generator training set size ablation
SUBSAMPLE_SENSITIVITY_SIZES: Dict[str, List[int]] = {
    "covertype":     [10_000, 25_000, 50_000, 100_000, 464_809],
    "cifar10":       [10_000, 25_000, 50_000],
    "ag_news":       [10_000, 15_000, 30_000, 120_000],
}

# Seed for subsampling (separate from main SEED for reproducibility)
SUBSAMPLE_SEED = 12345

# --- Classifier Configurations (per modality, fallback) -------------------
CLASSIFIERS = {
    "tabular": ["xgboost", "mlp", "logreg", "rf"],
    "image":   ["resnet18", "vit_tiny", "efficientnet_b0"],
    "text":    ["distilbert", "roberta_base", "cnn", "lstm"],
    "time_series": ["lstm", "tcn", "rocket"],
}

# --- LLM Generation Params ------------------------------------------------
LLM_GEN_PARAMS: Dict[str, dict] = {
    "gpt2": {
        "model_name": "gpt2",
        "max_new_tokens": 128,
        "num_beams": 1,
    },
    "llama3_1b": {
        "model_name": "meta-llama/Llama-3.2-1B",
        "max_new_tokens": 128,
        "num_beams": 1,
    },
    "mistral_7b": {
        "model_name": "mistralai/Mistral-7B-v0.1",
        "max_new_tokens": 128,
        "num_beams": 1,
    },
}

# --- LLM Temperature Sweep (Table 4) --------------------------------------
LLM_TEMPERATURE_SWEEP = [0.3, 0.7, 1.2]  # T values for text detail table

# --- DDPM Quality Variants (Table F2) -------------------------------------
DDPM_INFERENCE_STEPS = [250, 500, 1000]  # Number of denoising steps

# --- Overlap Analysis Configs (Table F5) ----------------------------------
OVERLAP_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]

# --- ACF Ablation (Table A1) ----------------------------------------------
ACF_K_VALUES = [10, 20, 50]  # Lag cutoffs for ACF sweep

# --- Computation Budget ---------------------------------------------------
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"  # automatic mixed precision
NUM_WORKERS = 0 if DEVICE == "cpu" else 4  # DataLoader workers

# --- Bound Computation ----------------------------------------------------
BOUND_CONFIDENCE = 0.05    # δ
BOUND_LIPSCHITZ  = 10.0    # ρ (initial estimate, will be tuned)
N_SLICED_WASSERSTEIN_PROJECTIONS = 100
ACF_MAX_LAG = 20
SPECTRAL_N_FFT = 256
NLI_MODEL = "roberta-large-mnli"  # for logical consistency Λ

# --- Paper Table Generation -----------------------------------------------
# Table numbering matches paper_revised_v4.md
TABLES_TO_GENERATE = [
    "table3",   # Main evaluation: MAE per dataset-generator-classifier
    "table4",   # Text evaluation detail
    "table5",   # Sample efficiency scaling
    "table5b",  # Bound calibrations
    "table6",   # Rank fidelity
    "table7",   # Error decomposition
    "table8",   # Comparison with alternative methods
    "table8b",  # FER conservatism
    "tableA1",  # ACF ablation
    "tableF1",  # Downstream task performance
    "tableF2",  # Overlap ablation
    "tableF3",  # Frontier LLM projections → replaced with real data
    "tableF4",  # Domain-specific projections → replaced with real data
    "tableF5",  # Data overlap circularity → replaced with real data
]

# --- FER Conditions (Section 6.2, Equations 4-6) --------------------------
FER_EPSILONS = [0.05, 0.10, 0.15, 0.20]
FER_DELTA     = 0.05

# --- Logging --------------------------------------------------------------
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(RESULTS / "experiments.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("ml_experiments")
