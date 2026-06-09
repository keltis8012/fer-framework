"""
=============================================================================
Unified Data Loading — All Modalities
=============================================================================
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import DATASET_CONFIGS, SEED, SMALL_TABULAR_SAMPLES, \
    SMALL_IMAGE_SAMPLES, SMALL_TEXT_SAMPLES, SMALL_TS_SAMPLES, logger, \
    SUBSAMPLE_SIZES, SUBSAMPLE_SEED

# ===========================================================================
# Stratified Subsampling (§5.1.1)
# ===========================================================================

def stratified_subsample(X: np.ndarray, y: np.ndarray, n_target: int,
                         seed: int = SUBSAMPLE_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stratified random subsampling without replacement.
    Per-class allocation proportional to population proportions, floor=2.
    Returns (X_sub, y_sub).
    """
    rng = np.random.RandomState(seed)
    n_total = len(y)
    if n_total <= n_target:
        return X, y

    labels, counts = np.unique(y, return_counts=True)
    K = len(labels)

    # Proportional allocation: n_k = max(2, ceil(n_target * p_k))
    n_per_class = []
    for k in range(K):
        p_k = counts[k] / n_total
        n_k = max(2, int(np.ceil(n_target * p_k)))
        n_per_class.append(min(n_k, counts[k]))  # can't exceed available

    # Adjust to match target as closely as possible
    total_alloc = sum(n_per_class)
    if total_alloc != n_target:
        # Redistribute remainder to largest classes
        diff = n_target - total_alloc
        sorted_idx = np.argsort(n_per_class)[::-1]
        for idx in sorted_idx:
            if diff == 0:
                break
            available = counts[idx] - n_per_class[idx]
            add = min(diff, available)
            n_per_class[idx] += add
            diff -= add

    indices = []
    for k, n_k in enumerate(n_per_class):
        class_idx = np.where(y == labels[k])[0]
        chosen = rng.choice(class_idx, size=n_k, replace=False)
        indices.extend(chosen.tolist())

    indices = np.array(indices)
    rng.shuffle(indices)

    logger.info(
        f"[Subsample] {n_total:,} → {len(indices):,} samples "
        f"({len(indices)/n_total*100:.1f}%), "
        f"classes: {dict(zip(labels, n_per_class))}"
    )
    return X[indices], y[indices]


# ===========================================================================
# Generic Interface
# ===========================================================================

def load_dataset(name: str, small: bool = False,
                 subsample_size: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Returns: (X_train, y_train, X_test, y_test, metadata)

    Parameters:
        name: Dataset name (key in DATASET_CONFIGS)
        small: Use small-scale validation subset
        subsample_size: If provided, apply stratified subsampling to training
                        set after train/test split (for generator training only).
                        Set to None to use full training set, or pass an explicit
                        integer to override config defaults.
    """
    cfg = DATASET_CONFIGS[name]
    loader = _LOADERS.get(cfg.modality)
    if loader is None:
        raise ValueError(f"Unknown modality: {cfg.modality}")

    X_tr, y_tr, X_te, y_te, meta = loader(cfg, small)

    # Resolve subsample size: explicit arg > config default > None
    if subsample_size is None and name in SUBSAMPLE_SIZES:
        subsample_size = SUBSAMPLE_SIZES.get(name)

    if subsample_size is not None and subsample_size < len(y_tr):
        X_tr, y_tr = stratified_subsample(X_tr, y_tr, subsample_size)

    return X_tr, y_tr, X_te, y_te, meta

# ===========================================================================
# Tabular
# ===========================================================================

def _load_tabular(cfg, small: bool):
    """Load tabular dataset from CSV or ZIP."""
    import zipfile, io, gzip

    csv_files = list(cfg.path.glob("*.csv"))
    gz_files  = list(cfg.path.glob("*.csv.gz")) + list(cfg.path.glob("*.gz"))
    zip_files = list(cfg.path.glob("*.zip"))

    if csv_files:
        df = pd.read_csv(csv_files[0])
    elif gz_files and gz_files[0].suffix in ('.gz',):
        # Standalone .csv.gz (e.g. HIGGS) — use nrows to avoid reading 11M rows in small mode
        with gzip.open(gz_files[0], 'rt') as gz:
            first_line = gz.readline()
            gz.seek(0)
            has_header = not first_line.split(',')[0].strip().replace('.','').replace('-','').isdigit()
            # Also check for scientific notation (e.g. "1.000e+00" in HIGGS)
            if has_header:
                try:
                    float(first_line.split(',')[0].strip())
                    has_header = False  # First value is numeric → no header
                except ValueError:
                    pass
            nrows = None
            if small and SMALL_TABULAR_SAMPLES:
                # Read enough rows for stratified subsampling (5x target)
                nrows = SMALL_TABULAR_SAMPLES * 5
            df = pd.read_csv(gz, header='infer' if has_header else None, nrows=nrows)
            if not has_header:
                n_cols = len(df.columns)
                if cfg.label_column_index is not None:
                    # Label at specific index
                    feat_names = []
                    for i in range(n_cols):
                        if i == cfg.label_column_index:
                            feat_names.append(cfg.target_column)
                        else:
                            feat_names.append(f'feat_{i if i < cfg.label_column_index else i-1}')
                    df.columns = feat_names
                else:
                    # Default: label is last column
                    df.columns = [f'feat_{i}' for i in range(n_cols-1)] + [cfg.target_column]
    elif zip_files:
        with zipfile.ZipFile(zip_files[0]) as zf:
            namelist = zf.namelist()
            csv_name = [n for n in namelist if n.endswith('.csv')]
            gz_name  = [n for n in namelist if n.endswith('.gz')]
            if csv_name:
                df = pd.read_csv(zf.open(csv_name[0]))
            elif gz_name:
                # e.g. covertype: covtype.data.gz inside the zip
                content = gzip.decompress(zf.read(gz_name[0]))
                # covertype has no header, 55 columns (54 features + target)
                df = pd.read_csv(io.BytesIO(content), header=None)
                # Name columns+target
                df.columns = [f'feat_{i}' for i in range(len(df.columns)-1)] + [cfg.target_column]
            else:
                raise ValueError(f"Zip contains no CSV/GZ: {namelist[:5]}")
    else:
        raise FileNotFoundError(f"No CSV/ZIP found in {cfg.path}")

    logger.info(f"[Tabular] {cfg.name}: loaded {len(df)} rows, {len(df.columns)} cols")

    # Separate features and target
    y = df[cfg.target_column].values.copy()
    X = df.drop(columns=[cfg.target_column])

    # Encode categorical columns
    for col in cfg.categorical_columns:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    # Encode target if needed
    if y.dtype == object:
        y = LabelEncoder().fit_transform(y)

    # Ensure numeric
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
    y = y.astype(np.int64)

    # Small mode: subsample
    if small and SMALL_TABULAR_SAMPLES and len(X) > SMALL_TABULAR_SAMPLES:
        rng = np.random.RandomState(SEED)
        idx = rng.choice(len(X), SMALL_TABULAR_SAMPLES, replace=False)
        X, y = X[idx], y[idx]

    # Split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_split_ratio,
        stratify=y if cfg.n_classes > 1 and min(np.bincount(y)) >= 2 else None,
        random_state=SEED
    )

    # Scale
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)

    meta = {"scaler": scaler, "feature_names": list(df.drop(columns=[cfg.target_column]).columns),
            "n_features": X_tr.shape[1], "modality": cfg.modality,
            "n_classes": cfg.n_classes}
    return X_tr, y_tr, X_te, y_te, meta

# ===========================================================================
# Image
# ===========================================================================

def _load_image(cfg, small: bool):
    """Load image dataset. Supports .gz (CIFAR-10), folder (Tiny ImageNet), .npz."""
    import pickle, gzip
    from torchvision import transforms
    from PIL import Image
    import torch

    path = cfg.path
    X_list, y_list = [], []

    # CIFAR-10 (.tar.gz)
    tar_files = list(path.glob("*.tar.gz"))
    if tar_files and not X_list:
        import tarfile, io, gzip
        try:
            # Use streaming read to handle potentially truncated files
            with gzip.open(tar_files[0], 'rb') as gz:
                with tarfile.open(fileobj=gz, mode='r|*') as tar:
                    for member in tar:
                        if member.name.endswith('data_batch_1') or \
                           member.name.endswith('data_batch_2') or \
                           member.name.endswith('data_batch_3') or \
                           member.name.endswith('data_batch_4') or \
                           member.name.endswith('data_batch_5'):
                            fobj = tar.extractfile(member)
                            if fobj:
                                batch = pickle.load(fobj, encoding='bytes')
                                X_list.append(batch[b'data'] if b'data' in batch else
                                              batch['data'])
                                y_list.append(batch[b'labels'] if b'labels' in batch else
                                              batch['labels'])
                        elif member.name.endswith('test_batch'):
                            fobj = tar.extractfile(member)
                            if fobj:
                                batch = pickle.load(fobj, encoding='bytes')
                                X_list.append(batch[b'data'] if b'data' in batch else
                                              batch['data'])
                                y_list.append(batch[b'labels'] if b'labels' in batch else
                                              batch['labels'])
        except (EOFError, tarfile.ReadError, OSError) as e:
            logger.warning(f"[Image] Tar.gz read error (may be truncated): {e}")
            if not X_list:
                raise FileNotFoundError(
                    f"No valid batches found in {tar_files[0]}. "
                    f"File may be corrupt (139MB vs expected ~170MB). "
                    f"Re-download from https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
                )

    # Tiny ImageNet (folder structure)
    jpeg_files = list(path.rglob("*.JPEG")) + list(path.rglob("*.jpg")) + list(path.rglob("*.png"))
    if jpeg_files and not X_list:
        transform = transforms.Compose([
            transforms.Resize(cfg.image_size),
            transforms.ToTensor(),
        ])
        # Load from class-subfolder or val/annotations
        class_dirs = [d for d in path.rglob("train/*") if d.is_dir()]
        if not class_dirs:
            class_dirs = [d for d in path.rglob("*/") if any(
                f.suffix.lower() in ('.jpeg','.jpg','.png') for f in d.iterdir()
            )]

        class_to_idx = {d.name: i for i, d in enumerate(sorted(class_dirs))}
        for cls_dir in class_dirs:
            cls_idx = class_to_idx[cls_dir.name]
            # Images may be directly in cls_dir or in an "images" subdir (Tiny ImageNet)
            img_subdir = cls_dir / "images"
            search_dir = img_subdir if img_subdir.exists() else cls_dir
            imgs = list(search_dir.iterdir())
            imgs = [f for f in imgs if f.suffix.lower() in ('.jpeg','.jpg','.png')]
            # Small mode: cap per class
            if small and SMALL_IMAGE_SAMPLES:
                max_per_class = max(5, SMALL_IMAGE_SAMPLES // len(class_dirs))
                if len(imgs) > max_per_class:
                    rng = np.random.RandomState(SEED)
                    indices = rng.choice(len(imgs), max_per_class, replace=False)
                    imgs = [imgs[i] for i in indices]
            for img_path in imgs:
                try:
                    img = Image.open(img_path).convert('RGB')
                    tensor = transform(img).numpy()
                    X_list.append(tensor[None, ...])  # add batch dim: (C,H,W)→(1,C,H,W)
                    y_list.append(cls_idx)
                except Exception as exc:
                    logger.warning(f"[Image] Skipping {img_path.name}: {exc}")
                    continue

    # .npz (MedMNIST)
    npz_files = list(path.glob("*.npz"))
    if npz_files and not X_list:
        data = np.load(npz_files[0])
        X_list.append(data['train_images'])
        y_list.append(data['train_labels'].ravel())
        if 'test_images' in data:
            X_list.append(data['test_images'])
            y_list.append(data['test_labels'].ravel())

    # CelebA — auto-download via torchvision
    if cfg.name == "celeba" and not X_list:
        from torchvision.datasets import CelebA
        transform = transforms.Compose([
            transforms.Resize(cfg.image_size),
            transforms.CenterCrop(cfg.image_size[0]),
            transforms.ToTensor(),
        ])
        # Auto-downloads to cfg.path.parent (celeba) if not present (~1.4GB)
        for split_name in ['train', 'valid', 'test']:
            try:
                ds = CelebA(
                    root=str(cfg.path.parent),
                    split=split_name,
                    target_type='attr',
                    transform=transform,
                    download=True,
                )
                # Use "Smiling" attribute (index 31) for binary classification
                for img_tensor, attrs in ds:
                    X_list.append(img_tensor.numpy())
                    y_list.append(int(attrs[31].item()))
            except Exception as exc:
                logger.warning(f"[CelebA] {split_name} split failed: {exc}")
                continue

    # ImageNet-100 — standard folder structure (train/synset/*.JPEG + val/synset/*.JPEG)
    #   Supported sources:
    #     • AutoDL public dataset: /root/autodl-pub/ImageNet100", "/root/autodl-tmp/imagenet100/
    #     • HuggingFace: datasets.load_dataset("zh-plus/imagenet-100")
    #     • Manual download from Kaggle/ImageNet website
    if cfg.name == "imagenet100" and not X_list:
        train_dir = cfg.path / "train"
        val_dir = cfg.path / "val"
        if train_dir.is_dir() and val_dir.is_dir():
            from torchvision.datasets import ImageFolder
            transform = transforms.Compose([
                transforms.Resize(cfg.image_size),
                transforms.ToTensor(),
            ])
            try:
                train_ds = ImageFolder(str(train_dir), transform=transform)
                for img_tensor, label in train_ds:
                    X_list.append(img_tensor.numpy())
                    y_list.append(label)
                logger.info(f"[Image] imagenet100 train: {len(train_ds)} images, {len(train_ds.classes)} classes")
            except Exception as e:
                logger.warning(f"[Image] imagenet100 train failed: {e}")
            try:
                val_ds = ImageFolder(str(val_dir), transform=transform)
                for img_tensor, label in val_ds:
                    X_list.append(img_tensor.numpy())
                    y_list.append(label)
                logger.info(f"[Image] imagenet100 val: {len(val_ds)} images, {len(val_ds.classes)} classes")
            except Exception as e:
                logger.warning(f"[Image] imagenet100 val failed: {e}")
        # Fallback: try huggingface datasets
        if not X_list:
            try:
                from datasets import load_dataset as hf_load
                ds = hf_load("zh-plus/imagenet-100", split="train", trust_remote_code=False)
                transform = transforms.Compose([
                    transforms.Resize(cfg.image_size),
                    transforms.ToTensor(),
                ])
                for sample in ds:
                    try:
                        img = sample["image"].convert("RGB")
                        img_tensor = transform(img).numpy()
                        X_list.append(img_tensor)
                        y_list.append(sample["label"])
                    except Exception:
                        continue
                logger.info(f"[Image] imagenet100 (HF): loaded {len(X_list)} images")
            except Exception as e:
                logger.warning(f"[Image] imagenet100 HF fallback: {e}")

    # ImageNet-1K — note: requires ~155GB manual download
    if cfg.name == "imagenet" and not X_list:
        raise FileNotFoundError(
            f"ImageNet-1K requires ~155GB manual download.\n"
            f"  Download: https://image-net.org/download-images\n"
            f"  Extract ILSVRC2012 train+val to: {cfg.path}\n"
            f"  Or skip this dataset with: --img-datasets cifar10"
        )

    if not X_list:
        raise FileNotFoundError(f"No image data found in {path}")

    # Concatenate: all items have batch dimension (CIFAR batches, PIL tensors w/ [None])
    X = np.concatenate([np.asarray(x) for x in X_list], axis=0)
    y = np.concatenate([np.atleast_1d(yi) for yi in y_list]).ravel()

    # CIFAR-10: flat vectors (N, 3072) → (N, 32, 32, 3)
    if X.ndim == 2 and X.shape[1] == 3072:
        X = X.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # → (N, 32, 32, 3)
        logger.debug(f"[Image] Reshaped CIFAR-10 flat vectors to {X.shape}")

    # Ensure (N, C, H, W) format
    if X.ndim == 4 and X.shape[1] > 4:  # NHWC → NCHW
        X = X.transpose(0, 3, 1, 2)
    elif X.ndim == 3:  # (N, H, W) → (N, 1, H, W)
        X = X[:, None, :, :]
    if X.shape[1] == 1 and cfg.channels == 3:
        X = np.repeat(X, 3, axis=1)

    X = X.astype(np.float32) / 255.0

    logger.info(f"[Image] {cfg.name}: loaded {len(X)} images, shape={X.shape[1:]}")

    if small and SMALL_IMAGE_SAMPLES and len(X) > SMALL_IMAGE_SAMPLES:
        rng = np.random.RandomState(SEED)
        idx = rng.choice(len(X), SMALL_IMAGE_SAMPLES, replace=False)
        X, y = X[idx], y[idx]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_split_ratio,
        stratify=y if cfg.n_classes > 1 and min(np.bincount(y.astype(int))) >= 2 else None,
        random_state=SEED
    )

    meta = {"image_size": cfg.image_size, "channels": cfg.channels,
            "modality": cfg.modality, "n_classes": cfg.n_classes}
    return X_tr, y_tr, X_te, y_te, meta

# ===========================================================================
# Text
# ===========================================================================

def _load_text(cfg, small: bool):
    """Load text dataset from CSV/TSV, subdirectory, or folder."""
    csv_files = list(cfg.path.glob("*.csv")) + list(cfg.path.glob("*.tsv")) + \
                list(cfg.path.rglob("*.csv")) + list(cfg.path.rglob("*.tsv"))
    df = None

    if csv_files:
        for f in csv_files:
            try:
                sep = "\t" if f.suffix == ".tsv" else ","
                # Try with header
                candidate = pd.read_csv(f, sep=sep, on_bad_lines='skip', nrows=5)
                # Detect headerless CSV (first value is numeric like class label)
                first_val = str(candidate.columns[0])
                if first_val.isdigit() and len(first_val) <= 3:
                    # No header — re-read with header=None
                    candidate = pd.read_csv(f, sep=sep, on_bad_lines='skip',
                                            header=None,
                                            names=['label', 'title', 'text'])
                if cfg.text_columns[0] in candidate.columns or 'text' in candidate.columns:
                    # Use infer when the text column header was properly detected
                    df = pd.read_csv(f, sep=sep, on_bad_lines='skip',
                                     header='infer',
                                     names=['label', 'title', 'text'] if first_val.isdigit() and len(first_val) <= 3 else None)
                    break
            except Exception:
                continue

    if df is None:
        # IMDb: folder structure with pos/neg
        pos = list((cfg.path / "pos").glob("*.txt")) if (cfg.path / "pos").exists() else []
        neg = list((cfg.path / "neg").glob("*.txt")) if (cfg.path / "neg").exists() else []
        if not pos:
            pos = list(cfg.path.rglob("pos/*.txt"))
            neg = list(cfg.path.rglob("neg/*.txt"))
        if pos and neg:
            texts, labels = [], []
            for p in pos:
                texts.append(p.read_text(encoding='utf-8', errors='ignore')[:2000])
                labels.append(1)
            for n in neg:
                texts.append(n.read_text(encoding='utf-8', errors='ignore')[:2000])
                labels.append(0)
            df = pd.DataFrame({"text": texts, "label": labels})

    if df is None:
        # SST-2: subdirectory with datasetSentences.txt + sentiment_labels.txt
        sent_files = list(cfg.path.rglob("*datasetSentences.txt"))
        label_files = list(cfg.path.rglob("*sentiment_labels.txt"))
        if sent_files:
            sents = pd.read_csv(sent_files[0], sep='\t', header=None,
                                names=['id', 'text'])
            if label_files:
                labs = pd.read_csv(label_files[0], sep='|', header=None,
                                   names=['id', 'sentiment'])
                merged = sents.merge(labs, on='id')
                merged['label'] = (merged['sentiment'] > 0.5).astype(int)
                df = merged[['text', 'label']]
            else:
                raise FileNotFoundError(f"SST-2 labels not found in {cfg.path}")

    if df is None:
        raise FileNotFoundError(f"No text data found in {cfg.path}")

    text_col = cfg.text_columns[0]
    if text_col not in df.columns:
        text_col = 'text' if 'text' in df.columns else df.columns[1]

    # Find label column
    label_col = None
    for candidate in ['label', 'labels', 'sentiment', 'class', 'target', 'category']:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        label_col = df.columns[0] if text_col != df.columns[0] else df.columns[-1]

    df = df.dropna(subset=[text_col, label_col])
    texts = df[text_col].astype(str).values
    y = df[label_col].values

    if y.dtype == object:
        y = LabelEncoder().fit_transform(y)

    # Normalize to 0-based labels (AG News uses 1-4, etc.)
    y_min = int(np.min(y))
    if y_min > 0:
        y = y - y_min
    if np.max(y) >= cfg.n_classes:
        logger.warning(f"[Text] {cfg.name}: max label {np.max(y)} >= n_classes {cfg.n_classes}, clamping")
        y = np.clip(y, 0, cfg.n_classes - 1)

    logger.info(f"[Text] {cfg.name}: loaded {len(texts)} samples")

    if small and SMALL_TEXT_SAMPLES and len(texts) > SMALL_TEXT_SAMPLES:
        rng = np.random.RandomState(SEED)
        idx = rng.choice(len(texts), SMALL_TEXT_SAMPLES, replace=False)
        texts, y = texts[idx], y[idx]

    # Keep as text; tokenization happens in the classifier
    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, y, test_size=cfg.test_split_ratio,
        stratify=y if cfg.n_classes > 1 and min(np.bincount(y.astype(int))) >= 2 else None,
        random_state=SEED
    )

    meta = {"max_seq_length": cfg.max_seq_length, "text_column": text_col,
            "modality": cfg.modality, "n_classes": cfg.n_classes}
    return X_tr, y_tr, X_te, y_te, meta

# ===========================================================================
# Time Series
# ===========================================================================

def _load_timeseries(cfg, small: bool):
    """Load UCR time series from .arff, .ts, or .csv files."""
    from scipy.io import arff

    # Search recursively for .arff and .ts files
    arff_files = list(cfg.path.rglob("*.arff"))
    ts_files   = list(cfg.path.rglob("*.ts"))
    csv_files  = list(cfg.path.glob("*.csv")) + list(cfg.path.rglob("*.csv"))

    X, y = None, None

    # ── .csv time series (ETTh1, Weather) ──
    if csv_files and not arff_files:
        for f in csv_files:
            try:
                df = pd.read_csv(f)
                logger.info(f"[TS-CSV] {cfg.name}: loaded {len(df)} rows, cols={list(df.columns[:5])}...")
            except Exception:
                continue

            # Drop date/index column if present
            date_cols = [c for c in df.columns if c.lower() in ('date', 'time', 'datetime')]
            if date_cols:
                df = df.drop(columns=date_cols)

            # Drop non-numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df = df[numeric_cols]

            if len(df.columns) < 2:
                raise ValueError(f"Not enough numeric columns in {f}")

            # Check for placeholder data (randomly generated → std < 1e-6 per column)
            col_stds = df.std()
            is_real = not all(s < 0.01 for s in col_stds.iloc[:min(5, len(col_stds))])
            if not is_real and cfg.name == "weather":
                logger.warning(
                    "⚠ Weather data appears to be synthetic placeholder! "
                    "Download the real dataset:\n"
                    "  1. https://drive.google.com/drive/folders/1ohGYWWohJlOlbYgsHVTeYF0NF1Fp9rYm\n"
                    "  2. Download weather.csv → place in datasets/weather/\n"
                    "  3. Re-run"
                )

            # Last column = target (OT for ETTh1, WetBulbCelsius for Weather)
            target = df.columns[-1]
            feature_cols = [c for c in df.columns if c != target]

            # Sliding window → (N, channels, length) samples
            window_len = cfg.ts_length or 96
            X_list, y_list = [], []
            step = max(1, window_len // 4)
            total = len(df) - window_len
            n_windows = total // step
            feat_arr = df[feature_cols].values.astype(np.float32)  # (N, C)
            raw_vals = df[target].values

            # Discretize target into n_classes bins (quantile-based)
            if cfg.n_classes > 1:
                qs = np.linspace(0, 100, cfg.n_classes + 1)
                bins = np.percentile(raw_vals, qs)
                bins[0], bins[-1] = -np.inf, np.inf
                y_binned = np.digitize(raw_vals, bins) - 1
                y_binned = np.clip(y_binned, 0, cfg.n_classes - 1)
            else:
                y_binned = np.zeros(len(raw_vals), dtype=np.int64)

            for i in range(0, total, step):
                X_list.append(feat_arr[i:i+window_len].T)  # (C, L)
                y_list.append(y_binned[i + window_len - 1])
                if len(X_list) >= n_windows:
                    break

            if X_list:
                X = np.stack(X_list)  # (N, C, L)
                y = np.array(y_list)
                # Shuffle to ensure class balance across train/test
                rng = np.random.RandomState(SEED)
                idx = rng.permutation(len(X))
                X, y = X[idx], y[idx]
                # Standardize per channel
                for ch in range(X.shape[1]):
                    ch_std = X[:, ch, :].std()
                    if ch_std > 0:
                        X[:, ch, :] = (X[:, ch, :] - X[:, ch, :].mean()) / ch_std
                break

    if arff_files:
        for f in arff_files:
            try:
                with open(str(f), 'r', encoding='utf-8') as fh:
                    data, meta_arff = arff.loadarff(fh)
                df_arff = pd.DataFrame(data)
            except Exception:
                continue
            # Decode byte columns
            for col in df_arff.columns:
                if df_arff[col].dtype == object:
                    try:
                        df_arff[col] = df_arff[col].str.decode('utf-8')
                    except Exception:
                        pass

            # Find label column (usually named 'target' or last column)
            y_col = None
            for candidate in ['target', 'class', 'label', 'Target', 'Class']:
                if candidate in df_arff.columns:
                    y_col = candidate
                    break
            if y_col is None:
                # Last column is target
                y_col = df_arff.columns[-1]

            # All other cols are time series values
            feat_cols = [c for c in df_arff.columns if c != y_col]
            _X = df_arff[feat_cols].values.astype(np.float32)
            _y = df_arff[y_col].astype(str).values

            X = _X if X is None else np.concatenate([X, _X])
            y = _y if y is None else np.concatenate([y, _y])

    elif ts_files:
        # .ts format: time series as rows
        from sktime.datasets import load_from_tsfile
        for f in ts_files:
            try:
                _X, _y = load_from_tsfile(str(f))
                _X = np.array([np.array(s).flatten() for s in _X], dtype=np.float32)
                X = _X if X is None else np.concatenate([X, _X])
                y = _y if y is None else np.concatenate([y, _y])
            except Exception:
                continue

    if X is None:
        raise FileNotFoundError(f"No time series data found in {cfg.path}")

    if y.dtype == object:
        y = LabelEncoder().fit_transform(y)

    # Ensure 3D: (N, channels, length) for PyTorch Conv1d
    if X.ndim == 2:
        X = X[:, None, :]  # (N, 1, L)

    logger.info(f"[TimeSeries] {cfg.name}: loaded {len(X)} series, shape={X.shape}")

    if small and SMALL_TS_SAMPLES and len(X) > SMALL_TS_SAMPLES:
        rng = np.random.RandomState(SEED)
        idx = rng.choice(len(X), SMALL_TS_SAMPLES, replace=False)
        X, y = X[idx], y[idx]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_split_ratio,
        stratify=y if cfg.n_classes > 1 and min(np.bincount(y.astype(int))) >= 2 else None,
        random_state=SEED
    )

    meta = {"ts_length": X.shape[2], "ts_channels": X.shape[1],
            "modality": cfg.modality, "n_classes": cfg.n_classes}
    return X_tr, y_tr, X_te, y_te, meta

# ===========================================================================
# Registry
# ===========================================================================

_LOADERS = {
    "tabular":    _load_tabular,
    "image":      _load_image,
    "text":       _load_text,
    "time_series": _load_timeseries,
}
