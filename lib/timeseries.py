"""
=============================================================================
Time Series Experiments — Generators (TimeGAN, DiffTS, TimeVAE) + Classifiers
=============================================================================
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.linear_model import RidgeClassifierCV

from .config import SEED, SMALL_EPOCHS, DEVICE, logger, DATASET_CONFIGS
from .data import load_dataset
from .metrics import (compute_experiment_result, compute_acf_discrepancy,
                      compute_spectral_discrepancy, compute_sliced_wasserstein)

# ═══════════════════════════════════════════════════════════════════════════
# Time Series Generators
# ═══════════════════════════════════════════════════════════════════════════

class TimeGANGenerator:
    """
    TimeGAN: Time-series Generative Adversarial Network.
    Simplified implementation with LSTM-based generator and discriminator.
    """
    def __init__(self, seq_len: int, n_features: int, epochs: int = SMALL_EPOCHS,
                 hidden_dim: int = 64, latent_dim: int = 32):
        self.seq_len = seq_len
        self.n_features = n_features
        self.epochs = epochs
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.embedder = None
        self.recovery = None
        self.generator = None
        self.discriminator = None

    def _build_networks(self):
        """Build TimeGAN components: Embedder, Recovery, Generator, Discriminator, Supervisor."""
        class LSTMModule(nn.Module):
            def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
                super().__init__()
                self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers,
                                    batch_first=True, dropout=0.1)
                self.fc = nn.Linear(hidden_dim, out_dim)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out)

        self.embedder = LSTMModule(self.n_features, self.hidden_dim,
                                   self.hidden_dim).to(DEVICE)
        self.recovery = LSTMModule(self.hidden_dim, self.hidden_dim,
                                   self.n_features).to(DEVICE)
        self.generator = LSTMModule(self.latent_dim, self.hidden_dim,
                                    self.hidden_dim).to(DEVICE)
        self.supervisor = LSTMModule(self.hidden_dim, self.hidden_dim,
                                     self.hidden_dim).to(DEVICE)

        class Discriminator(nn.Module):
            def __init__(self, hidden_dim):
                super().__init__()
                self.lstm = nn.LSTM(hidden_dim, hidden_dim, 2,
                                    batch_first=True, dropout=0.1, bidirectional=True)
                self.fc = nn.Linear(hidden_dim * 2, 1)

            def forward(self, h):
                out, _ = self.lstm(h)
                return torch.sigmoid(self.fc(out[:, -1, :]))

        self.discriminator = Discriminator(self.hidden_dim).to(DEVICE)

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        """
        X: (N, C, L) array of time series.
        """
        self.seq_len = X.shape[2]
        self.n_features = X.shape[1]
        self._build_networks()

        # Transpose to (N, L, C) for LSTM
        data = torch.tensor(X.transpose(0, 2, 1), dtype=torch.float32)
        dataset = TensorDataset(data)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        opt_g = torch.optim.Adam(
            list(self.embedder.parameters()) + list(self.recovery.parameters()) +
            list(self.generator.parameters()) + list(self.supervisor.parameters()),
            lr=1e-3)
        opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=1e-3)

        mse = nn.MSELoss()
        bce = nn.BCELoss()

        for epoch in range(self.epochs):
            for (real_data,) in loader:
                real_data = real_data.to(DEVICE)  # (B, L, C)
                bs = real_data.shape[0]

                # Embedding
                h_real = self.embedder(real_data)
                x_tilde = self.recovery(h_real)

                # Generator from noise
                z = torch.randn(bs, self.seq_len, self.latent_dim, device=DEVICE)
                h_fake = self.generator(z)
                h_fake_supervised = self.supervisor(h_fake)

                # Discriminator update
                h_fake_detached = h_fake_supervised.detach()
                real_validity_d = self.discriminator(h_real)
                fake_validity_d = self.discriminator(h_fake_detached)

                d_loss = bce(real_validity_d, torch.ones_like(real_validity_d)) + \
                         bce(fake_validity_d, torch.zeros_like(fake_validity_d))

                opt_d.zero_grad()
                d_loss.backward()
                opt_d.step()

                # Generator update (fresh forward, no shared graph with discriminator)
                h_real_g = self.embedder(real_data)
                x_tilde_g = self.recovery(h_real_g)
                h_fake_g = self.supervisor(h_fake)
                real_validity_g = self.discriminator(h_real_g)
                fake_validity_g = self.discriminator(h_fake_g)

                # Reconstruction loss (use fresh x_tilde_g)
                rec_loss = mse(x_tilde_g, real_data)
                # Adversarial loss
                adv_loss = bce(fake_validity_g, torch.ones_like(fake_validity_g))
                # Embedding loss
                emb_loss = mse(h_fake_g, h_real_g) * 0.1

                g_loss = rec_loss * 10 + adv_loss + emb_loss

                opt_g.zero_grad()
                g_loss.backward()
                opt_g.step()

            if epoch % max(1, self.epochs // 5) == 0:
                logger.debug(f"[TimeGAN] Epoch {epoch}/{self.epochs} "
                             f"g_loss={g_loss.item():.4f} d_loss={d_loss.item():.4f}")

        logger.info(f"[TimeGAN] Trained {self.epochs} epochs")

    def generate(self, n: int) -> np.ndarray:
        """Generate n time series. Returns (n, C, L)."""
        self.generator.eval()
        self.supervisor.eval()
        self.recovery.eval()
        self.embedder.eval()

        with torch.no_grad():
            z = torch.randn(n, self.seq_len, self.latent_dim, device=DEVICE)
            h = self.generator(z)
            h = self.supervisor(h)
            x = self.recovery(h)
            # Transpose back to (N, C, L)
            return x.cpu().numpy().transpose(0, 2, 1)

class SimpleVAEGenerator:
    """Simple VAE for time series (TimeVAE)."""
    def __init__(self, seq_len: int, n_features: int, epochs: int = SMALL_EPOCHS,
                 latent_dim: int = 16):
        self.seq_len = seq_len
        self.n_features = n_features
        self.epochs = epochs
        self.latent_dim = latent_dim
        self.input_dim = seq_len * n_features

        class VAE(nn.Module):
            def __init__(self, input_dim, latent_dim):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 128), nn.ReLU(),
                    nn.Linear(128, 64), nn.ReLU(),
                )
                self.mu = nn.Linear(64, latent_dim)
                self.logvar = nn.Linear(64, latent_dim)
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, 64), nn.ReLU(),
                    nn.Linear(64, 128), nn.ReLU(),
                    nn.Linear(128, input_dim),
                )

            def reparameterize(self, mu, logvar):
                std = torch.exp(0.5 * logvar)
                eps = torch.randn_like(std)
                return mu + eps * std

            def forward(self, x):
                h = self.encoder(x)
                mu, logvar = self.mu(h), self.logvar(h)
                z = self.reparameterize(mu, logvar)
                recon = self.decoder(z)
                return recon, mu, logvar

        self.model = VAE(self.input_dim, self.latent_dim).to(DEVICE)

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        X_flat = X.reshape(len(X), -1)
        data = torch.tensor(X_flat, dtype=torch.float32)
        dataset = TensorDataset(data)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for (x,) in loader:
                x = x.to(DEVICE)
                recon, mu, logvar = self.model(x)
                recon_loss = F.mse_loss(recon, x, reduction='sum') / x.shape[0]
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]
                loss = recon_loss + 0.1 * kl_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if epoch % max(1, self.epochs // 5) == 0:
                logger.debug(f"[TimeVAE] Epoch {epoch}/{self.epochs} loss={total_loss/len(loader):.4f}")

        self.model.eval()
        logger.info(f"[TimeVAE] Trained {self.epochs} epochs")

    def generate(self, n: int) -> np.ndarray:
        with torch.no_grad():
            z = torch.randn(n, self.latent_dim, device=DEVICE)
            x = self.model.decoder(z)
            x = x.cpu().numpy().reshape(n, self.n_features, self.seq_len)
        return x

class DiffTSGenerator:
    """Simple diffusion for time series (DiffTS)."""
    def __init__(self, seq_len: int, n_features: int, epochs: int = SMALL_EPOCHS,
                 n_steps: int = 100):
        self.seq_len = seq_len
        self.n_features = n_features
        self.epochs = epochs
        self.n_steps = n_steps
        self.input_dim = seq_len * n_features
        self.net = nn.Sequential(
            nn.Linear(self.input_dim + 1, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, self.input_dim),
        ).to(DEVICE)

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        X_flat = X.reshape(len(X), -1)
        data = torch.tensor(X_flat, dtype=torch.float32)
        dataset = TensorDataset(data)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)

        self.net.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for (x,) in loader:
                x = x.to(DEVICE)
                bs = x.shape[0]
                t = torch.rand(bs, 1, device=DEVICE)
                noise = torch.randn_like(x)
                x_noisy = (1 - t) * x + t * noise
                target = noise - x  # Predict the noise direction
                xt = torch.cat([x_noisy, t], dim=1)
                pred = self.net(xt)
                loss = F.mse_loss(pred, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if epoch % max(1, self.epochs // 5) == 0:
                logger.debug(f"[DiffTS] Epoch {epoch}/{self.epochs} loss={total_loss/len(loader):.4f}")

        self.net.eval()
        logger.info(f"[DiffTS] Trained {self.epochs} epochs")

    def generate(self, n: int) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            x = torch.randn(n, self.input_dim, device=DEVICE)
            for step in range(self.n_steps):
                t_val = 1.0 - step / self.n_steps
                t = torch.full((n, 1), t_val, device=DEVICE)
                xt = torch.cat([x, t], dim=1)
                dx = self.net(xt)
                x = x + dx / self.n_steps
            x = x.cpu().numpy().reshape(n, self.n_features, self.seq_len)
        return x

# ═══════════════════════════════════════════════════════════════════════════
# Time Series Classifiers
# ═══════════════════════════════════════════════════════════════════════════

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, n_classes: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, 2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x.permute(0, 2, 1))  # (N, L, C) for LSTM
        return self.fc(out[:, -1, :])

class TCNClassifier(nn.Module):
    """Simple TCN using 1D convolutions."""
    def __init__(self, input_dim: int, n_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

def train_ts_classifier(X_train: np.ndarray, y_train: np.ndarray,
                        n_classes: int, arch: str = "lstm",
                        epochs: int = SMALL_EPOCHS) -> nn.Module:
    """Train a time series classifier."""
    input_dim = X_train.shape[1]
    if arch == "lstm":
        model = LSTMClassifier(input_dim, n_classes=n_classes)
    elif arch == "tcn":
        model = TCNClassifier(input_dim, n_classes=n_classes)
    else:
        model = LSTMClassifier(input_dim, n_classes=n_classes)
    model = model.to(DEVICE)

    # For ROCKET, use RidgeClassifier on features
    if arch == "rocket":
        try:
            from sktime.transformations.panel.rocket import Rocket
            rocket = Rocket(num_kernels=5000)
            rocket.fit(X_train.squeeze(1) if X_train.ndim == 3 and X_train.shape[1] == 1 else X_train)
            X_tr_feat = rocket.transform(X_train.squeeze(1) if X_train.ndim == 3 else X_train)
            clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            clf.fit(X_tr_feat, y_train)
            return {"rocket": rocket, "clf": clf}
        except ImportError:
            logger.warning("sktime/ROCKET not available, falling back to LSTM")

    data = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long))
    loader = DataLoader(data, batch_size=32, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        total_loss, correct, total = 0, 0, 0
        for x, labels in loader:
            x, labels = x.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(x)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)
        if epoch % max(1, epochs // 5) == 0:
            logger.debug(f"[TS-{arch}] Epoch {epoch}/{epochs} acc={100*correct/total:.1f}%")

    model.eval()
    return model

def predict_ts_classifier(model, X_test: np.ndarray) -> np.ndarray:
    """Predict labels for time series."""
    if isinstance(model, dict) and "rocket" in model:
        X_flat = X_test.squeeze(1) if X_test.ndim == 3 and X_test.shape[1] == 1 else X_test
        X_feat = model["rocket"].transform(X_flat)
        return model["clf"].predict(X_feat)

    data_t = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        outputs = model(data_t.to(DEVICE))
        return outputs.argmax(1).cpu().numpy()

# ═══════════════════════════════════════════════════════════════════════════
# Generator Registry
# ═══════════════════════════════════════════════════════════════════════════

GENERATOR_FACTORY_TS = {
    "timegan": TimeGANGenerator,
    "diffts":  DiffTSGenerator,
    "timevae": SimpleVAEGenerator,
}

# ═══════════════════════════════════════════════════════════════════════════
# Main Time Series Experiment
# ═══════════════════════════════════════════════════════════════════════════

def run_ts_experiment(dataset: str, generator_name: str,
                      classifier_name: str, n_G: int,
                      small: bool = False,
                      X_tr = None, y_tr = None, X_te = None, y_te = None,
                      gen = None) -> Dict:
    """Run a full time series experiment."""
    cfg = DATASET_CONFIGS[dataset]

    if X_tr is None:
        X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)

    # 1) Create and train generator (if not provided)
    if gen is None:
        seq_len = X_tr.shape[2]
        n_features = X_tr.shape[1]
        gen_cls = GENERATOR_FACTORY_TS[generator_name]
        gen = gen_cls(seq_len=seq_len, n_features=n_features, epochs=SMALL_EPOCHS)
        gen.fit(X_tr, y_tr)

    # 2) Generate synthetic time series
    X_syn = gen.generate(n_G)
    unique_lbls, counts = np.unique(y_tr, return_counts=True)
    probs = counts / counts.sum()
    y_syn = np.random.choice(unique_lbls, size=n_G, p=probs)

    # 3) Train classifier on real data
    cls_model = train_ts_classifier(X_tr, y_tr, cfg.n_classes, arch=classifier_name)
    y_pred_real = predict_ts_classifier(cls_model, X_te)

    # 4) Train classifier on synthetic data
    cls_syn_model = train_ts_classifier(X_syn, y_syn, cfg.n_classes,
                                        arch=classifier_name)
    y_pred_syn = predict_ts_classifier(cls_syn_model, X_te)

    # 5) Compute metrics
    result = compute_experiment_result(
        y_te, y_pred_real, y_pred_syn,
        cfg.n_classes, "time_series", generator_name, classifier_name, dataset, n_G
    )

    # 6) Modality-specific metrics
    result["d_acf"] = round(
        compute_acf_discrepancy(X_tr[:min(500, len(X_tr))],
                                X_syn[:min(500, len(X_syn))]), 4)
    result["d_spec"] = round(
        compute_spectral_discrepancy(X_tr[:min(500, len(X_tr))],
                                     X_syn[:min(500, len(X_syn))]), 4)
    result["w1_distance"] = round(
        compute_sliced_wasserstein(
            X_tr[:min(500, len(X_tr))].reshape(min(500, len(X_tr)), -1),
            X_syn[:min(500, len(X_syn))].reshape(min(500, len(X_syn)), -1)),
        4)

    logger.info(f"[TimeSeries] {dataset}/{generator_name}/{classifier_name} "
                f"nG={n_G}: MAE={result['mae_pp']}pp, "
                f"d_acf={result['d_acf']}, d_spec={result['d_spec']}")

    return result


def run_ts_batch(dataset: str, generator_name: str,
                 classifier_names: List[str], n_G_values: List[int],
                 small: bool = False) -> List[Dict]:
    """Train TS generator ONCE, evaluate at all (classifier × n_G) combos."""
    X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)

    seq_len = X_tr.shape[2]
    n_features = X_tr.shape[1]
    gen_cls = GENERATOR_FACTORY_TS[generator_name]
    gen = gen_cls(seq_len=seq_len, n_features=n_features, epochs=SMALL_EPOCHS)
    gen.fit(X_tr, y_tr)

    results = []
    for cls_name in classifier_names:
        for n_G in n_G_values:
            try:
                r = run_ts_experiment(
                    dataset, generator_name, cls_name, n_G,
                    X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, gen=gen
                )
                results.append(r)
            except Exception as e:
                logger.error(f"[TS] FAILED {dataset}/{generator_name}/{cls_name}/nG={n_G}: {e}")

    return results


def run_ts_all(datasets: List[str] = None, n_G_values: List[int] = None,
               small: bool = False) -> List[Dict]:
    """Run all time series experiments using train-once-sample-many pattern."""
    from .config import GENERATORS

    if datasets is None: datasets = ["ecg200", "forda"]
    if n_G_values is None: n_G_values = [1000] if small else [500, 1000, 3000, 5000, 10000]

    results = []
    for dataset in datasets:
        classifiers = ["lstm", "tcn", "rocket"]  # paper Table 2
        for gen_name in GENERATORS["time_series"]:
            try:
                batch_results = run_ts_batch(dataset, gen_name, classifiers, n_G_values, small)
                results.extend(batch_results)
            except Exception as e:
                logger.error(f"[TS] FAILED batch {dataset}/{gen_name}: {e}")

    return results
