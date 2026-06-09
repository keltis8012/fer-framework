"""
=============================================================================
Image Experiments — Generators (DDPM, Diffusion) + Classifiers + Evaluation
=============================================================================
For cloud deployment: loads pre-trained generators or trains from scratch.
Uses diffusers library for DDPM and Latent Diffusion.
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import models, transforms

from .config import SEED, SMALL_EPOCHS, DEVICE, logger, DATASET_CONFIGS
from .data import load_dataset
from .metrics import (compute_experiment_result, compute_fid,
                      compute_perceptual_distance, compute_sliced_wasserstein)

# Check diffusers availability
try:
    import diffusers  # noqa: F401
    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False
    logger.warning("diffusers not installed — LatentDiffusion will use fallback")

try:
    import timm  # noqa: F401
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    logger.warning("timm not installed — ViT classifier will use torchvision fallback")

# ═══════════════════════════════════════════════════════════════════════════
# Image Dataset Wrapper
# ═══════════════════════════════════════════════════════════════════════════

class ImageTensorDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        img = self.X[idx]
        if self.transform:
            img = self.transform(img)
        return img, self.y[idx]

# ═══════════════════════════════════════════════════════════════════════════
# DDPM Generator (using diffusers)
# ═══════════════════════════════════════════════════════════════════════════

class DDPMGenerator:
    """
    Denoising Diffusion Probabilistic Model for image generation.
    Uses diffusers' UNet2DModel + DDPMScheduler.
    """
    def __init__(self, image_size: int = 32, channels: int = 3,
                 epochs: int = SMALL_EPOCHS, num_timesteps: int = 1000):
        self.image_size = image_size
        self.channels = channels
        self.epochs = epochs
        self.num_timesteps = num_timesteps
        self.model = None
        self.noise_scheduler = None

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        """Train DDPM on images of shape (N, C, H, W)."""
        from diffusers import UNet2DModel, DDPMScheduler
        from diffusers.optimization import get_cosine_schedule_with_warmup

        self.model = UNet2DModel(
            sample_size=self.image_size,
            in_channels=self.channels,
            out_channels=self.channels,
            layers_per_block=2,
            block_out_channels=(64, 128, 256),
            down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        ).to(DEVICE)

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_timesteps)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=100,
            num_training_steps=self.epochs * (len(X) // 64 + 1),
        )

        dataset = TensorDataset(
            torch.tensor((X - 0.5) * 2, dtype=torch.float32))  # Scale to [-1, 1]
        loader = DataLoader(dataset, batch_size=64, shuffle=True,
                            num_workers=0, pin_memory=True)

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch in loader:
                clean_images = batch[0].to(DEVICE)
                noise = torch.randn_like(clean_images)
                bs = clean_images.shape[0]
                timesteps = torch.randint(0, self.num_timesteps, (bs,),
                                          device=DEVICE).long()

                noisy_images = self.noise_scheduler.add_noise(
                    clean_images, noise, timesteps)

                noise_pred = self.model(noisy_images, timesteps).sample
                loss = F.mse_loss(noise_pred, noise)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                total_loss += loss.item()

            if epoch % max(1, self.epochs // 5) == 0:
                logger.debug(f"[DDPM] Epoch {epoch}/{self.epochs} loss={total_loss/len(loader):.4f}")

        self.model.eval()
        logger.info(f"[DDPM] Trained {self.epochs} epochs")

    def generate(self, n: int, batch_size: int = 16,
                 num_inference_steps: int = None) -> np.ndarray:
        """Generate n images. Returns (n, C, H, W) in [0, 1].
        
        Args:
            n: Number of images to generate
            batch_size: Batch size for generation
            num_inference_steps: Number of denoising steps (default: same as training,
                                fewer steps = faster but lower quality)
        """
        steps = num_inference_steps or self.num_timesteps
        images = []
        for start in range(0, n, batch_size):
            bs = min(batch_size, n - start)
            with torch.no_grad():
                img = torch.randn(bs, self.channels,
                                  self.image_size, self.image_size).to(DEVICE)
                self.noise_scheduler.set_timesteps(steps)
                for t in self.noise_scheduler.timesteps:
                    noise_pred = self.model(img, t.to(DEVICE)).sample
                    img = self.noise_scheduler.step(noise_pred, t, img).prev_sample
                # Scale from [-1, 1] to [0, 1]
                img = (img / 2 + 0.5).clamp(0, 1)
                images.append(img.cpu().numpy())
        return np.concatenate(images, axis=0)


class PretrainedGenerator:
    """
    Wrapper for pre-trained generators (for feasibility when training from scratch
    isn't available). Uses diffusers' pre-trained models.
    """
    def __init__(self, generator_type: str = "ddpm"):
        self.generator_type = generator_type
        self.pipeline = None

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        """Load pretrained pipeline. X is only used for shape info."""
        self._target_shape = (X.shape[2], X.shape[3])
        self._n_to_generate = len(X)

        if self.generator_type == "ddpm":
            from diffusers import DDPMPipeline
            self.pipeline = DDPMPipeline.from_pretrained(
                "google/ddpm-cifar10-32").to(DEVICE)
        elif self.generator_type == "latent_diffusion":
            from diffusers import StableDiffusionPipeline
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16,
            ).to(DEVICE) if DEVICE == "cuda" else None
        elif self.generator_type == "stylegan2":
            self.pipeline = None  # Would need stylegan2-ada-pytorch
            logger.warning("[StyleGAN2] Pretrained not available in basic setup")

    def generate(self, n: int, batch_size: int = 8) -> np.ndarray:
        """Generate images. Falls back to noise if no pipeline."""
        C, H, W = getattr(self, '_target_shape', (3, 32, 32))
        if self.pipeline is None:
            logger.warning(f"[PretrainedGen] No pipeline, generating random noise")
            return np.random.uniform(0, 1, (n, C, H, W)).astype(np.float32)

        images = []
        for start in range(0, n, batch_size):
            bs = min(batch_size, n - start)
            with torch.no_grad():
                if self.generator_type == "ddpm":
                    imgs = self.pipeline(
                        batch_size=bs,
                        generator=torch.Generator(device=DEVICE).manual_seed(SEED),
                    ).images
                    # Convert PIL to tensor
                    tform = transforms.Compose([
                        transforms.Resize((H, W)),
                        transforms.ToTensor(),
                    ])
                    imgs_np = np.stack([tform(img).numpy() for img in imgs])
                    images.append(imgs_np)
                else:
                    # Fallback
                    images.append(np.random.uniform(0, 1, (bs, C, H, W)).astype(np.float32))
        return np.concatenate(images, axis=0)[:n]


# ═══════════════════════════════════════════════════════════════════════════
# Latent Diffusion Generator (trainable)
# ═══════════════════════════════════════════════════════════════════════════

class LatentDiffusionGenerator:
    """
    Latent Diffusion Model: compresses images via VAE, trains diffusion in latent space.
    
    For RTX 5090D 32GB: uses a small latent UNet with channels=(128,256,384),
    latent dim = 4×h×w where h,w = image_size/8.
    Falls back to lightweight CNN-VAE + diffusion if diffusers unavailable.
    """
    def __init__(self, image_size: int = 32, channels: int = 3,
                 epochs: int = SMALL_EPOCHS):
        self.image_size = image_size
        self.channels = channels
        self.epochs = epochs
        self.latent_size = image_size // 8  # 4 for 32, 8 for 64
        self.latent_ch = 4
        self.model = None
        self.noise_scheduler = None
        self.vae = None

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        """Train latent diffusion."""
        if not HAS_DIFFUSERS:
            logger.warning("LatentDiffusion: diffusers missing → using StyleGAN2 fallback")
            self._fallback = StyleGAN2SimpleGenerator(self.image_size, self.channels, self.epochs)
            self._fallback.fit(X, y)
            return

        from diffusers import AutoencoderKL, UNet2DModel, DDPMScheduler
        from diffusers.optimization import get_cosine_schedule_with_warmup

        # Load pre-trained VAE (lightweight stabilityai VAE)
        try:
            self.vae = AutoencoderKL.from_pretrained(
                "stabilityai/sd-vae-ft-mse").to(DEVICE)
        except Exception:
            # Fallback: train a simple CNN autoencoder
            logger.info("LatentDiffusion: building CNN autoencoder (VAE download failed)")
            self.vae = _SimpleAutoencoder(self.channels, self.latent_ch, self.latent_size).to(DEVICE)
            self._train_autoencoder(X, epochs=min(20, self.epochs // 2))

        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False

        # Build UNet for latent space
        self.model = UNet2DModel(
            sample_size=self.latent_size,
            in_channels=self.latent_ch,
            out_channels=self.latent_ch,
            layers_per_block=2,
            block_out_channels=(128, 256, 384),
            down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        ).to(DEVICE)

        self.noise_scheduler = DDPMScheduler(num_train_timesteps=1000)

        # Encode training images to latent space
        latents = self._encode_batch(X, batch_size=32)

        dataset = TensorDataset(latents)
        loader = DataLoader(dataset, batch_size=32, shuffle=True,
                            num_workers=0, pin_memory=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=50,
            num_training_steps=self.epochs * len(loader))

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch in loader:
                clean = batch[0].to(DEVICE)
                noise = torch.randn_like(clean)
                bs = clean.shape[0]
                timesteps = torch.randint(0, 1000, (bs,), device=DEVICE).long()
                noisy = self.noise_scheduler.add_noise(clean, noise, timesteps)
                pred = self.model(noisy, timesteps).sample
                loss = F.mse_loss(pred, noise)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                total_loss += loss.item()
            if epoch % max(1, self.epochs // 5) == 0:
                logger.debug(f"[LDM] Epoch {epoch}/{self.epochs} loss={total_loss/len(loader):.4f}")

        self.model.eval()
        logger.info(f"[LDM] Trained {self.epochs} epochs in latent space {self.latent_size}²")

    def _encode_batch(self, X: np.ndarray, batch_size: int = 32) -> torch.Tensor:
        """Encode images to latent space (B,C,H,W) → (B,LC,LS,LS)."""
        all_latents = []
        X_t = torch.tensor((X - 0.5) * 2, dtype=torch.float32)  # [-1,1]
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size].to(DEVICE)
            with torch.no_grad():
                lat = self.vae.encode(batch).latent_dist.sample()
                # Reshape to (B, LC, LS, LS) if flattened
                if lat.dim() == 2:
                    lat = lat.view(-1, self.latent_ch,
                                   self.latent_size, self.latent_size)
                # Scale to [-1, 1] for diffusion
                lat = lat * 0.18215
                all_latents.append(lat.cpu())
        return torch.cat(all_latents, dim=0)

    def generate(self, n: int, batch_size: int = 16,
                 num_inference_steps: int = 50) -> np.ndarray:
        """Generate n images via latent diffusion + VAE decode."""
        if hasattr(self, '_fallback'):
            return self._fallback.generate(n)

        images = []
        steps = num_inference_steps or 50
        for start in range(0, n, batch_size):
            bs = min(batch_size, n - start)
            with torch.no_grad():
                # Sample noise in latent space
                lat = torch.randn(bs, self.latent_ch,
                                  self.latent_size, self.latent_size).to(DEVICE)
                self.noise_scheduler.set_timesteps(steps)
                for t in self.noise_scheduler.timesteps:
                    noise_pred = self.model(lat, t.to(DEVICE)).sample
                    lat = self.noise_scheduler.step(noise_pred, t, lat).prev_sample
                # Decode
                lat = lat / 0.18215
                img = self.vae.decode(lat).sample
                img = (img / 2 + 0.5).clamp(0, 1)
                images.append(img.cpu().numpy())
        return np.concatenate(images, axis=0)

    def _train_autoencoder(self, X: np.ndarray, epochs: int = 10):
        """Train simple CNN autoencoder as VAE substitute."""
        X_t = torch.tensor(X, dtype=torch.float32)
        ds = TensorDataset(X_t)
        loader = DataLoader(ds, batch_size=64, shuffle=True)
        opt = torch.optim.Adam(self.vae.parameters(), lr=1e-3)
        self.vae.train()
        for epoch in range(epochs):
            total_loss = 0
            for (batch,) in loader:
                batch = batch.to(DEVICE)
                recon, mu, logvar = self.vae(batch)
                recon_loss = F.mse_loss(recon, batch)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch.size(0)
                loss = recon_loss + 0.001 * kl_loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += loss.item()
            logger.debug(f"[AE] Epoch {epoch}/{epochs} loss={total_loss/len(loader):.4f}")
        self.vae.eval()


class _SimpleAutoencoder(nn.Module):
    """Lightweight CNN-VAE for latent space compression.
    
    Encodes (B,C,H,W) → latent distribution (B,LC,HS,WS) and decodes back.
    Compatible with diffusers-style VAE API (.encode, .decode, .latent_dist).
    """
    def __init__(self, in_ch: int, latent_ch: int, latent_size: int):
        super().__init__()
        self.latent_ch = latent_ch
        self.latent_size = latent_size
        self.latent_dim = latent_ch * latent_size * latent_size
        
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU(),
        )
        conv_out_size = 256 * latent_size * latent_size
        self.fc_mu = nn.Linear(conv_out_size, self.latent_dim)
        self.fc_logvar = nn.Linear(conv_out_size, self.latent_dim)

        self.dec_fc = nn.Linear(self.latent_dim, conv_out_size)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, in_ch, 3, 2, 1, output_padding=1), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.enc(x)
        flat = h.view(h.size(0), -1)
        return _VAEOutput(self.fc_mu(flat), self.fc_logvar(flat), self)

    def decode(self, z):
        # Reshape: (B, latent_dim) → (B, 256, LS, LS)
        h = self.dec_fc(z).view(z.size(0), 256, self.latent_size, self.latent_size)
        return self.dec(h)

    def forward(self, x):
        output = self.encode(x)
        z = output.latent_dist.sample()
        recon = self.decode(z)
        return recon, output.latent_dist.mu, output.latent_dist.logvar


class _VAEOutput:
    """Mimics diffusers VAE output API."""
    def __init__(self, mu, logvar, vae):
        self.latent_dist = _VAELatentDist(mu, logvar)

    def sample(self):
        return self.latent_dist.sample()


class _VAELatentDist:
    """Mimics diffusers DiagonalGaussianDistribution."""
    def __init__(self, mu, logvar):
        self.mu = mu
        self.logvar = logvar
        self._sample = None

    def sample(self):
        if self._sample is None:
            std = torch.exp(0.5 * self.logvar)
            eps = torch.randn_like(std)
            self._sample = self.mu + eps * std
        return self._sample


# ═══════════════════════════════════════════════════════════════════════════
# StyleGAN2-Simple Generator (lightweight GAN-based)
# ═══════════════════════════════════════════════════════════════════════════

class StyleGAN2SimpleGenerator:
    """
    Simplified GAN-based image generator inspired by StyleGAN2 architecture.
    
    Uses a mapping network + synthesis network with progressive resolution.
    Suitable for small images (32×32 to 64×64) on a single GPU.
    """
    def __init__(self, image_size: int = 32, channels: int = 3,
                 epochs: int = SMALL_EPOCHS, latent_dim: int = 128):
        self.image_size = image_size
        self.channels = channels
        self.epochs = epochs
        self.latent_dim = latent_dim
        self.G = None
        self.D = None

    def fit(self, X: np.ndarray, y: np.ndarray = None):
        """Train GAN generator adversarially."""
        self.G = _StyleGenerator(self.latent_dim, self.channels, self.image_size).to(DEVICE)
        self.D = _StyleDiscriminator(self.channels, self.image_size).to(DEVICE)

        X_t = torch.tensor((X - 0.5) * 2, dtype=torch.float32)  # [-1, 1]
        ds = TensorDataset(X_t)
        loader = DataLoader(ds, batch_size=64, shuffle=True,
                            num_workers=0, pin_memory=True)

        g_opt = torch.optim.Adam(self.G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        d_opt = torch.optim.Adam(self.D.parameters(), lr=2e-4, betas=(0.5, 0.999))

        self.G.train()
        self.D.train()
        for epoch in range(self.epochs):
            d_loss_total, g_loss_total = 0, 0
            for (real,) in loader:
                real = real.to(DEVICE)
                bs = real.size(0)

                # Train Discriminator
                z = torch.randn(bs, self.latent_dim, device=DEVICE)
                fake = self.G(z).detach()
                d_loss = -torch.mean(self.D(real)) + torch.mean(self.D(fake))
                # Gradient penalty
                alpha = torch.rand(bs, 1, 1, 1, device=DEVICE)
                interp = alpha * real + (1 - alpha) * fake
                interp.requires_grad_(True)
                d_interp = self.D(interp)
                grad = torch.autograd.grad(d_interp, interp,
                                           torch.ones_like(d_interp),
                                           create_graph=True)[0]
                gp = 10 * ((grad.view(bs, -1).norm(2, dim=1) - 1) ** 2).mean()
                d_loss = d_loss + gp

                d_opt.zero_grad()
                d_loss.backward()
                d_opt.step()
                d_loss_total += d_loss.item()

                # Train Generator (every other step)
                if epoch % 2 == 0:
                    z = torch.randn(bs, self.latent_dim, device=DEVICE)
                    fake = self.G(z)
                    g_loss = -torch.mean(self.D(fake))
                    g_opt.zero_grad()
                    g_loss.backward()
                    g_opt.step()
                    g_loss_total += g_loss.item()

            if epoch % max(1, self.epochs // 5) == 0:
                logger.debug(f"[GAN] Epoch {epoch}/{self.epochs} "
                             f"D={d_loss_total/len(loader):.4f} G={g_loss_total/max(1,len(loader)):.4f}")

        self.G.eval()
        logger.info(f"[StyleGAN2] Trained {self.epochs} epochs")

    def generate(self, n: int, batch_size: int = 32) -> np.ndarray:
        if self.G is None:
            logger.warning("StyleGAN2: not trained, returning noise")
            return np.random.uniform(0, 1, (n, self.channels,
                                            self.image_size, self.image_size)).astype(np.float32)
        images = []
        with torch.no_grad():
            for start in range(0, n, batch_size):
                bs = min(batch_size, n - start)
                z = torch.randn(bs, self.latent_dim, device=DEVICE)
                img = self.G(z)
                img = (img / 2 + 0.5).clamp(0, 1)
                images.append(img.cpu().numpy())
        return np.concatenate(images, axis=0)


class _StyleGenerator(nn.Module):
    """Mapping Network → Synthesis blocks."""
    def __init__(self, latent_dim: int, channels: int, image_size: int):
        super().__init__()
        self.init_size = image_size // 4
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 512 * self.init_size * self.init_size),
        )
        self.main = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, channels, 3, 1, 1), nn.Tanh(),
        )

    def forward(self, z):
        out = self.fc(z)
        out = out.view(out.size(0), 512, self.init_size, self.init_size)
        return self.main(out)


class _StyleDiscriminator(nn.Module):
    """Patch-based discriminator."""
    def __init__(self, channels: int, image_size: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(channels, 64, 3, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 3, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1),
        )

    def forward(self, x):
        return self.main(x)


# ═══════════════════════════════════════════════════════════════════════════
# Image Classifiers
# ═══════════════════════════════════════════════════════════════════════════

def create_cnn_classifier(arch: str, n_classes: int, in_channels: int = 3):
    """Create classifier: supports resnet18, efficientnet_b0, vit_tiny."""
    if arch == "resnet18":
        model = models.resnet18(weights=None, num_classes=n_classes)
        if in_channels != 3:
            model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2,
                                    padding=3, bias=False)
    elif arch == "efficientnet_b0":
        try:
            model = models.efficientnet_b0(weights=None, num_classes=n_classes)
        except AttributeError:
            logger.info("efficientnet_b0 not in torchvision, using timm")
            if HAS_TIMM:
                model = timm.create_model("efficientnet_b0", pretrained=False,
                                          num_classes=n_classes, in_chans=in_channels)
            else:
                raise RuntimeError("efficientnet_b0 requires torchvision>=0.13 or timm")
    elif arch == "vit_tiny":
        # Handle both torchvision and timm
        try:
            from torchvision.models.vision_transformer import vit_b_16
            model = vit_b_16(weights=None, num_classes=n_classes, image_size=32)
        except (ImportError, AttributeError):
            if HAS_TIMM:
                model = timm.create_model("vit_tiny_patch16_224", pretrained=False,
                                          num_classes=n_classes, img_size=32)
            else:
                # Fallback: small CNN
                logger.info("ViT unavailable → using SmallCNN fallback")
                model = _SmallCNN(n_classes, in_channels)
    else:
        model = models.resnet18(weights=None, num_classes=n_classes)
    return model.to(DEVICE)


class _SmallCNN(nn.Module):
    """Small CNN fallback when ViT/EfficientNet unavailable."""
    def __init__(self, n_classes: int, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, n_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def train_image_classifier(X_train: np.ndarray, y_train: np.ndarray,
                           n_classes: int, arch: str = "resnet18",
                           epochs: int = SMALL_EPOCHS,
                           batch_size: int = 32) -> nn.Module:
    """Train an image classifier."""
    in_channels = X_train.shape[1]
    model = create_cnn_classifier(arch, n_classes, in_channels)

    # Data augmentation
    train_tform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(X_train.shape[2], padding=4),
        transforms.Normalize(mean=[0.485, 0.456, 0.406] if in_channels == 3
                             else [0.5] * in_channels,
                             std=[0.229, 0.224, 0.225] if in_channels == 3
                             else [0.5] * in_channels),
    ])

    ds = ImageTensorDataset(X_train, y_train, transform=train_tform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    model.train()
    for epoch in range(epochs):
        total_loss, correct, total = 0, 0, 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)
        scheduler.step()
        if epoch % max(1, epochs // 5) == 0:
            logger.debug(f"[{arch}] Epoch {epoch}/{epochs} acc={100*correct/total:.1f}%")

    model.eval()
    return model


def predict_image_classifier(model: nn.Module, X_test: np.ndarray,
                             batch_size: int = 64) -> np.ndarray:
    """Predict labels for image data."""
    test_tform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406] if X_test.shape[1] == 3
        else [0.5] * X_test.shape[1],
        std=[0.229, 0.224, 0.225] if X_test.shape[1] == 3
        else [0.5] * X_test.shape[1],
    )

    ds = ImageTensorDataset(X_test, np.zeros(len(X_test), dtype=np.int64),
                            transform=test_tform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    predictions = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(1).cpu().numpy()
            predictions.extend(preds)
    return np.array(predictions)


# ═══════════════════════════════════════════════════════════════════════════
# Generator Registry
# ═══════════════════════════════════════════════════════════════════════════

def create_image_generator(gen_name: str, image_size: int, channels: int):
    """Create an image generator instance."""
    if gen_name == "ddpm":
        return DDPMGenerator(image_size=image_size, channels=channels)
    elif gen_name == "latent_diffusion":
        return LatentDiffusionGenerator(image_size=image_size, channels=channels)
    elif gen_name == "stylegan2":
        return StyleGAN2SimpleGenerator(image_size=image_size, channels=channels)
    else:
        raise ValueError(f"Unknown image generator: {gen_name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main Image Experiment
# ═══════════════════════════════════════════════════════════════════════════

def run_image_experiment(dataset: str, generator_name: str,
                         classifier_name: str, n_G: int,
                         small: bool = False,
                         inference_steps: int = None,
                         X_tr: np.ndarray = None, y_tr: np.ndarray = None,
                         X_te: np.ndarray = None, y_te: np.ndarray = None,
                         gen: object = None) -> Dict:
    """
    Run a full image experiment.
    
    Args:
        inference_steps: Number of DDPM denoising steps (default: 1000,
                        fewer = faster generation at lower quality)
        gen: Pre-trained generator (train-once-many pattern)
    """
    cfg = DATASET_CONFIGS[dataset]
    
    if X_tr is None:
        X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)

    # 1) Create and train generator (if not provided)
    if gen is None:
        gen = create_image_generator(generator_name, cfg.image_size[0], cfg.channels)
        gen.fit(X_tr, y_tr)

    # 2) Generate synthetic images (with inference_steps if DDPM)
    if inference_steps is not None and hasattr(gen, 'generate'):
        import inspect
        sig = inspect.signature(gen.generate)
        if 'num_inference_steps' in sig.parameters:
            X_syn = gen.generate(n_G, num_inference_steps=inference_steps)
        else:
            X_syn = gen.generate(n_G)
    else:
        X_syn = gen.generate(n_G)
    
    # Assign labels proportionally
    unique_lbls, counts = np.unique(y_tr, return_counts=True)
    probs = counts / counts.sum()
    y_syn = np.random.choice(unique_lbls, size=n_G, p=probs)

    # 3) Train classifier on real data
    cls_model = train_image_classifier(X_tr, y_tr, cfg.n_classes,
                                       arch=classifier_name)
    y_pred_real = predict_image_classifier(cls_model, X_te)

    # 4) Train classifier on synthetic data
    cls_syn_model = train_image_classifier(X_syn, y_syn, cfg.n_classes,
                                           arch=classifier_name)
    y_pred_syn = predict_image_classifier(cls_syn_model, X_te)

    # 5) Compute metrics
    result = compute_experiment_result(
        y_te, y_pred_real, y_pred_syn,
        cfg.n_classes, "image", generator_name, classifier_name, dataset, n_G
    )

    # 6) Modality-specific metrics
    result["fid"] = round(compute_fid(X_te, X_syn), 2)
    result["d_phi"] = round(
        compute_perceptual_distance(X_te[:min(500, len(X_te))],
                                    X_syn[:min(500, len(X_syn))]), 4)
    result["w1_distance"] = round(
        compute_sliced_wasserstein(
            X_tr[:min(1000, len(X_tr))].reshape(min(1000, len(X_tr)), -1),
            X_syn[:min(1000, len(X_syn))].reshape(min(1000, len(X_syn)), -1)),
        4)

    logger.info(f"[Image] {dataset}/{generator_name}/{classifier_name} "
                f"nG={n_G}: MAE={result['mae_pp']}pp, FID={result['fid']}")

    return result


def run_image_batch(dataset: str, generator_name: str,
                    classifier_names: List[str], n_G_values: List[int],
                    small: bool = False) -> List[Dict]:
    """Train image generator ONCE, evaluate at all (classifier × n_G) combos."""
    cfg = DATASET_CONFIGS[dataset]
    X_tr, y_tr, X_te, y_te, meta = load_dataset(dataset, small=small)

    gen = create_image_generator(generator_name, cfg.image_size[0], cfg.channels)
    gen.fit(X_tr, y_tr)

    results = []
    for cls_name in classifier_names:
        for n_G in n_G_values:
            try:
                r = run_image_experiment(
                    dataset, generator_name, cls_name, n_G,
                    X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te, gen=gen
                )
                results.append(r)
            except Exception as e:
                logger.error(f"[Image] FAILED {dataset}/{generator_name}/{cls_name}/nG={n_G}: {e}")

    return results


def run_image_all(datasets: List[str] = None, n_G_values: List[int] = None,
                  small: bool = False) -> List[Dict]:
    """Run all image experiments using train-once-sample-many pattern."""
    from .config import GENERATORS

    if datasets is None: datasets = ["cifar10"]
    if n_G_values is None: n_G_values = [1000] if small else [500, 1000, 3000, 5000, 10000]

    results = []
    for dataset in datasets:
        classifiers = ["resnet18", "vit_tiny", "rbf_svm"]  # paper Table 2
        for gen_name in GENERATORS["image"]:
            if small and gen_name != "ddpm":
                continue
            try:
                batch_results = run_image_batch(dataset, gen_name, classifiers, n_G_values, small)
                results.extend(batch_results)
            except Exception as e:
                logger.error(f"[Image] FAILED batch {dataset}/{gen_name}: {e}")
