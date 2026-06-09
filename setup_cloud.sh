#!/usr/bin/env bash
# =============================================================================
# Cloud Deployment Script — AutoDL / UCloud / GPU Instances
# =============================================================================
# Usage:  bash setup_cloud.sh
# After:  python run_full.py --tiers 1 2 3 4
# =============================================================================
set -e

echo "============================================"
echo " ML Experiments — Cloud Setup"
echo "============================================"

# --- 0. Detect environment ------------------------------------------------
echo ""
echo "[0/5] Detecting environment..."

# Check CUDA
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
    CUDA_VERSION=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9.]+" 2>/dev/null || echo "unknown")
    echo "  CUDA version: $CUDA_VERSION"
else
    echo "  WARNING: nvidia-smi not found — running CPU-only"
    CUDA_VERSION="cpu"
fi

# Check python
PYTHON=$(command -v python3 || command -v python)
echo "  Python: $($PYTHON --version 2>&1)"

# --- 1. CUDA PyTorch ------------------------------------------------------
echo ""
echo "[1/5] Installing PyTorch..."

if echo "$CUDA_VERSION" | grep -q "^12" ; then
    echo "  Installing PyTorch 2.5+ with CUDA 12.1 support..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
elif echo "$CUDA_VERSION" | grep -q "^11" ; then
    echo "  Installing PyTorch 2.1 with CUDA 11.8 support..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
else
    echo "  Installing PyTorch CPU-only..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

# --- 2. Core dependencies -------------------------------------------------
echo ""
echo "[2/5] Installing Python packages..."
pip install -r requirements.txt

# --- 3. Dataset paths -----------------------------------------------------
echo ""
echo "[3/5] Configuring dataset paths..."

# AutoDL public dataset mount points (adjust if using custom)
AUTODL_TMP="/root/autodl-tmp"
AUTODL_FS="/root/autodl-fs"

# Link pre-downloaded datasets if on AutoDL
if [ -d "$AUTODL_TMP" ]; then
    echo "  AutoDL detected — checking public datasets..."

    # ImageNet-100 (AutoDL public dataset name may vary)
    for IMG_PATH in \
        "$AUTODL_TMP/imagenet100" \
        "$AUTODL_FS/imagenet100" \
        "$AUTODL_TMP/ImageNet-100" \
        "/root/.cache/huggingface/datasets/imagenet-100"; do
        if [ -d "$IMG_PATH/train" ]; then
            echo "  Found ImageNet-100 at: $IMG_PATH"
            # Symlink or update config path
            mkdir -p datasets/imagenet100
            ln -sfn "$IMG_PATH/train" datasets/imagenet100/train 2>/dev/null || true
            ln -sfn "$IMG_PATH/val"   datasets/imagenet100/val   2>/dev/null || true
            break
        fi
    done

    echo "  Available datasets on AutoDL:"
    ls "$AUTODL_TMP/" 2>/dev/null || echo "  (none mounted)"
fi

# --- 4. Verify environment ------------------------------------------------
echo ""
echo "[4/5] Verifying installation..."
$PYTHON check_env.py 2>&1 || echo "  (check_env.py ran with warnings — may be OK)"

# --- 5. Create results dir ------------------------------------------------
echo ""
echo "[5/5] Creating output directories..."
mkdir -p experiments/results experiments/checkpoints

echo ""
echo "============================================"
echo " Setup complete! Next steps:"
echo ""
echo "  # Quick smoke test (5 min):"
echo "  python test_smoke.py"
echo ""
echo "  # Tier 1-2 (Tabular+Text+TS+Image, ~4-6h):"
echo "  python run_full.py --tiers 1 2"
echo ""
echo "  # Full run (all tiers, ~15-30h on A100):"
echo "  nohup python run_full.py --tiers 1 2 3 4 > run.log 2>&1 &"
echo ""
echo "  # Monitor:"
echo "  tail -f experiments/results/experiments.log"
echo "============================================"
