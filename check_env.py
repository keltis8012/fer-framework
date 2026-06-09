"""
=============================================================================
Environment Check — Verify all dependencies and data are ready
=============================================================================
Run before any experiments:
    python check_env.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def check_python():
    print(f"[OK] Python {sys.version.split()[0]}")

def check_pytorch():
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"[OK] PyTorch {torch.__version__} | CUDA: {cuda}")
        if cuda:
            print(f"  GPU: {torch.cuda.get_device_name(0)} "
                  f"({torch.cuda.get_device_properties(0).total_mem/1e9:.1f} GB)")
        return True
    except ImportError:
        print("[FAIL] PyTorch not installed! pip install torch")
        return False

def check_dependencies():
    deps = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "xgboost": "xgboost",
        "transformers": "transformers",
        "sentence_transformers": "sentence-transformers",
        "diffusers": "diffusers",
        "torchvision": "torchvision",
        "sdv": "sdv",
        "sktime": "sktime",
        "ot": "POT",
        "cleanfid": "clean-fid",
    }
    ok = True
    for mod, pkg in deps.items():
        try:
            __import__(mod.split('.')[0])
            print(f"[OK] {pkg}")
        except ImportError:
            print(f"[FAIL] {pkg} NOT installed  →  pip install {pkg}")
            ok = False
    return ok

def check_datasets():
    from lib.config import DATASET_CONFIGS
    ok = True
    for name, cfg in DATASET_CONFIGS.items():
        if cfg.path.exists():
            n_files = len(list(cfg.path.rglob("*")))
            print(f"[OK] {name}: {cfg.path} ({n_files} files)")
        else:
            print(f"[FAIL] {name}: MISSING — expected at {cfg.path}")
            ok = False
    return ok

def check_disk():
    import shutil
    total, used, free = shutil.disk_usage(Path(__file__).parent)
    free_gb = free / (1024**3)
    status = "[OK]" if free_gb > 10 else "[WARN]"
    print(f"{status} Disk free: {free_gb:.1f} GB")

def main():
    print("=" * 60)
    print("ML Paper Experiments — Environment Check")
    print("=" * 60)

    check_python()
    torch_ok = check_pytorch()
    deps_ok = check_dependencies()
    data_ok = check_datasets()
    check_disk()

    print("\n" + "=" * 60)
    if torch_ok and deps_ok and data_ok:
        print("[OK] All checks passed! Ready to run:")
        print("  python run_small.py       # Validation run (~10 min)")
        print("  python run_full.py        # Full pipeline")
    else:
        print("[FAIL] Some checks failed. Fix issues above first.")
        print("  pip install -r requirements.txt")
    print("=" * 60)

if __name__ == "__main__":
    main()
