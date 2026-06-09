"""
=============================================================================
SMALL-SCALE VALIDATION RUNNER
=============================================================================
Purpose: Verify the entire pipeline works end-to-end with minimal data.
Runs one (dataset, generator, classifier, n_G) combo per modality.
Target: ~10-30 minutes on CPU, produces preliminary results.

Usage:
    cd experiments
    pip install -r requirements.txt  # first time
    python run_small.py              # run all modalities
    python run_small.py --tabular    # tabular only
    python run_small.py --text       # text only
    python run_small.py --image      # image only (needs GPU)
    python run_small.py --timeseries # time series only
"""
import argparse
import sys
import time
import json
import os
from pathlib import Path

# ── Aggressive SSL bypass for corporate firewalls ──
# Must run BEFORE any library imports that create HTTP sessions
import ssl
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["HF_HUB_ENABLE_FILE_TRANSFER"] = "1"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["SSL_CERT_FILE"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"  # Force local cache (no download)
ssl._create_default_https_context = ssl._create_unverified_context

# Patch urllib3 (used by requests, which huggingface_hub/httpx may use)
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except ImportError:
    pass

# Patch requests session defaults
try:
    import requests
    requests.packages.urllib3.disable_warnings()
    # Override default session verify
    _old_request = requests.Session.request
    def _patched_request(self, method, url, **kwargs):
        kwargs.setdefault('verify', False)
        return _old_request(self, method, url, **kwargs)
    requests.Session.request = _patched_request
except ImportError:
    pass

# Patch httpx (used by newer huggingface_hub)
try:
    import httpx
    _old_client_init = httpx.Client.__init__
    def _patched_client_init(self, *args, **kwargs):
        kwargs.setdefault('verify', False)
        _old_client_init(self, *args, **kwargs)
    httpx.Client.__init__ = _patched_client_init
except ImportError:
    pass

# Add parent to path so imports work
sys.path.insert(0, str(Path(__file__).parent))

from lib.config import (logger, RESULTS, SEED, DATASET_CONFIGS,
                        SMALL_GENERATOR_SAMPLES)
from lib.tables import save_results, save_incremental, finalize_results

# ===========================================================================
# Small Validation: One config per modality
# ===========================================================================

def run_small_tabular():
    """Tabular: Adult + CTGAN + XGBoost, n_G = 1000"""
    from lib.tabular import run_tabular_experiment

    logger.info("=" * 60)
    logger.info("TABULAR — Small Validation")
    logger.info("=" * 60)

    results = []
    configs = [
        ("adult", "ctgan", "xgboost"),
        ("adult", "tvae", "mlp"),
    ]

    for dataset, gen, cls in configs:
        logger.info(f"\n>>> {dataset} / {gen} / {cls}")
        try:
            r = run_tabular_experiment(dataset, gen, cls,
                                       SMALL_GENERATOR_SAMPLES, small=True)
            results.append(r)
            save_incremental(r, run_tag="small_tabular")
            logger.info(f"  OK MAE = {r['mae_pp']} pp, Real Acc = {r['real_accuracy']}%")
        except Exception as e:
            logger.error(f"  FAIL FAILED: {e}")

    return results


def run_small_text():
    """Text: AG News + GPT2 + DistilBERT, n_G = 500"""
    from lib.text import run_text_experiment

    logger.info("=" * 60)
    logger.info("TEXT — Small Validation")
    logger.info("=" * 60)

    results = []
    configs = [
        ("ag_news", "gpt2", "distilbert"),
    ]

    for dataset, gen, cls in configs:
        logger.info(f"\n>>> {dataset} / {gen} / {cls}")
        try:
            r = run_text_experiment(dataset, gen, cls,
                                    SMALL_GENERATOR_SAMPLES, small=True)
            results.append(r)
            save_incremental(r, run_tag="small_text")
            logger.info(f"  OK MAE = {r['mae_pp']} pp, Δn = {r.get('delta_n','N/A')}")
        except Exception as e:
            logger.error(f"  FAIL FAILED: {e}")

    return results


def run_small_image():
    """Image: CIFAR-10 + DDPM + ResNet18, n_G = 500"""
    from lib.image import run_image_experiment

    logger.info("=" * 60)
    logger.info("IMAGE — Small Validation")
    logger.info("=" * 60)
    logger.warning("Image DDPM training is GPU-intensive! "
                   "On CPU this may take 30+ min for 5 epochs.")

    results = []
    configs = [
        ("cifar10", "ddpm", "resnet18"),
    ]

    for dataset, gen, cls in configs:
        logger.info(f"\n>>> {dataset} / {gen} / {cls}")
        try:
            r = run_image_experiment(dataset, gen, cls,
                                     SMALL_GENERATOR_SAMPLES, small=True)
            results.append(r)
            save_incremental(r, run_tag="small_image")
            logger.info(f"  OK MAE = {r['mae_pp']} pp, FID = {r.get('fid','N/A')}")
        except Exception as e:
            logger.error(f"  FAIL FAILED: {e}")

    return results


def run_small_timeseries():
    """Time Series: ECG200 + TimeGAN + LSTM, n_G = 1000"""
    from lib.timeseries import run_ts_experiment

    logger.info("=" * 60)
    logger.info("TIME SERIES — Small Validation")
    logger.info("=" * 60)

    results = []
    configs = [
        ("ecg200", "timegan", "lstm"),
        ("ecg200", "timevae", "tcn"),
    ]

    for dataset, gen, cls in configs:
        logger.info(f"\n>>> {dataset} / {gen} / {cls}")
        try:
            r = run_ts_experiment(dataset, gen, cls,
                                  SMALL_GENERATOR_SAMPLES, small=True)
            results.append(r)
            save_incremental(r, run_tag="small_timeseries")
            logger.info(f"  OK MAE = {r['mae_pp']} pp, d_acf = {r.get('d_acf','N/A')}")
        except Exception as e:
            logger.error(f"  FAIL FAILED: {e}")

    return results


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Small-scale validation of ML paper experiment pipeline")
    parser.add_argument("--all", action="store_true", default=True,
                        help="Run all modalities (default)")
    parser.add_argument("--tabular", action="store_true",
                        help="Run tabular experiments only")
    parser.add_argument("--text", action="store_true",
                        help="Run text experiments only")
    parser.add_argument("--image", action="store_true",
                        help="Run image experiments only")
    parser.add_argument("--timeseries", action="store_true",
                        help="Run time series experiments only")
    parser.add_argument("--skip-tables", action="store_true",
                        help="Skip table generation")
    args = parser.parse_args()

    run_all = not (args.tabular or args.text or args.image or args.timeseries)
    all_results = []
    start_time = time.time()

    logger.info("+==========================================================+")
    logger.info("|   ML Paper — Small-Scale Validation Pipeline             |")
    logger.info("|   验证代码可行性 → 确认链路正确 → 云上扩展              |")
    logger.info("+==========================================================+")

    # Clear old checkpoint for fresh run
    from lib.tables import CHECKPOINT_FILE
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

    try:
        if run_all or args.tabular:
            all_results.extend(run_small_tabular())

        if run_all or args.text:
            all_results.extend(run_small_text())

        if run_all or args.image:
            all_results.extend(run_small_image())

        if run_all or args.timeseries:
            all_results.extend(run_small_timeseries())

    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)

    # Save results
    elapsed = time.time() - start_time
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Total time: {elapsed:.1f}s")
    logger.info(f"Completed experiments: {len(all_results)}")

    if all_results:
        if not args.skip_tables:
            from lib.tables import generate_all_tables
            generate_all_tables(all_results, n_G=SMALL_GENERATOR_SAMPLES)
            logger.info(f"Tables saved to {RESULTS}/")

        # Print key results
        logger.info("\n--- Quick Summary ---")
        for r in all_results:
            logger.info(f"  {r['modality']:12s} | {r['generator']:10s} | "
                        f"{r['classifier']:12s} | {r['dataset']:12s} | "
                        f"MAE={r['mae_pp']:.2f}pp | "
                        f"RealAcc={r['real_accuracy']:.1f}%")
    else:
        logger.error("No results generated! Check error messages above.")
        return 1

    logger.info(f"\nOK Validation complete. Results saved to {RESULTS}/")
    logger.info("  Next: review results, then run `python run_full.py` on cloud")
    return 0


if __name__ == "__main__":
    sys.exit(main())
