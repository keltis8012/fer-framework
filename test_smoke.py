#!/usr/bin/env python3
"""
Smoke test: 4 modalities × 1 generator × 1 classifier, small data.
Validates the full pipeline works end-to-end before full-scale cloud run.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os, ssl, json, time

os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
ssl._create_default_https_context = ssl._create_unverified_context

from lib.config import RESULTS, logger, DEVICE

TESTS = [
    # (modality, dataset, generator, classifier, n_G, desc)
    ("tabular",     "adult",    "ctgan",   "xgboost",    500,  "Tabular: CTGAN→XGBoost"),
    ("tabular",     "covertype","tvae",    "mlp",        500,  "Tabular: TVAE→MLP"),
    ("time_series", "ecg200",   "timegan", "lstm",       None, "TS: TimeGAN→LSTM"),
    ("text",        "ag_news",  "gpt2",    "distilbert", 200,  "Text: GPT-2→DistilBERT"),
    ("image",       "cifar10",  "ddpm",    "resnet18",   200,  "Image: DDPM→ResNet18"),
]

def run_smoke():
    results = []
    passed, failed = 0, 0
    t0 = time.time()

    for modality, dataset, gen, cls, nG, desc in TESTS:
        logger.info(f"\n{'='*60}\n  SMOKE: {desc}\n{'='*60}")
        try:
            if modality == "tabular":
                from lib.tabular import run_tabular_experiment
                r = run_tabular_experiment(dataset, gen, cls, nG, small=True)
            elif modality == "text":
                from lib.text import run_text_experiment
                r = run_text_experiment(dataset, gen, cls, nG, small=True, temperature=0.7)
            elif modality == "image":
                from lib.image import run_image_experiment
                r = run_image_experiment(dataset, gen, cls, nG, small=True)
            elif modality == "time_series":
                from lib.timeseries import run_ts_experiment
                r = run_ts_experiment(dataset, gen, cls, nG or 200, small=True)
            else:
                logger.error(f"Unknown modality: {modality}")
                continue

            mae = r.get("mae_pp", "N/A")
            logger.info(f"  [PASS] PASS: {desc} | MAE={mae}pp")
            r["desc"] = desc
            results.append(r)
            passed += 1

        except Exception as e:
            logger.error(f"  [FAIL] FAIL: {desc}")
            logger.error(f"     {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
            results.append({"desc": desc, "status": "FAIL", "error": str(e)})

    elapsed = time.time() - t0
    logger.info(f"\n{'='*60}")
    logger.info(f"SMOKE COMPLETE: {passed}/{len(TESTS)} passed, {failed} failed")
    logger.info(f"Elapsed: {elapsed:.1f}s")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"{'='*60}")

    # Save
    out_path = RESULTS / "smoke_test.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results → {out_path}")

    # Summary table
    print(f"\n{'Test':<45} {'Status':>8} {'MAE':>10}")
    print("-" * 65)
    for r in results:
        status = "[PASS] PASS" if r.get("status") != "FAIL" else "[FAIL] FAIL"
        mae = r.get("mae_pp", r.get("error", "?"))
        if isinstance(mae, float):
            mae = f"{mae:.2f}pp"
        print(f"{r.get('desc','?')[:44]:<45} {status:>8} {str(mae):>10}")

    return passed == len(TESTS)


if __name__ == "__main__":
    success = run_smoke()
    sys.exit(0 if success else 1)
