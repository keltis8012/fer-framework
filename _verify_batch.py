"""Quick validation: train-once-sample-many batch mode (small, no image)."""
import os, ssl, sys
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'
os.environ['HF_HUB_ENABLE_FILE_TRANSFER'] = '1'
os.environ['JOBLIB_MULTIPROCESSING'] = '0'
ssl._create_default_https_context = ssl._create_unverified_context
sys.path.insert(0, '.')

ok = 0
fail = 0

# Test 1: Tabular batch (small mode: 1600 rows, 5 epochs)
print('=== TABULAR BATCH (small) ===')
from lib.tabular import run_tabular_batch
try:
    results = run_tabular_batch('adult', 'ctgan', ['xgboost', 'mlp'], [500, 1000], small=True)
    print(f'OK: {len(results)} results')
    print(f'  Sample keys: {list(results[0].keys())}')
    ok += len(results)
except Exception as e:
    print(f'FAIL: {e}')
    fail += 1

# Test 2: TS batch (small)
print()
print('=== TIMESERIES BATCH (small) ===')
from lib.timeseries import run_ts_batch
try:
    results = run_ts_batch('ecg200', 'timegan', ['lstm', 'tcn'], [500, 1000], small=True)
    print(f'OK: {len(results)} results')
    print(f'  Sample keys: {list(results[0].keys())}')
    ok += len(results)
except Exception as e:
    print(f'FAIL: {e}')
    fail += 1

print()
print(f'=== SUMMARY: {ok} results, {fail} failures ===')
