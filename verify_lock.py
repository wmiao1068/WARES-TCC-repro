"""Verify the sealed v5 test set without running any scheduler: SHA256 lock of manifest_test_v5.json, SHA256 of every
test DAG and of the eight locked source files, and the reconstruction fingerprint of all 84 test streams.
  python verify_lock.py"""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("RSV_RHO", "ref")
sys.path[:0] = [str(ROOT / "results/tcc_v5"), str(ROOT / "results/tcc_v5_probe/pool_es_rsv"), str(ROOT)]
SV = importlib.import_module("sealed_v5")

# Manifest lock, DAG hashes and code hashes (aborts on mismatch)
M = SV.load_sealed()
S = SV.install(M)
bad = []
for k, r in S.items():
    built = SV.build(r)
    if SV.fingerprint(built[0], built[2], built[3]) != r["fingerprint"]:
        bad.append(k)
assert not bad, f"stream fingerprint mismatch: {bad[:5]}"
print(f"OK: manifest SHA256 lock, test-DAG hashes, {len(M['code_sha256'])} locked code hashes "
      f"and {len(S)} stream fingerprints verified")
