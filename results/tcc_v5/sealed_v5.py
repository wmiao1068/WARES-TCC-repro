"""v5 sealed test set: shared reconstruction code (2026-11-29). Used by build_manifest_v5.py (to write the manifest) and by
eval_sealed_v5.py (read-only evaluation). Nothing here is tuned; every evaluation verifies the SHA256 lock of
manifest_test_v5.json and the per-stream reconstruction fingerprint before any method runs.

Suites (6 cells, cell c -> sigma (0.0, 0.2)[c % 2], so sigma 0 / 0.2 half each; W = 40 workflows per stream, first 20 %
unscored, uniform-grid preferences, ALPHAS deadline factors, calibrated 2-state MMPP bursts, asymmetric cold start
K_EDGE 1 / K_CLOUD 3 of the ReservePoolSim):
  test_m16    16 machines, 6 x 5 = 30 streams, pool = 48 fresh known-family DAGs (4 families x 50/100/200 x 4)
  test_m32    32 machines, 6 x 3 = 18 streams, same pool (zero-shot scale)
  test_sipht  16 machines, 6 x 3 = 18 streams, pool = 12 fresh SIPHT DAGs (unseen family, disjoint from sipht_dev)
  test_trace  16 machines, 6 x 3 = 18 streams, known-family pool, arrival times replayed from a real production trace
              (stored verbatim in the manifest), scaled to the same mean load as test_m16
Seed namespace: seed = 5_000_000_000 + 1_000_000 * suite_idx + 1000 * c + d; derived generators default_rng(seed) (stream),
default_rng(10_000 + seed) (noise), default_rng(55_000 + seed) (deadline factors) are all > 5e9 and therefore disjoint from
every integer seed used by train (< 2^30 + 1e5), dev_mix / val / sipht_dev (< 1e5) and the v4 sealed suites (< 1e5)."""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; PR = ROOT / "results/tcc_v5_probe/pool_es_rsv"
for p in (PR, PR / "ablations"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import common_rsv as CR                                # noqa: E402  (registers the SIPHT image family at import)
from cloud_stream_v4 import draw_stream_noise          # noqa: E402

C = CR.C
MANIFEST = HERE / "manifest_test_v5.json"; LOCK = HERE / "manifest_test_v5.json.sha256"; DAGS = HERE / "dags"
SEED0 = 5_000_000_000
SUITES = {"test_m16": (1, 16, 5, "known"), "test_m32": (2, 32, 3, "known"), "test_sipht": (3, 16, 3, "sipht"), "test_trace": (4, 16, 3, "known")}
N_WF = 40
CODE = ["results/tcc_v5/sealed_v5.py", "results/tcc_v5/build_manifest_v5.py", "results/tcc_v5/gen_test_dags_v5.py",
        "results/tcc_v5_probe/route1/cloud_stream_v5.py", "cloud_stream_v4.py", "results/tcc_v5_probe/pool_es_rsv/common_rsv.py",
        "results/tcc_v5_probe/pool_es/common.py", "results/tcc_v5_probe/pool_es_rsv/reserve_pool_sim.py"]
_POOL = {}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pool(kind):
    if kind not in _POOL:
        from cloud_env_v3 import load_dax
        m = json.loads((DAGS / "manifest_dags_v5.json").read_text())
        _POOL[kind] = [load_dax(str(DAGS / r["dax_path"]), r["family"], r["record_id"]) for r in m["records"]
                       if (r["family"] == "SIPHT") == (kind == "sipht")]
    return _POOL[kind]


def stream_list():
    return [dict(suite=su, cell=c, d=d, sigma=float(C.CELLS_SIGMA[c % 2]), machines=m, pool=pk, n=N_WF, seed=SEED0 + 1_000_000 * idx + 1000 * c + d)
            for su, (idx, m, k, pk) in SUITES.items() for c in range(C.N_CELLS) for d in range(k)]


def build(rec):
    """(spec, pf, noise, alpha) of one manifest stream record. test_trace: the MMPP arrival times of make_bursty_stream are
    replaced by the stored trace arrivals (workflows, preferences, noise, deadline factors still from the stream seed)."""
    seed, pf = int(rec["seed"]), C.platform(int(rec["machines"]))
    spec = C.make_bursty_stream(pool(rec["pool"]), pf, seed, n=int(rec["n"]))
    if "arrivals" in rec:
        a = np.asarray(rec["arrivals"], float); assert len(a) == len(spec.workflows) and a[0] == 0.0 and np.all(np.diff(a) >= 0)
        spec.arrivals = a; spec.burst_state = np.full(len(a), -1)
    noise = draw_stream_noise(spec, float(rec["sigma"]), seed)
    alpha = np.random.default_rng(55_000 + seed).choice(C.ALPHAS, size=len(spec.workflows))
    return spec, pf, noise, alpha


def fingerprint(spec, noise, alpha):
    h = hashlib.sha256()
    h.update("|".join(w.name for w in spec.workflows).encode()); h.update(np.round(spec.arrivals, 9).tobytes())
    h.update(np.asarray(spec.w1, float).tobytes()); h.update(np.asarray(spec.scored, bool).tobytes()); h.update(np.asarray(alpha, float).tobytes())
    for xi, ze, zx in noise: h.update(np.round(xi, 12).tobytes()); h.update(np.round(zx, 12).tobytes()); h.update(np.round(np.array(sorted(ze.values())), 12).tobytes())
    return h.hexdigest()


def load_sealed():
    """Verify the SHA256 lock, then every stream's reconstruction fingerprint; returns the manifest dict."""
    assert sha(MANIFEST) == LOCK.read_text().split()[0], "manifest_test_v5.json does not match its SHA256 lock"
    M = json.loads(MANIFEST.read_text())
    assert sha(DAGS / "manifest_dags_v5.json") == M["dags"]["manifest_sha256"]
    drift = [f for f, h in M["code_sha256"].items() if sha(ROOT / f) != h]
    assert not drift, f"stream-construction code changed since sealing: {drift}"
    for r in json.loads((DAGS / "manifest_dags_v5.json").read_text())["records"]: assert sha(DAGS / r["dax_path"]) == r["sha256"], r["record_id"]
    return M


def install(M):
    """Route CR.make_spec / CR.suite_jobs for the v5 suite names to the manifest (before forking workers), so the existing
    baseline runner (rsv_baselines.job) and policy runners work unchanged."""
    S = {(r["suite"], r["cell"], r["d"]): r for r in M["streams"]}; old_make, old_jobs = CR.make_spec, CR.suite_jobs
    CR.make_spec = lambda su, c, d: build(S[(su, c, d)]) if su in SUITES else old_make(su, c, d)
    CR.suite_jobs = lambda su: sorted([k for k in S if k[0] == su]) if su in SUITES else old_jobs(su)
    return S
