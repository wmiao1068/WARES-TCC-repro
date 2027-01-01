"""Single-thread per-step latency of RPES (seed 0 gen 225) vs ReservePool-Joint. One process, BLAS threads
pinned to 1, run on an otherwise idle machine. Times only the policy call (features + scoring + argmax; RPJ: its scoring),
not the simulator step. 3 streams per pool on val40 (16 machines), valm32 (32 machines), sipht (16 machines).
  OMP_NUM_THREADS=1 ... PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python .../ablations/latency_rpes.py -> ablations/latency_rpes.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common_rsv as CR, reserve_pool_sim as RS, rsv_baselines as RB, policy_rsv as PR
P = PR.unpack(np.load(HERE.parent / "es" / "theta_seed0_c_gen225.npy")); out = {}
for su in ("val40", "valm32", "sipht"):
    for lab in ("RPES", "RPJ"):
        T = []; NP = []
        for c, d in ((0, 0), (2, 1), (4, 2)):
            spec, pf, noise, alpha = CR.make_spec(su, c, d); s = RS.rsv_sim(spec, pf, noise, alpha); s.reset(); pol = RB.rpj(0.5, 1.0)
            while not s.done:
                t0 = time.perf_counter(); a = PR.decision(s, P) if lab == "RPES" else pol(s); T.append(time.perf_counter() - t0); RS.apply(s, a)
        T = np.array(T) * 1e3
        out[f"{su}/{lab}"] = dict(n=len(T), mean_ms=float(T.mean()), median_ms=float(np.median(T)), p95_ms=float(np.percentile(T, 95)), max_ms=float(T.max()))
        print(su, lab, {k: round(v, 3) for k, v in out[f"{su}/{lab}"].items()}, flush=True)
(HERE / "latency_rpes.json").write_text(json.dumps(out, indent=1))
