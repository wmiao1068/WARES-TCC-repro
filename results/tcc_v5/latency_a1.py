"""Single-thread per-step latency of the v5 main method A1 (NoPrior ReservePool-ES, logit = MLP(x); seed 0 gen 225),
with RPES (+Prior, seed 0 gen 225) and ReservePool-Joint re-timed in the same process for comparability.
Same protocol as tcc_v5_probe/pool_es_rsv/ablations/latency_rpes.py: one process, BLAS threads pinned to 1, otherwise idle
machine, times only the policy call (features + scoring + argmax; RPJ: its scoring), not the simulator step; 3 streams per
pool (cells/streams (0,0), (2,1), (4,2)) on val40 (16 machines), valm32 (32 machines), sipht (16 machines). RSV_RHO=ref.
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/latency_a1.py -> results/tcc_v5/latency_a1.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; PR_DIR = HERE.parent / "tcc_v5_probe/pool_es_rsv"; sys.path[:0] = [str(PR_DIR), str(PR_DIR / "ablations")]
import common_rsv as CR, reserve_pool_sim as RS, rsv_baselines as RB, policy_abl as PA
assert CR.RHO_MODE == "ref"
TH = {"A1": PR_DIR / "ablations/es/theta_noprior_seed0_gen225.npy", "RPES": PR_DIR / "es/theta_seed0_c_gen225.npy"}
MODE = {"A1": "noprior", "RPES": "rpes"}; out = dict(protocol="single process, BLAS threads 1, idle machine, policy call only", load_before=os.getloadavg())
for su in ("val40", "valm32", "sipht"):
    for lab in ("A1", "RPES", "RPJ"):
        if lab != "RPJ": PA.configure(MODE[lab]); P = PA.unpack(np.load(TH[lab]))
        T = []
        for c, d in ((0, 0), (2, 1), (4, 2)):
            spec, pf, noise, alpha = CR.make_spec(su, c, d); s = RS.rsv_sim(spec, pf, noise, alpha); s.reset(); pol = RB.rpj(0.5, 1.0)
            while not s.done:
                t0 = time.perf_counter(); a = PA.decision(s, P) if lab != "RPJ" else pol(s); T.append(time.perf_counter() - t0); RS.apply(s, a)
        T = np.array(T) * 1e3
        out[f"{su}/{lab}"] = dict(n=len(T), mean_ms=float(T.mean()), median_ms=float(np.median(T)), p95_ms=float(np.percentile(T, 95)), max_ms=float(T.max()))
        print(su, lab, {k: round(v, 3) for k, v in out[f"{su}/{lab}"].items()}, flush=True)
out["load_after"] = os.getloadavg()
(HERE / "latency_a1.json").write_text(json.dumps(out, indent=1))
