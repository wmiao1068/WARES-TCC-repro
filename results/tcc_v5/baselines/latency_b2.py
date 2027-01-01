"""Single-thread per-step latency of GATES-adapted (seed 0 gen 225) and GOODRL-adapted (seed 0 dev-best), with A1
(seed 0 gen 225) re-timed in the same process; protocol of results/tcc_v5/latency_a1.py (idle machine, BLAS 1 thread,
policy call only, streams (0,0), (2,1), (4,2) of val40 / valm32 / sipht - development pools, no sealed stream read).
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/baselines/latency_b2.py -> baselines/latency_b2.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tcc_v5_probe/pool_es_rsv/ablations")]
import common_rsv as CR, reserve_pool_sim as RS, policy_abl as PA, policy_gates as PG   # noqa: E402
PRD = HERE.parents[1] / "tcc_v5_probe/pool_es_rsv"
TH = {"A1": PRD / "ablations/es/theta_noprior_seed0_gen225.npy", "GOODRL": HERE / "goodrl/theta_goodrl_seed0_devbest.npy", "GATES": HERE / "gates/theta_gates_seed0_gen225.npy"}
out = dict(protocol="single process, BLAS threads 1, idle machine, policy call only", load_before=os.getloadavg()); PA.configure("noprior")
for su in ("val40", "valm32", "sipht"):
    for lab, path in TH.items():
        if not path.exists(): continue
        P = PG.unpack(np.load(path)) if lab == "GATES" else PA.unpack(np.load(path)); dec = PG.decision if lab == "GATES" else PA.decision; T = []
        for c, d in ((0, 0), (2, 1), (4, 2)):
            spec, pf, noise, alpha = CR.make_spec(su, c, d); s = RS.rsv_sim(spec, pf, noise, alpha); s.reset()
            while not s.done:
                t0 = time.perf_counter(); a = dec(s, P); T.append(time.perf_counter() - t0); RS.apply(s, a)
        T = np.array(T) * 1e3
        out[f"{su}/{lab}"] = dict(n=len(T), mean_ms=float(T.mean()), median_ms=float(np.median(T)), p95_ms=float(np.percentile(T, 95)), max_ms=float(T.max()))
        print(su, lab, {k: round(v, 3) for k, v in out[f"{su}/{lab}"].items()}, flush=True)
import rsv_baselines as RB, pool_baselines as PB                           # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "tcc_v5_probe/pool_es")); import policy as PESP   # noqa: E402
Pe = PESP.unpack(np.load(HERE.parents[1] / "tcc_v5_probe/pool_es/es/theta_seed0_final.npy"))
for su in ("val40", "valm32", "sipht"):                  # FIFO Evict / Pool-Joint at the dev_mix selection, Pool-ES seed 0
    for lab in ("FIFO Evict", "Pool-Joint", "Pool-ES"):
        T = []
        for c, d in ((0, 0), (2, 1), (4, 2)):
            spec, pf, noise, alpha = CR.make_spec(su, c, d)
            if lab == "FIFO Evict":
                s = CR.fifo_sim(spec, pf, noise, alpha); ch = RB.B.chooser("evict_k0.5_l2.0"); s.reset()
                while not s.done:
                    t0 = time.perf_counter(); a = ch(s); T.append(time.perf_counter() - t0); s.step(a)
            else:
                s = CR.pool_sim(spec, pf, noise, alpha); s.reset(); pol = PB.make_policy("pool_joint", 0.5, lam=4.0); st = {}
                while not s.done:
                    t0 = time.perf_counter(); a = pol(s) if lab == "Pool-Joint" else PESP.decision(s, Pe, st); T.append(time.perf_counter() - t0); PB.apply(s, a)
        T = np.array(T) * 1e3
        out[f"{su}/{lab}"] = dict(n=len(T), mean_ms=float(T.mean()), median_ms=float(np.median(T)), p95_ms=float(np.percentile(T, 95)), max_ms=float(T.max()))
        print(su, lab, {k: round(v, 3) for k, v in out[f"{su}/{lab}"].items()}, flush=True)
out["load_after"] = os.getloadavg(); (HERE / "latency_b2.json").write_text(json.dumps(out, indent=1))
