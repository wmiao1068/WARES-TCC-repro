"""Single-thread per-step latency of HEFT, PACM-adapted and Reactive-MOHEFT-10 on ColdSimV5. Same protocol
as results/tcc_v5/latency_a1.py (one process, BLAS threads 1, idle machine, policy call only - for R-MOHEFT the per-arrival
planning and every reactive replan are inside the timed call; streams (0,0), (2,1), (4,2) of val40, valm32, sipht), so the
numbers are directly comparable to latency_a1.json (A1 0.93-1.32 ms). Development pools only; no sealed stream is read.
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/baselines/latency_b1.py -> baselines/latency_b1.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import common_rsv as CR                                    # noqa: E402
from stream_baselines_v4 import heft                       # noqa: E402
from probe_dynamic_v4 import SlaMoheft                     # noqa: E402
from pacm_baseline_v4 import PACM                          # noqa: E402
out = dict(protocol="single process, BLAS threads 1, idle machine, policy call only (R-MOHEFT: planning + replans inside)", load_before=os.getloadavg())
for su in ("val40", "valm32", "sipht"):
    for lab in ("HEFT", "PACM", "R-MOHEFT-10"):
        T = []; plan = []
        for c, d in ((0, 0), (2, 1), (4, 2)):
            spec, pf, noise, alpha = CR.make_spec(su, c, d); s = CR.fifo_sim(spec, pf, noise, alpha); s.reset()
            ch = heft if lab == "HEFT" else PACM(cap=True) if lab == "PACM" else SlaMoheft(10, reactive=True, theta=0.05)
            while not s.done:
                t0 = time.perf_counter(); a = ch(s); T.append(time.perf_counter() - t0); s.step(a)
            if lab == "R-MOHEFT-10": plan.append((ch.calls, ch.replans, ch.plan_seconds))
        T = np.array(T) * 1e3
        out[f"{su}/{lab}"] = dict(n=len(T), mean_ms=float(T.mean()), median_ms=float(np.median(T)), p95_ms=float(np.percentile(T, 95)), max_ms=float(T.max()))
        if plan: out[f"{su}/{lab}"].update(plan_calls=sum(p[0] for p in plan), replans=sum(p[1] for p in plan), plan_share=sum(p[2] for p in plan) / (T.sum() / 1e3))
        print(su, lab, {k: round(v, 3) for k, v in out[f"{su}/{lab}"].items()}, flush=True)
out["load_after"] = os.getloadavg()
(HERE / "latency_b1.json").write_text(json.dumps(out, indent=1))
