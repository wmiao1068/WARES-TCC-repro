"""5-pool evaluation of an ablation theta: greedy policy_abl decision in MODE (rpes for the PPO theta, which
uses the RPES decision rule), all streams of dev_mix, dev_mix_m32, val40, valm32, sipht; same row format as
eval_rsv_raw_*.json (+ validity counts, cache mismatch).
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python .../ablations/eval_abl.py MODE THETA_PATH LABEL -> ablations/eval_abl_raw_LABEL.json"""
import json, sys, multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common_rsv as CR, reserve_pool_sim as RS, policy_abl as PA
from eval_sealed_c2_v4 import metrics
MODE, TH, LAB = sys.argv[1], np.load(sys.argv[2]), sys.argv[3]
SU = ["dev_mix", "dev_mix_m32", "val40", "valm32", "sipht"]


def job(a):
    su, c, d = a; spec, pf, noise, alpha = CR.make_spec(su, c, d); s = RS.rsv_sim(spec, pf, noise, alpha)
    dec, nr = PA.run_policy(s, TH, return_stats=True); m = metrics(s, s.objectives())
    return dict(suite=su, cell=c, d=d, method=LAB, mode=MODE, primary=m["primary"], viol=m["viol"], E_rel=m["E_rel"], cold_rate=s.cold_rate(),
                rsv_rate=nr / dec, load=CR.load_of(spec, pf), valid=CR.valid(s), cache_mismatch=s.cache_mismatch, groups=m["group_means"], fairness=m["fairness"])


if __name__ == "__main__":
    assert CR.RHO_MODE == "ref"; PA.configure(MODE)
    with mp.get_context("fork").Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 10) as p:
        E = p.map(job, [j for su in SU for j in CR.suite_jobs(su)])
    tot = {k: sum(r["valid"][k] for r in E) for k in E[0]["valid"]}; tot["cache_mismatch"] = sum(r["cache_mismatch"] for r in E)
    (HERE / f"eval_abl_raw_{LAB}.json").write_text(json.dumps(E))
    print(LAB, MODE, "validity over", len(E), "streams:", tot)
    for su in SU:
        R = [r for r in E if r["suite"] == su]
        print(f"  {su:12s} cost {np.mean([r['primary'] for r in R]):.3f} viol {np.mean([r['viol'] for r in R]):.3f} cold {np.mean([r['cold_rate'] for r in R]):.3f} "
              f"E_rel {np.mean([r['E_rel'] for r in R]):.2f} fair {np.mean([r['fairness'] for r in R]):.3f}")
