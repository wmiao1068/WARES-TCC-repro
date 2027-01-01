"""Batch 2 of the v5 sealed baseline matrix, read-only on manifest_test_v5.json (lock, DAG, code hashes,
84 fingerprints verified before any run). On ReservePoolSim (5 validity checks + cache-promotion mismatches per run):
  goodrl_s{0,1,2}  GOODRL-adapted, dev-best checkpoint (goodrl/theta_goodrl_seed{S}_devbest.npy; policy_abl noprior rule)
  gates_s{0,1,2}   GATES-adapted, generation 225 (gates/theta_gates_seed{S}_gen225.npy; policy_gates)
Seeds whose checkpoint is missing are skipped (logged). RSV_RHO=ref.
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/baselines/eval_sealed_b2.py -> baselines/sealed_raw_b2.json"""
import json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; V5 = HERE.parent; sys.path.insert(0, str(V5))
import sealed_v5 as SV                                                         # noqa: E402
sys.path[:0] = [str(HERE), str(SV.PR / "ablations")]
import common_rsv as CR, reserve_pool_sim as RS, policy_abl as PA, policy_gates as PG   # noqa: E402
from eval_sealed_c2_v4 import metrics                                          # noqa: E402
TH = {**{f"goodrl_s{s}": HERE / f"goodrl/theta_goodrl_seed{s}_devbest.npy" for s in range(3)},
      **{f"gates_s{s}": HERE / f"gates/theta_gates_seed{s}_gen225.npy" for s in range(3)}}


def run(a):
    su, c, d, me = a; spec, pf, noise, alpha = CR.make_spec(su, c, d); s = RS.rsv_sim(spec, pf, noise, alpha); th = np.load(TH[me])
    if me.startswith("gates"): dec, nr = PG.run_policy(s, th, return_stats=True)
    else: PA.configure("noprior"); dec, nr = PA.run_policy(s, th, return_stats=True)
    m = metrics(s, s.objectives())
    return dict(suite=su, cell=c, d=d, method=me, primary=m["primary"], viol=m["viol"], E_rel=m["E_rel"], cold_rate=s.cold_rate(), rsv_rate=nr / dec,
                load=CR.load_of(spec, pf), groups=m["group_means"], fairness=m["fairness"], valid=CR.valid(s), cache_mismatch=s.cache_mismatch)


if __name__ == "__main__":
    assert CR.RHO_MODE == "ref"; t0 = time.time()
    M = SV.load_sealed(); S = SV.install(M)
    bad = [k for k, r in S.items() if SV.fingerprint(*[SV.build(r)[i] for i in (0, 2, 3)]) != r["fingerprint"]]
    assert not bad, f"reconstruction fingerprint mismatch: {bad[:5]}"
    print(f"lock + DAG hashes + code hashes + {len(S)} stream fingerprints verified", flush=True)
    meths = [me for me, p in TH.items() if p.exists()]; print("methods:", meths, "missing:", [me for me in TH if me not in meths], flush=True)
    jobs = [(*k, me) for me in meths for k in sorted(S)]
    with mp.get_context("fork").Pool(10) as p: E = p.map(run, jobs, chunksize=2)
    (HERE / "sealed_raw_b2.json").write_text(json.dumps(E))
    tot = {}
    for r in E:
        v = tot.setdefault(r["method"], dict(runs=0, prec=0, overlap=0, arr=0, dur=0, nan=0, cache_mismatch=0)); v["runs"] += 1; v["cache_mismatch"] += int(r["cache_mismatch"])
        for k2, x in r["valid"].items(): v[k2] += int(x)
    ok = all(v[k] == 0 for v in tot.values() for k in v if k != "runs"); print("validity:", "ALL ZERO" if ok else tot, flush=True)
    (HERE / "validity_b2.json").write_text(json.dumps(dict(validity=tot, all_zero=ok, sec=time.time() - t0), indent=1))
    for su in SV.SUITES: print(su, " ".join(f"{me} {np.mean([r['primary'] for r in E if r['suite'] == su and r['method'] == me]):.3f}" for me in meths), flush=True)
    print("done", flush=True)
