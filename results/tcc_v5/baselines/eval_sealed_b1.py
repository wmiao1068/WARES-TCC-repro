"""Batch 1 of the v5 sealed baseline matrix, read-only on manifest_test_v5.json. Before any run: SHA256 lock,
DAG hashes, stream-construction code hashes (sealed_v5.load_sealed) and all 84 reconstruction fingerprints.
Published heuristics (repo implementations, parameters fixed before sealing, nothing tuned on any test suite), on
ColdSimV5 (cloud_stream_v5: FIFO per-machine queues, asymmetric cold start; candidates() include the true cold delay/energy):
  heft      HEFT (stream_baselines_v4.heft: earliest-finish machine, rank order of the simulator)
  rmoheft10 Reactive-MOHEFT-10 (probe_dynamic_v4.SlaMoheft(10, reactive=True, theta=0.05); per-arrival MOHEFT beam 10, plan
            chosen by the workflow's own SLA cost, replanned when the view finish deviates > 5 % of planned R; its plan
            sees the cold delay of the CURRENT cache through ColdSimV5._place)
  pacm      PACM-adapted (Cheng et al., IEEE TCC 2025; pacm_baseline_v4.PACM(cap=True), as in the v4 sealed suite; its
            finish-time / dE inputs come from ColdSimV5.candidates(), i.e. include the cold delay/energy)
Sealed ablation checkpoints (read-only re-evaluation of existing thetas):
  a2_nocache   A2 NoCacheFeat seed 0 gen 225 (policy_abl nocache) on ReservePoolSim
  pool_es80    Pool-ES seed 0 (80 generations, no depth-1 reservation slot) on PoolColdSim (pool_es/policy.py)
  a3_ppo       A3 PPO seed 0 final (120 iterations; RPES decision rule) on ReservePoolSim
  a3_ppo_dev   A3 PPO seed 0, dev-best iteration 40 (selected on dev_mix, ablations/logs/ppo_devbest.txt)
Every run: 5 schedule validity checks; ReservePool runs: cache-promotion mismatch count. RSV_RHO=ref.
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/baselines/eval_sealed_b1.py -> baselines/sealed_raw_b1.json"""
import json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; V5 = HERE.parent; sys.path.insert(0, str(V5))
import sealed_v5 as SV                                                         # noqa: E402
sys.path.insert(0, str(SV.PR / "ablations"))
import common_rsv as CR, reserve_pool_sim as RS, policy_abl as PA              # noqa: E402
import policy as PESP                                                          # noqa: E402  pool_es/policy.py
from stream_baselines_v4 import heft                                           # noqa: E402
from probe_dynamic_v4 import SlaMoheft                                         # noqa: E402
from pacm_baseline_v4 import PACM                                              # noqa: E402
from eval_sealed_c2_v4 import metrics                                          # noqa: E402
PR = SV.PR; PES = SV.ROOT / "results/tcc_v5_probe/pool_es"
TH = dict(a2_nocache=("nocache", PR / "ablations/es/theta_nocache_seed0_gen225.npy"),
          a3_ppo=("rpes", PR / "ablations/ppo/theta_ppo_seed0_final.npy"), a3_ppo_dev=("rpes", PR / "ablations/ppo/theta_ppo_seed0_it40.npy"))
METHODS = ["rmoheft10", "heft", "pacm", "a2_nocache", "pool_es80", "a3_ppo", "a3_ppo_dev"]


def run(a):
    su, c, d, me = a; spec, pf, noise, alpha = CR.make_spec(su, c, d); extra = {}; t0 = time.perf_counter()
    if me in ("heft", "rmoheft10", "pacm"):
        s = CR.fifo_sim(spec, pf, noise, alpha); ch = heft if me == "heft" else SlaMoheft(10, reactive=True, theta=0.05) if me == "rmoheft10" else PACM(cap=True)
        s.reset()
        while not s.done: s.step(ch(s))
        if me == "rmoheft10": extra = dict(replans=ch.replans, plan_calls=ch.calls)
    elif me == "pool_es80":
        s = CR.pool_sim(spec, pf, noise, alpha); dec, nw = PESP.run_policy(s, np.load(PES / "es/theta_seed0_final.npy"), return_stats=True)
        extra = dict(wait_rate=nw / dec)
    else:
        mode, th = TH[me]; PA.configure(mode); s = RS.rsv_sim(spec, pf, noise, alpha)
        dec, nr = PA.run_policy(s, np.load(th), return_stats=True); extra = dict(rsv_rate=nr / dec, cache_mismatch=s.cache_mismatch)
    m = metrics(s, s.objectives())
    return dict(suite=su, cell=c, d=d, method=me, primary=m["primary"], viol=m["viol"], E_rel=m["E_rel"], cold_rate=s.cold_rate(),
                load=CR.load_of(spec, pf), groups=m["group_means"], fairness=m["fairness"], valid=CR.valid(s), wall_s=time.perf_counter() - t0, **extra)


if __name__ == "__main__":
    assert CR.RHO_MODE == "ref"; t0 = time.time()
    M = SV.load_sealed(); S = SV.install(M)
    bad = [k for k, r in S.items() if SV.fingerprint(*[SV.build(r)[i] for i in (0, 2, 3)]) != r["fingerprint"]]
    assert not bad, f"reconstruction fingerprint mismatch: {bad[:5]}"
    names = [w.name for kind in ("known", "sipht") for w in SV.pool(kind)]; assert len(set(names)) == len(names), "DAG names not unique (PACM cache key)"
    print(f"lock + DAG hashes + code hashes + {len(S)} stream fingerprints verified", flush=True)
    jobs = [(*k, me) for me in METHODS for k in sorted(S)]                     # slow R-MOHEFT first
    E = []
    with mp.get_context("fork").Pool(10) as p:
        for r in p.imap_unordered(run, jobs):
            E.append(r)
            if len(E) % 84 == 0: print(f"{time.time() - t0:7.0f}s {len(E)}/{len(jobs)}", flush=True)
    (HERE / "sealed_raw_b1.json").write_text(json.dumps(E))
    tot = {}
    for r in E:
        v = tot.setdefault(r["method"], dict(runs=0, prec=0, overlap=0, arr=0, dur=0, nan=0, cache_mismatch=0)); v["runs"] += 1
        v["cache_mismatch"] += int(r.get("cache_mismatch", 0))
        for k2, x in r["valid"].items(): v[k2] += int(x)
    ok = all(v[k] == 0 for v in tot.values() for k in v if k != "runs")
    print("validity:", "ALL ZERO" if ok else tot, flush=True)
    (HERE / "validity_b1.json").write_text(json.dumps(dict(validity=tot, all_zero=ok, sec=time.time() - t0), indent=1))
    for su in SV.SUITES:
        print(su, " ".join(f"{me} {np.mean([r['primary'] for r in E if r['suite'] == su and r['method'] == me]):.3f}" for me in METHODS), flush=True)
    print("done", flush=True)
