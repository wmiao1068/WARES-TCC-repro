"""v5 sealed evaluation, read-only. Verifies the SHA256 lock of manifest_test_v5.json, the DAG hashes and every
stream's reconstruction fingerprint, then runs on all 4 sealed suites (test_m16, test_m32, test_sipht, test_trace):
  FIFO Evict, Pool-Joint, ReservePool-Joint (RPJ)  - (kappa, lam) selected on the development pools only (16-machine suites:
                                                     dev_mix selection, test_m32: dev_mix_m32 selection), as in eval_rsv.py
  RPES (+Prior), 3 seeds                           - ablation row: logit = -10 J + MLP, seeds 0-2 gen 225 (policy_rsv)
  A1 (v5 main method), 5 seeds                     - logit = MLP(x), no prior, seeds 0-4 gen 225 (policy_abl noprior)
RSV_RHO=ref. Every run gets the 5 schedule validity checks (precedence, machine overlap, start before arrival, duration,
NaN); ReservePool runs also the cache-promotion mismatch count. Nothing is selected or tuned on these suites.
Report: per suite and 4-suite mean - cost, viol, cold, E_rel, reservation rate, preference groups (energy / balanced /
delay), fairness; A1 and RPES as mean +- SD over seeds (+ per seed); A1 seed-averaged paired per-stream Wilcoxon tests
against seed-averaged RPES, RPJ, Pool-Joint, FIFO Evict (wins = streams where A1 is cheaper); A1 wins vs FIFO on the
low-load half (stream load < suite median, policy independent).
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/eval_sealed_v5.py
    -> results/tcc_v5/sealed_raw_v5.json, results/tcc_v5/sealed_a1_summary.json"""
import json, sys, multiprocessing as mp, platform as _pl, time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import sealed_v5 as SV                                                         # noqa: E402  (adds the probe dirs to sys.path)
import common_rsv as CR, reserve_pool_sim as RS, rsv_baselines as RB, policy_rsv as PO, policy_abl as PA   # noqa: E402
from eval_sealed_c2_v4 import metrics                                          # noqa: E402
PR = SV.PR; PES = SV.ROOT / "results/tcc_v5_probe/pool_es"
PC_SEL = json.loads((PES / "post_check.json").read_text())["selected"]; RSEL = json.loads((PR / "rsv_base_report.json").read_text())["selected"]
dsu = lambda su: "dev_mix_m32" if su == "test_m32" else "dev_mix"
TH_RPES = {0: PR / "es/theta_seed0_c_gen225.npy", 1: PR / "es/theta_seed1_gen225.npy", 2: PR / "es/theta_seed2_gen225.npy"}
TH_A1 = {s: PR / f"ablations/es/theta_noprior_seed{s}_gen225.npy" for s in range(5)}
SU = list(SV.SUITES); G = ("energy", "balanced", "delay")


def run(a):
    su, c, d, me = a; spec, pf, noise, alpha = CR.make_spec(su, c, d); extra = {}
    if me.startswith("rpes_s") or me.startswith("a1_s"):
        s = RS.rsv_sim(spec, pf, noise, alpha)
        if me.startswith("rpes_s"): dec, nr = PO.run_policy(s, np.load(TH_RPES[int(me[6:])]), return_stats=True)
        else: dec, nr = PA.run_policy(s, np.load(TH_A1[int(me[4:])]), return_stats=True)
        extra = dict(rsv_rate=nr / dec, cache_mismatch=s.cache_mismatch)
    elif me.startswith("rpj"):
        k, l = me[5:].split("_l"); s = RS.rsv_sim(spec, pf, noise, alpha); pol = RB.rpj(float(k), float(l)); s.reset()
        while not s.done: RS.apply(s, pol(s))
        extra = dict(rsv_rate=s.rsv_rate(), cache_mismatch=s.cache_mismatch)
    elif me.startswith("fifo_evict"):
        k, l = me[12:].split("_l"); s = CR.fifo_sim(spec, pf, noise, alpha); ch = RB.B.chooser(f"evict_k{k}_l{l}"); s.reset()
        while not s.done: s.step(ch(s))
    elif me.startswith("pool_joint"):
        k, l = me[12:].split("_l"); s = CR.pool_sim(spec, pf, noise, alpha); pol = RB.PB.make_policy("pool_joint", float(k), lam=float(l)); s.reset()
        while not s.done: RB.PB.apply(s, pol(s))
    else: raise ValueError(me)
    m = metrics(s, s.objectives())
    return dict(suite=su, cell=c, d=d, method=me, primary=m["primary"], viol=m["viol"], E_rel=m["E_rel"], cold_rate=s.cold_rate(),
                load=CR.load_of(spec, pf), groups=m["group_means"], fairness=m["fairness"], valid=CR.valid(s), **extra)


def ptest(x, y): return float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0


def stats(rows, ks):
    v = {f: float(np.mean([rows[k].get(f, 0.0) for k in ks])) for f in ("primary", "viol", "cold_rate", "E_rel", "rsv_rate", "fairness")}
    for g in G: v[f"G_{g}"] = float(np.nanmean([rows[k]["groups"].get(g, np.nan) for k in ks]))
    return v


if __name__ == "__main__":
    assert CR.RHO_MODE == "ref"; t0 = time.time()
    M = SV.load_sealed(); S = SV.install(M)
    bad = [k for k, r in S.items() if SV.fingerprint(*[SV.build(r)[i] for i in (0, 2, 3)]) != r["fingerprint"]]
    assert not bad, f"reconstruction fingerprint mismatch: {bad[:5]}"
    print(f"lock + DAG hashes + {len(S)} stream fingerprints verified", flush=True)
    PA.configure("noprior")
    base = lambda su: [PC_SEL[dsu(su)]["fifo_evict"], PC_SEL[dsu(su)]["pool_joint"], RSEL[dsu(su)]]
    jobs = [(*k, me) for k in sorted(S) for me in base(k[0]) + [f"rpes_s{s}" for s in TH_RPES] + [f"a1_s{s}" for s in TH_A1]]
    with mp.get_context("fork").Pool(10) as p:
        E = p.map(run, jobs, chunksize=2)
    (HERE / "sealed_raw_v5.json").write_text(json.dumps(E))
    lab_of = lambda su, me: ("FIFO Evict" if me.startswith("fifo") else "Pool-Joint" if me.startswith("pool_joint") else "ReservePool-Joint" if me.startswith("rpj")
                             else f"RPES s{me[6:]}" if me.startswith("rpes") else f"A1 s{me[4:]}")
    validity = {}
    for r in E:
        v = validity.setdefault(lab_of(r["suite"], r["method"]), dict(runs=0, prec=0, overlap=0, arr=0, dur=0, nan=0, cache_mismatch=0))
        v["runs"] += 1; v["cache_mismatch"] += int(r.get("cache_mismatch", 0))
        for k2, x in r["valid"].items(): v[k2] += int(x)
    all_ok = all(v[k2] == 0 for v in validity.values() for k2 in v if k2 != "runs")
    print("validity:", "ALL ZERO" if all_ok else validity, flush=True)
    key = lambda r: (r["cell"], r["d"]); out = dict(manifest_sha256=SV.sha(SV.MANIFEST), validity=validity, validity_all_zero=all_ok, suites={},
                                                    env=dict(python=_pl.python_version(), machine=_pl.machine(), sec=None))
    agg = {}
    for su in SU:
        R = {}
        for r in E:
            if r["suite"] == su: R.setdefault(lab_of(su, r["method"]), {})[key(r)] = r
        ks = sorted(R["FIFO Evict"]); assert all(sorted(v) == ks for v in R.values()), su
        arr = lambda D, f="primary": np.array([D[k][f] for k in ks])
        fx, px, rx = arr(R["FIFO Evict"]), arr(R["Pool-Joint"]), arr(R["ReservePool-Joint"])
        ravg = np.mean([arr(R[f"RPES s{s}"]) for s in TH_RPES], 0); aavg = np.mean([arr(R[f"A1 s{s}"]) for s in TH_A1], 0)
        low = arr(R["FIFO Evict"], "load") < np.median(arr(R["FIFO Evict"], "load")); o = out["suites"][su] = dict(n=len(ks))
        rel = lambda x: dict(gap_a1=float(x.mean() / aavg.mean() - 1), vs_rpes=float(1 - x.mean() / ravg.mean()), vs_rpj=float(1 - x.mean() / rx.mean()), vs_fifo=float(1 - x.mean() / fx.mean()))
        for lab in ("FIFO Evict", "Pool-Joint", "ReservePool-Joint"):
            o[lab] = dict(mean=dict(stats(R[lab], ks), **rel(arr(R[lab]))), method=next(iter(R[lab].values()))["method"])
        for lab, seeds, avg in (("RPES (+Prior, 3 seeds)", list(TH_RPES), ravg), ("A1 (5 seeds)", list(TH_A1), aavg)):
            pre = "RPES" if lab.startswith("RPES") else "A1"; per = [stats(R[f"{pre} s{s}"], ks) for s in seeds]
            m = {f: float(np.mean([p_[f] for p_ in per])) for f in per[0]}; m.update(rel(avg))
            sd = {f: float(np.std([p_[f] for p_ in per], ddof=1)) for f in per[0]}
            o[lab] = dict(mean=m, sd=sd, per_seed=per, per_seed_vs_rpes=[float(1 - arr(R[f"{pre} s{s}"]).mean() / ravg.mean()) for s in seeds])
        o["A1 paired"] = {nm: dict(wins=int((aavg < y).sum()), p=ptest(aavg, y), pct=float(100 * (1 - aavg.mean() / y.mean())))
                          for nm, y in (("vs_rpes", ravg), ("vs_rpj", rx), ("vs_pool_joint", px), ("vs_fifo", fx))}
        o["A1 paired"]["low_load_vs_fifo"] = dict(wins=int((aavg[low] < fx[low]).sum()), n=int(low.sum()))
        for lab in ("FIFO Evict", "Pool-Joint", "ReservePool-Joint", "RPES (+Prior, 3 seeds)", "A1 (5 seeds)"): agg.setdefault(lab, []).append(o[lab]["mean"])
        print(f"\n{su} (n {len(ks)})\n  {'method':24s} {'cost':>13s} {'viol':>6s} {'cold':>6s} {'E_rel':>5s} {'rsv':>5s} {'G_E':>6s} {'G_B':>6s} {'G_D':>6s} {'fair':>6s} {'vsRPES':>7s} {'vsRPJ':>7s} {'vsFIFO':>7s}")
        for lab in ("FIFO Evict", "Pool-Joint", "ReservePool-Joint", "RPES (+Prior, 3 seeds)", "A1 (5 seeds)"):
            v = o[lab]["mean"]; c_ = f"{v['primary']:.3f}" + (f"±{o[lab]['sd']['primary']:.3f}" if "sd" in o[lab] else "")
            print(f"  {lab:24s} {c_:>13s} {v['viol']:6.3f} {v['cold_rate']:6.3f} {v['E_rel']:5.2f} {v['rsv_rate']:5.2f} {v['G_energy']:6.3f} {v['G_balanced']:6.3f} "
                  f"{v['G_delay']:6.3f} {v['fairness']:6.3f} {100 * v['vs_rpes']:+6.1f}% {100 * v['vs_rpj']:+6.1f}% {100 * v['vs_fifo']:+6.1f}%")
        print("  A1 seed-avg paired:", {k2: (f"{v['wins']}/{len(ks)} p {v['p']:.2g} {v['pct']:+.1f}%" if "p" in v else f"{v['wins']}/{v['n']}") for k2, v in o["A1 paired"].items()},
              "| A1 per-seed vs RPES:", " ".join(f"{100 * x:+.1f}%" for x in o["A1 (5 seeds)"]["per_seed_vs_rpes"]))
    F = ("primary", "viol", "cold_rate", "E_rel", "fairness", "G_energy", "G_balanced", "G_delay", "vs_rpes", "vs_rpj", "vs_fifo")
    out["4-suite mean"] = {lab: {f: float(np.mean([v[f] for v in L])) for f in F} for lab, L in agg.items()}
    print("\n4-suite mean")
    for lab, v in out["4-suite mean"].items():
        print(f"  {lab:24s} cost {v['primary']:.3f} viol {v['viol']:.3f} cold {v['cold_rate']:.3f} E_rel {v['E_rel']:.2f} fair {v['fairness']:.3f} G_E {v['G_energy']:.3f} "
              f"G_B {v['G_balanced']:.3f} G_D {v['G_delay']:.3f} vsRPES {100 * v['vs_rpes']:+.1f}% vsRPJ {100 * v['vs_rpj']:+.1f}% vsFIFO {100 * v['vs_fifo']:+.1f}%")
    out["env"]["sec"] = time.time() - t0
    (HERE / "sealed_a1_summary.json").write_text(json.dumps(out, indent=1))
