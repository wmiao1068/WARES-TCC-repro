"""ReservePool-Joint: Pool-Joint's logic with the candidate machines widened to idle U busy_unreserved:
top-8 urgent tasks x candidate machines, J = s(t, m) - min_all s(t, .) + 0.3 rank_u(t) / 8, argmin (ties: finish, pool
index, machine). kappa (0.3, 0.5, 0.7) x lam (0, 0.5, 1, 2, 4, 8) on all 5 suites; (kappa, lam) selected on dev_mix
(16 machines; also used for sipht) and dev_mix_m32 (32 machines) only.
Also on the unseen-family suite sipht: FIFO Evict and Pool-Joint at their dev-selected (kappa, lam) of
pool_es/post_check.json, and Pool-ES (pool_es seed 0, 80 generations).
Checks: 5 schedule-validity counts + cache-promotion mismatches on every ReservePool run; regression: ReservePool-Joint
restricted to idle machines on ReservePoolSim == Pool-Joint on PoolColdSim (same costs).
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5_probe/pool_es_rsv/rsv_baselines.py -> rsv_base_raw.json, rsv_base_report.json"""
import json, multiprocessing as mp, numpy as np
from pathlib import Path
import common_rsv as CR, reserve_pool_sim as RS
import r1_baselines as B, pool_baselines as PB, policy as PO
from eval_sealed_c2_v4 import metrics
HERE = Path(__file__).resolve().parent; PES = CR.ROOT / "results/tcc_v5_probe/pool_es"
SU = ["dev_mix", "dev_mix_m32", "val40", "valm32", "sipht"]
KS, LS = (0.3, 0.5, 0.7), (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)


def rpj(kappa, lam, K=8, gamma=0.3, idle_only=False):
    def pol(sim):
        ctx = PB.Ctx(sim); cidx = np.nonzero(sim.idle() if idle_only else sim.cand_mask())[0]; best = None
        for r, p in enumerate(PB.order_urg(sim, kappa)[:K]):
            _, i, t = sim.pool[p]; s, f = PB.mscore(sim, i, t, kappa, lam, ctx); J = s[cidx] - s.min() + gamma * r / K
            j = np.lexsort((cidx, f[cidx], J))[0]; key = (J[j], f[cidx[j]], p, int(cidx[j]))
            if best is None or key < best: best = key
        return ("go", best[2], best[3])
    return pol


def row(su, c, d, me, s, m, extra=None):
    spec = s.spec; r = dict(suite=su, cell=c, d=d, method=me, primary=m["primary"], viol=m["viol"], E_rel=m["E_rel"], cold_rate=s.cold_rate(),
                            load=CR.load_of(spec, s.pf),
                            groups=m["group_means"], fairness=m["fairness"])
    r.update(extra or {}); return r


def job(a):
    su, c, d, me = a; spec, pf, noise, alpha = CR.make_spec(su, c, d)
    if me.startswith("rpj"):
        k, l = me[5:].split("_l"); s = RS.rsv_sim(spec, pf, noise, alpha); pol = rpj(float(k), float(l)); s.reset()
        while not s.done: RS.apply(s, pol(s))
        return row(su, c, d, me, s, metrics(s, s.objectives()), dict(rsv_rate=s.rsv_rate(), valid=CR.valid(s), cache_mismatch=s.cache_mismatch))
    if me.startswith("fifo_evict"):
        k, l = me[12:].split("_l"); s = CR.fifo_sim(spec, pf, noise, alpha); ch = B.chooser(f"evict_k{k}_l{l}"); s.reset()
        while not s.done: s.step(ch(s))
        return row(su, c, d, me, s, metrics(s, s.objectives()))
    if me.startswith("pool_joint"):
        k, l = me[12:].split("_l"); s = CR.pool_sim(spec, pf, noise, alpha); pol = PB.make_policy("pool_joint", float(k), lam=float(l)); s.reset()
        while not s.done: PB.apply(s, pol(s))
        return row(su, c, d, me, s, metrics(s, s.objectives()))
    if me == "pool_es80":
        s = CR.pool_sim(spec, pf, noise, alpha); dec, nw = PO.run_policy(s, np.load(PES / "es/theta_seed0_final.npy"), return_stats=True)
        return row(su, c, d, me, s, metrics(s, s.objectives()), dict(wait_rate=nw / dec))
    raise ValueError(me)


def regress(a):
    su, c, d = a; spec, pf, noise, alpha = CR.make_spec(su, c, d)
    s = RS.rsv_sim(spec, pf, noise, alpha); pol = rpj(0.5, 1.0, idle_only=True); s.reset()
    while not s.done: RS.apply(s, pol(s))
    s2 = CR.pool_sim(spec, pf, noise, alpha); pol2 = PB.make_policy("pool_joint", 0.5); s2.reset()
    while not s2.done: PB.apply(s2, pol2(s2))
    return abs(metrics(s, s.objectives())["primary"] - metrics(s2, s2.objectives())["primary"]), s.n_rsv


if __name__ == "__main__":
    pc = json.loads((PES / "post_check.json").read_text())["selected"]
    jobs = [(*j, f"rpj_k{k}_l{l}") for su in SU for j in CR.suite_jobs(su) for k in KS for l in LS]
    jobs += [(*j, me) for j in CR.suite_jobs("sipht") for me in (pc["dev_mix"]["fifo_evict"], pc["dev_mix"]["pool_joint"], "pool_es80")]
    with mp.get_context("fork").Pool(10) as p:
        rg = p.map(regress, [("dev_mix", 0, 0), ("valm32", 3, 1), ("sipht", 1, 0)])
        R = p.map(job, jobs, chunksize=2)
    print("regression idle-only RPJ vs PJ |diff|, n_rsv:", rg)
    (HERE / "rsv_base_raw.json").write_text(json.dumps(R))
    rr = [r for r in R if r["method"].startswith("rpj")]
    tot = {k: sum(r["valid"][k] for r in rr) for k in rr[0]["valid"]}; tot["cache_mismatch"] = sum(r["cache_mismatch"] for r in rr)
    print("validity over", len(rr), "ReservePool runs:", tot)
    mean = lambda su, me, f="primary": float(np.mean([r[f] for r in R if r["suite"] == su and r["method"] == me]))
    sel = {dsu: min((f"rpj_k{k}_l{l}" for k in KS for l in LS), key=lambda me: mean(dsu, me)) for dsu in ("dev_mix", "dev_mix_m32")}
    print("dev-selected ReservePool-Joint:", sel)
    rep = dict(regression=rg, validity=tot, selected=sel, suites={})
    for su in SU:
        me = sel["dev_mix_m32" if su in ("dev_mix_m32", "valm32") else "dev_mix"]
        rep["suites"][su] = {f: mean(su, me, f) for f in ("primary", "viol", "cold_rate", "E_rel", "rsv_rate")}
        print(f"  {su:12s} {me:14s} cost {mean(su, me):.3f} viol {mean(su, me, 'viol'):.3f} cold {mean(su, me, 'cold_rate'):.3f} "
              f"E_rel {mean(su, me, 'E_rel'):.2f} rsv {mean(su, me, 'rsv_rate'):.3f} | grid: " +
              " ".join(f"{m_[5:]}={mean(su, m_):.2f}" for m_ in sorted({r['method'] for r in rr})))
    for me in (pc["dev_mix"]["fifo_evict"], pc["dev_mix"]["pool_joint"], "pool_es80"):
        print(f"  sipht {me:22s} cost {mean('sipht', me):.3f} viol {mean('sipht', me, 'viol'):.3f} cold {mean('sipht', me, 'cold_rate'):.3f} E_rel {mean('sipht', me, 'E_rel'):.2f}")
    (HERE / "rsv_base_report.json").write_text(json.dumps(rep, indent=1))
