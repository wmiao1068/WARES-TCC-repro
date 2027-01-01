"""Zero-shot warm-pool capacity sensitivity. The trained policies and heuristic parameters of the reference
setting (edge K = 1 / cloud K = 3, the setting all models were trained and dev-selected in) are evaluated unchanged under
  S_tight  edge 1 / cloud 2      S_loose  edge 2 / cloud 4
(cold-start times TX_EDGE 1.0 / TX_CLOUD 0.4 unchanged). The capacity enters only through the simulator constructors'
kedge / kcloud arguments (ColdSimV5, PoolColdSim, ReservePoolSim); no source constant is changed. S_ref is the existing
sealed raw data (sealed_raw_v5.json, baselines/sealed_raw_b2.json), not rerun. No retraining, no re-selection.
Methods: A1 (5 seeds, gen 225), RPES (3 seeds, gen 225), GOODRL-adapted (3 seeds, dev-best), RPJ, Pool-Joint, FIFO Evict
(heuristics at the same dev-selected configurations as the sealed table: dev_mix selection for 16 machines, dev_mix_m32
for test_m32).
  preflight: PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/sensitivity_cache/cache_sens.py preflight
  run      : PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/sensitivity_cache/cache_sens.py run
  summary  : ... cache_sens.py summary -> sealed_raw_cache_sens.json, summary_cache_sens.json"""
import json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent; V5 = HERE.parent; sys.path.insert(0, str(V5))
import sealed_v5 as SV                                                         # noqa: E402
sys.path[:0] = [str(SV.PR / "ablations"), str(V5 / "baselines")]
import common_rsv as CR, reserve_pool_sim as RS, rsv_baselines as RB, policy_rsv as PO, policy_abl as PA   # noqa: E402
from eval_sealed_c2_v4 import metrics                                          # noqa: E402
PR = SV.PR; PES = SV.ROOT / "results/tcc_v5_probe/pool_es"
PC_SEL = json.loads((PES / "post_check.json").read_text())["selected"]; RSEL = json.loads((PR / "rsv_base_report.json").read_text())["selected"]
dsu = lambda su: "dev_mix_m32" if su in ("test_m32", "dev_mix_m32") else "dev_mix"
TH_RPES = {0: PR / "es/theta_seed0_c_gen225.npy", 1: PR / "es/theta_seed1_gen225.npy", 2: PR / "es/theta_seed2_gen225.npy"}
TH_A1 = {s: PR / f"ablations/es/theta_noprior_seed{s}_gen225.npy" for s in range(5)}
TH_GR = {s: V5 / f"baselines/goodrl/theta_goodrl_seed{s}_devbest.npy" for s in range(3)}
SETTINGS = {"S_tight": (1, 2), "S_loose": (2, 4)}; REF = (1, 3)


def methods(su):
    return ([PC_SEL[dsu(su)]["fifo_evict"], PC_SEL[dsu(su)]["pool_joint"], RSEL[dsu(su)]] + [f"rpes_s{s}" for s in TH_RPES]
            + [f"a1_s{s}" for s in TH_A1] + [f"goodrl_s{s}" for s in TH_GR])


def run(a):
    st, su, c, d, me = a; ke, kc = SETTINGS[st] if st in SETTINGS else REF; spec, pf, noise, alpha = CR.make_spec(su, c, d); extra = {}
    if me.startswith(("rpes_s", "a1_s", "goodrl_s", "rpj")):
        s = RS.ReservePoolSim(spec, pf, noise, kedge=ke, kcloud=kc); s.alpha = alpha
        if me.startswith("rpes_s"): dec, nr = PO.run_policy(s, np.load(TH_RPES[int(me[6:])]), return_stats=True)
        elif me.startswith("a1_s"): PA.configure("noprior"); dec, nr = PA.run_policy(s, np.load(TH_A1[int(me[4:])]), return_stats=True)
        elif me.startswith("goodrl_s"): PA.configure("noprior"); dec, nr = PA.run_policy(s, np.load(TH_GR[int(me[8:])]), return_stats=True)
        else:
            k, l = me[5:].split("_l"); pol = RB.rpj(float(k), float(l)); s.reset()
            while not s.done: RS.apply(s, pol(s))
            dec, nr = s.n_rsv + s.n_disp, s.n_rsv
        extra = dict(rsv_rate=nr / dec, cache_mismatch=s.cache_mismatch)
    elif me.startswith("fifo_evict"):
        k, l = me[12:].split("_l"); s = CR.C.ColdSimV5(spec, pf, noise, kedge=ke, kcloud=kc); s.alpha = alpha; ch = RB.B.chooser(f"evict_k{k}_l{l}"); s.reset()
        while not s.done: s.step(ch(s))
    elif me.startswith("pool_joint"):
        k, l = me[12:].split("_l"); s = CR.PC.PoolColdSim(spec, pf, noise, kedge=ke, kcloud=kc); s.alpha = alpha
        pol = RB.PB.make_policy("pool_joint", float(k), lam=float(l)); s.reset()
        while not s.done: RB.PB.apply(s, pol(s))
    else: raise ValueError(me)
    m = metrics(s, s.objectives())
    return dict(setting=st, kedge=ke, kcloud=kc, kcap=sorted(set(map(int, s.kcap))), suite=su, cell=c, d=d, method=me, primary=m["primary"], viol=m["viol"],
                E_rel=m["E_rel"], cold_rate=s.cold_rate(), load=CR.load_of(spec, pf), groups=m["group_means"], fairness=m["fairness"], valid=CR.valid(s), **extra)


LABS = [("FIFO Evict", lambda m: m.startswith("fifo_evict")), ("Pool-Joint", lambda m: m.startswith("pool_joint")), ("RPJ", lambda m: m.startswith("rpj")),
        ("GOODRL-adapted (3 seeds)", lambda m: m.startswith("goodrl_s")), ("RPES (3 seeds)", lambda m: m.startswith("rpes_s")), ("A1 (5 seeds)", lambda m: m.startswith("a1_s"))]
COMP = ["RPES (3 seeds)", "GOODRL-adapted (3 seeds)", "RPJ", "FIFO Evict"]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); r_ = 0.0
    for r, i in enumerate(o): r_ = max(r_, min(1.0, (len(ps) - r) * ps[i])); adj[i] = r_
    return adj


def summarise(E):
    out = dict(note=__doc__, settings={"S_tight": "edge 1 / cloud 2", "S_ref": "edge 1 / cloud 3 (existing sealed data)", "S_loose": "edge 2 / cloud 4"},
               holm_family="per setting: A1 vs {RPES, GOODRL, RPJ, FIFO Evict} x 4 suites (16 tests)", by_setting={})
    for st in ("S_tight", "S_ref", "S_loose"):
        R = [r for r in E if r["setting"] == st]; o = out["by_setting"][st] = dict(suites={}); tests = []
        for su in SV.SUITES:
            Rs = [r for r in R if r["suite"] == su]; ks = sorted({(r["cell"], r["d"]) for r in Rs}); per = {}; os_ = o["suites"][su] = {}
            for lab, sel in LABS:
                ms = sorted({r["method"] for r in Rs if sel(r["method"])}); D = {me: {(r["cell"], r["d"]): r for r in Rs if r["method"] == me} for me in ms}
                assert ms and all(sorted(D[me]) == ks for me in ms), (st, su, lab)
                avg = lambda f: np.mean([[D[me][k][f] for k in ks] for me in ms], 0)
                v = {f: float(avg(f).mean()) for f in ("primary", "viol", "cold_rate", "E_rel", "fairness")}
                for g in ("energy", "balanced", "delay"): v[f"G_{g}"] = float(np.nanmean(np.mean([[D[me][k]["groups"].get(g, np.nan) for k in ks] for me in ms], 0)))
                if len(ms) > 1: v["cost_sd_over_seeds"] = float(np.std([np.mean([D[me][k]["primary"] for k in ks]) for me in ms], ddof=1))
                os_[lab] = v; per[lab] = avg("primary")
            a = per["A1 (5 seeds)"]
            for lab in COMP:
                p = float(wilcoxon(a, per[lab]).pvalue) if np.any(a != per[lab]) else 1.0
                os_[lab]["A1_vs"] = dict(A1_cost_reduction=float(1 - a.mean() / per[lab].mean()), A1_wins=int((a < per[lab]).sum()), n=len(ks), p=p); tests.append((su, lab, p))
        for (su, lab, _), h in zip(tests, holm([t[2] for t in tests])): o["suites"][su][lab]["A1_vs"]["p_holm"] = float(h)
        o["4-suite mean"] = {lab: {f: float(np.mean([o["suites"][su][lab][f] for su in SV.SUITES])) for f in ("primary", "viol", "cold_rate", "E_rel", "fairness", "G_energy", "G_balanced", "G_delay")}
                             for lab, _ in LABS}
        for lab in COMP:
            o["4-suite mean"][lab]["A1_cost_reduction_mean"] = float(np.mean([o["suites"][su][lab]["A1_vs"]["A1_cost_reduction"] for su in SV.SUITES]))
            o["4-suite mean"][lab]["suites_A1_better_holm_0.05"] = int(sum(o["suites"][su][lab]["A1_vs"]["p_holm"] < 0.05 and o["suites"][su][lab]["A1_vs"]["A1_cost_reduction"] > 0 for su in SV.SUITES))
            o["4-suite mean"][lab]["suites_A1_worse_holm_0.05"] = int(sum(o["suites"][su][lab]["A1_vs"]["p_holm"] < 0.05 and o["suites"][su][lab]["A1_vs"]["A1_cost_reduction"] < 0 for su in SV.SUITES))
    out["trend"] = {lab: {st: dict(cost=out["by_setting"][st]["4-suite mean"][lab]["primary"], cold=out["by_setting"][st]["4-suite mean"][lab]["cold_rate"],
                                   A1_red=out["by_setting"][st]["4-suite mean"][lab].get("A1_cost_reduction_mean")) for st in ("S_tight", "S_ref", "S_loose")} for lab, _ in LABS}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]; assert CR.RHO_MODE == "ref"
    if cmd == "preflight":
        jobs = [(st, su, c, 0, me) for st in ("S_tight", "S_ref", "S_loose") for su, c in (("dev_mix", 0), ("dev_mix", 3), ("sipht", 1))
                for me in ("a1_s0", "rpj_k0.7_l4.0", "fifo_evict_k0.5_l2.0", "pool_joint_k0.5_l4.0")]
        with mp.get_context("fork").Pool(10) as p: E = p.map(run, jobs)
        for st in ("S_tight", "S_ref", "S_loose"):
            R = [r for r in E if r["setting"] == st]
            print(st, "kcap values", sorted({tuple(r["kcap"]) for r in R}), "| cold", {me[:10]: round(float(np.mean([r["cold_rate"] for r in R if r["method"] == me])), 3) for me in sorted({r["method"] for r in R})},
                  "| cost", {me[:10]: round(float(np.mean([r["primary"] for r in R if r["method"] == me])), 3) for me in sorted({r["method"] for r in R})},
                  "| invalid", sum(sum(r["valid"].values()) + r.get("cache_mismatch", 0) for r in R))
        (HERE / "preflight_cache_sens.json").write_text(json.dumps(E))
    elif cmd == "run":
        t0 = time.time(); M = SV.load_sealed(); S = SV.install(M)
        bad = [k for k, r in S.items() if SV.fingerprint(*[SV.build(r)[i] for i in (0, 2, 3)]) != r["fingerprint"]]
        assert not bad, bad[:5]; print(f"lock + DAG hashes + code hashes + {len(S)} stream fingerprints verified", flush=True)
        jobs = [(st, *k, me) for st in SETTINGS for k in sorted(S) for me in methods(k[0])]; E = []
        with mp.get_context("fork").Pool(10) as p:
            for r in p.imap_unordered(run, jobs, chunksize=2):
                E.append(r)
                if len(E) % 294 == 0: print(f"{time.time() - t0:6.0f}s {len(E)}/{len(jobs)}", flush=True)
        tot = dict(runs=len(E), invalid=sum(sum(r["valid"].values()) for r in E), cache_mismatch=sum(r.get("cache_mismatch", 0) for r in E))
        print("validity:", tot, flush=True)
        (HERE / "sealed_raw_cache_sens.json").write_text(json.dumps(dict(manifest_sha256=SV.sha(SV.MANIFEST), validity=tot, rows=E)))
        print("done", time.time() - t0, flush=True)
    elif cmd == "summary":
        E = json.loads((HERE / "sealed_raw_cache_sens.json").read_text())["rows"]
        ref = json.loads((V5 / "sealed_raw_v5.json").read_text()) + json.loads((V5 / "baselines/sealed_raw_b2.json").read_text())
        ref = [dict(r, setting="S_ref") for r in ref if r["method"].startswith(("fifo_evict", "pool_joint", "rpj", "rpes_s", "a1_s", "goodrl_s"))]
        out = summarise(E + ref); out["validity_sensitivity_runs"] = json.loads((HERE / "sealed_raw_cache_sens.json").read_text())["validity"]
        (HERE / "summary_cache_sens.json").write_text(json.dumps(out, indent=1))
        for lab, v in out["trend"].items():
            print(f"  {lab:26s} " + "  ".join(f"{st}: cost {x['cost']:.3f} cold {x['cold']:.3f}" + (f" A1 red {100 * x['A1_red']:+.1f}%" if x["A1_red"] is not None else "") for st, x in v.items()))
