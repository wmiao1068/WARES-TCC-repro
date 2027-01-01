"""A1 (NoPrior ReservePool-ES, logit = MLP(x)) 3-seed confirmation table. Per pool: FIFO Evict and
ReservePool-Joint (dev-selected, rows of ../eval_rsv_raw_c_gen225.json), RPES main method (3 seeds, gen 225) and A1 (seeds
given as eval_abl_raw_LABEL.json labels, gen 225), both as mean +- SD over seeds. Columns: cost, viol, cold, E_rel,
reservation rate, preference groups (energy / balanced / delay), fairness, gap of A1 to RPES, % vs RPJ / FIFO, and paired
per-stream Wilcoxon tests of the seed-averaged A1 against seed-averaged RPES, RPJ and FIFO (wins = streams where A1 is
cheaper); per-seed A1 gap to RPES. Also a 5-pool mean row. RSV_RHO=ref throughout.
  python .../ablations/summary_a1.py LABEL_SEED0 LABEL_SEED1 LABEL_SEED2 -> ablations/summary_a1.json, printed table"""
import json, sys, numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent; PAR = HERE.parent
SU = ["dev_mix", "dev_mix_m32", "val40", "valm32", "sipht"]
PCS = json.loads((PAR.parent / "pool_es/post_check.json").read_text())["selected"]; RSS = json.loads((PAR / "rsv_base_report.json").read_text())["selected"]
dsu = lambda su: "dev_mix_m32" if su in ("dev_mix_m32", "valm32") else "dev_mix"
RAW = [json.loads((PAR / f).read_text()) for f in ("eval_rsv_raw_c_gen225.json", "eval_rsv_raw_seed1_gen225.json", "eval_rsv_raw_seed2_gen225.json")]
LABS = sys.argv[1:]; A1 = [json.loads((HERE / f"eval_abl_raw_{l}.json").read_text()) for l in LABS]
key = lambda r: (r["cell"], r["d"]); F = ["primary", "viol", "cold_rate", "E_rel", "rsv_rate", "fairness"]
G = ("energy", "balanced", "delay"); out = {}; agg = {}


def stats(rows, ks):
    v = {f: float(np.mean([rows[k].get(f, 0.0) for k in ks])) for f in F}
    for g in G: v[f"G_{g}"] = float(np.nanmean([rows[k]["groups"].get(g, np.nan) for k in ks]))
    return v


def ptest(x, y): return float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0


for su in SU:
    B0 = [r for r in RAW[0] if r["suite"] == su]
    fifo = {key(r): r for r in B0 if r["method"] == PCS[dsu(su)]["fifo_evict"]}; rpj = {key(r): r for r in B0 if r["method"] == RSS[dsu(su)]}
    rp = [{key(r): r for r in R if r["suite"] == su and r["method"] == "rpool_es"} for R in RAW]
    a1 = [{key(r): r for r in R if r["suite"] == su} for R in A1]
    ks = sorted(fifo); arr = lambda R_: np.array([R_[k]["primary"] for k in ks])
    assert all(sorted(d) == ks for d in rp + a1 + [rpj])
    fx, rx = arr(fifo), arr(rpj); ravg = np.mean([arr(d) for d in rp], 0); aavg = np.mean([arr(d) for d in a1], 0); rm = ravg.mean()
    o = out[su] = {}
    for lab, R_ in (("FIFO Evict", fifo), ("ReservePool-Joint", rpj)):
        x = arr(R_); v = stats(R_, ks); v.update(gap_rpes=float(x.mean() / rm - 1), vs_rpj=float(1 - x.mean() / rx.mean()), vs_fifo=float(1 - x.mean() / fx.mean())); o[lab] = dict(mean=v)
    for lab, D, avg in (("RPES (3 seeds)", rp, ravg), (f"A1 NoPrior ({len(a1)} seeds)", a1, aavg)):
        per = [stats(d, ks) for d in D]
        m = {f: float(np.mean([p[f] for p in per])) for f in per[0]}; sd = {f: float(np.std([p[f] for p in per], ddof=1)) if len(per) > 1 else 0.0 for f in per[0]}
        m.update(gap_rpes=float(avg.mean() / rm - 1), vs_rpj=float(1 - avg.mean() / rx.mean()), vs_fifo=float(1 - avg.mean() / fx.mean()))
        o[lab] = dict(mean=m, sd=sd, per_seed=per, per_seed_gap_rpes=[float(arr(d).mean() / rm - 1) for d in D])
    o["tests_A1"] = dict(n=len(ks), **{f"{nm}_wins": int((aavg < y).sum()) for nm, y in (("vs_rpes", ravg), ("vs_rpj", rx), ("vs_fifo", fx))},
                         **{f"{nm}_p": ptest(aavg, y) for nm, y in (("vs_rpes", ravg), ("vs_rpj", rx), ("vs_fifo", fx))})
    for lab in [l for l in o if l != "tests_A1"]: agg.setdefault(lab, []).append(o[lab]["mean"])
out["5-pool mean"] = {lab: {f: float(np.mean([v[f] for v in L])) for f in ("primary", "viol", "cold_rate", "E_rel", "fairness", "G_energy", "G_balanced", "G_delay", "gap_rpes", "vs_rpj", "vs_fifo")} for lab, L in agg.items()}
for su in SU:
    print(f"\n{su}\n  {'method':20s} {'cost':>13s} {'viol':>6s} {'cold':>6s} {'E_rel':>5s} {'fair':>6s} {'rsv':>5s} {'G_E':>6s} {'G_B':>6s} {'G_D':>6s} {'vsRPES':>7s} {'vsRPJ':>7s} {'vsFIFO':>7s}")
    for lab, d in out[su].items():
        if lab == "tests_A1": continue
        v, sd = d["mean"], d.get("sd"); c = f"{v['primary']:.3f}" + (f"±{sd['primary']:.3f}" if sd else "")
        print(f"  {lab:20s} {c:>13s} {v['viol']:6.3f} {v['cold_rate']:6.3f} {v['E_rel']:5.2f} {v['fairness']:6.3f} {v['rsv_rate']:5.2f} {v['G_energy']:6.3f} "
              f"{v['G_balanced']:6.3f} {v['G_delay']:6.3f} {100 * v['gap_rpes']:+6.1f}% {100 * v['vs_rpj']:+6.1f}% {100 * v['vs_fifo']:+6.1f}%")
    t = out[su]["tests_A1"]; a = [l for l in out[su] if l.startswith("A1")][0]
    print(f"  A1 seed-avg paired: vs RPES {t['vs_rpes_wins']}/{t['n']} p {t['vs_rpes_p']:.2g} | vs RPJ {t['vs_rpj_wins']}/{t['n']} p {t['vs_rpj_p']:.2g} | "
          f"vs FIFO {t['vs_fifo_wins']}/{t['n']} p {t['vs_fifo_p']:.2g} | per-seed gap to RPES " + " ".join(f"{100 * g:+.1f}%" for g in out[su][a]["per_seed_gap_rpes"]))
print("\n5-pool mean")
for lab, v in out["5-pool mean"].items():
    print(f"  {lab:20s} cost {v['primary']:.3f} viol {v['viol']:.3f} cold {v['cold_rate']:.3f} E_rel {v['E_rel']:.2f} fair {v['fairness']:.3f} "
          f"G_E {v['G_energy']:.3f} G_B {v['G_balanced']:.3f} G_D {v['G_delay']:.3f} vsRPES {100 * v['gap_rpes']:+.1f}% vsRPJ {100 * v['vs_rpj']:+.1f}% vsFIFO {100 * v['vs_fifo']:+.1f}%")
(HERE / "summary_a1.json").write_text(json.dumps(out, indent=1))
