"""Ablation summary table. Per pool: FIFO Evict, ReservePool-Joint (RPJ), Pool-Joint, Pool-ES (80) (dev-selected
baselines, rows of ../eval_rsv_raw_c_gen225.json), RPES main method (3 seeds, gen 225, RSV_RHO=ref: mean +- SD), and each
ablation LABEL (ablations/eval_abl_raw_LABEL.json). Columns: cost, viol, cold, E_rel, reservation rate, preference groups
(energy / balanced / delay), fairness (worst group), gap to RPES = cost / RPES-3-seed-mean - 1 (positive = worse),
% vs RPJ / FIFO (positive = better), paired per-stream comparison with the seed-averaged RPES (wins = streams where the
row is cheaper, Wilcoxon p). Also a 5-pool mean row.
  python .../ablations/summary_abl.py LABEL [LABEL ...] -> ablations/summary_abl.json, printed table"""
import json, sys, numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent; PAR = HERE.parent
SU = ["dev_mix", "dev_mix_m32", "val40", "valm32", "sipht"]
PCS = json.loads((PAR.parent / "pool_es/post_check.json").read_text())["selected"]; RSS = json.loads((PAR / "rsv_base_report.json").read_text())["selected"]
dsu = lambda su: "dev_mix_m32" if su in ("dev_mix_m32", "valm32") else "dev_mix"
SEEDS = {0: "eval_rsv_raw_c_gen225.json", 1: "eval_rsv_raw_seed1_gen225.json", 2: "eval_rsv_raw_seed2_gen225.json"}
RAW = {s: json.loads((PAR / f).read_text()) for s, f in SEEDS.items()}
LABS = sys.argv[1:]; ABL = {l: json.loads((HERE / f"eval_abl_raw_{l}.json").read_text()) for l in LABS}
key = lambda r: (r["cell"], r["d"]); F = ["primary", "viol", "cold_rate", "E_rel", "rsv_rate", "fairness"]
out = {}; agg = {}


def stats(rows, ks):
    v = {f: float(np.mean([rows[k].get(f, 0.0) for k in ks])) for f in F}
    for g in ("energy", "balanced", "delay"): v[f"G_{g}"] = float(np.nanmean([rows[k]["groups"].get(g, np.nan) for k in ks]))
    return v


for su in SU:
    B0 = [r for r in RAW[0] if r["suite"] == su and r["method"] != "rpool_es"]
    base = {lab: {key(r): r for r in B0 if r["method"] == me} for lab, me in
            (("FIFO Evict", PCS[dsu(su)]["fifo_evict"]), ("Pool-Joint", PCS[dsu(su)]["pool_joint"]), ("ReservePool-Joint", RSS[dsu(su)]), ("Pool-ES (80)", "pool_es80"))}
    es = {s: {key(r): r for r in RAW[s] if r["suite"] == su and r["method"] == "rpool_es"} for s in SEEDS}
    ks = sorted(base["FIFO Evict"]); arr = lambda R_: np.array([R_[k]["primary"] for k in ks])
    fx, rx = arr(base["FIFO Evict"]), arr(base["ReservePool-Joint"]); eavg = np.mean([arr(es[s]) for s in SEEDS], 0); em = eavg.mean()
    rows = dict(base); rows.update({l: {key(r): r for r in ABL[l] if r["suite"] == su} for l in LABS})
    o = out[su] = {}
    for lab, R_ in rows.items():
        x = arr(R_); v = stats(R_, ks)
        v.update(gap_rpes=float(x.mean() / em - 1), vs_rpj=float(1 - x.mean() / rx.mean()), vs_fifo=float(1 - x.mean() / fx.mean()),
                 wins_vs_rpes=int((x < eavg).sum()), n=len(ks), p_vs_rpes=float(wilcoxon(x, eavg).pvalue) if np.any(x != eavg) else 1.0)
        o[lab] = v
    per = [stats(es[s], ks) for s in SEEDS]
    m = {f: float(np.mean([p[f] for p in per])) for f in per[0]}; sd = {f: float(np.std([p[f] for p in per], ddof=1)) for f in per[0]}
    m.update(gap_rpes=0.0, vs_rpj=float(1 - em / rx.mean()), vs_fifo=float(1 - em / fx.mean()), n=len(ks)); o["RPES (3 seeds)"] = dict(mean=m, sd=sd, per_seed=per)
    for lab in list(rows) + ["RPES (3 seeds)"]:
        v = o[lab]["mean"] if lab == "RPES (3 seeds)" else o[lab]; agg.setdefault(lab, []).append(v)

out["5-pool mean"] = {lab: {f: float(np.mean([v[f] for v in L])) for f in ("primary", "viol", "cold_rate", "E_rel", "fairness", "gap_rpes")} for lab, L in agg.items()}
order = ["FIFO Evict", "Pool-Joint", "ReservePool-Joint", "Pool-ES (80)", "RPES (3 seeds)"] + LABS
for su in SU + ["5-pool mean"]:
    print(f"\n{su}")
    print(f"  {'method':20s} {'cost':>13s} {'viol':>6s} {'cold':>6s} {'E_rel':>5s} {'fair':>6s}" + ("" if su == "5-pool mean" else f" {'rsv':>5s} {'G_E':>6s} {'G_B':>6s} {'G_D':>6s}")
          + f" {'vsRPES':>7s}" + ("" if su == "5-pool mean" else f" {'vsRPJ':>7s} {'vsFIFO':>7s}  wins/p vs RPES(seed-avg)"))
    for lab in order:
        if su == "5-pool mean":
            v = out[su][lab]; print(f"  {lab:20s} {v['primary']:13.3f} {v['viol']:6.3f} {v['cold_rate']:6.3f} {v['E_rel']:5.2f} {v['fairness']:6.3f} {100 * v['gap_rpes']:+6.1f}%"); continue
        if lab == "RPES (3 seeds)":
            v, sd = out[su][lab]["mean"], out[su][lab]["sd"]; c = f"{v['primary']:.3f}±{sd['primary']:.3f}"; tail = ""
        else:
            v = out[su][lab]; c = f"{v['primary']:.3f}"; tail = f"  {v['wins_vs_rpes']}/{v['n']} p {v['p_vs_rpes']:.2g}"
        print(f"  {lab:20s} {c:>13s} {v['viol']:6.3f} {v['cold_rate']:6.3f} {v['E_rel']:5.2f} {v['fairness']:6.3f} {v['rsv_rate']:5.2f} {v['G_energy']:6.3f} "
              f"{v['G_balanced']:6.3f} {v['G_delay']:6.3f} {100 * v['gap_rpes']:+6.1f}% {100 * v['vs_rpj']:+6.1f}% {100 * v['vs_fifo']:+6.1f}%{tail}")
(HERE / "summary_abl.json").write_text(json.dumps(out, indent=1))
