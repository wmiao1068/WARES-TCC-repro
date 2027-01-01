"""Full v5 sealed table: all methods on the 4 sealed suites, from sealed_raw_v5.json (FIFO Evict,
Pool-Joint, RPJ, RPES 3 seeds, A1 5 seeds), baselines/sealed_raw_b1.json (HEFT, Reactive-MOHEFT-10, PACM-adapted, sealed
ablations) and baselines/sealed_raw_b2.json (GOODRL-adapted, GATES-adapted, 3 seeds each; optional). Read-only: verifies
the manifest lock first; nothing is selected here.
Per suite and method: mean cost (primary C2 SLA cost), viol, cold rate, E_rel, preference-group means (energy w1 <= 0.3,
balanced 0.4-0.6, delay >= 0.7), fairness (worst group); multi-seed methods: per-stream seed average for the paired
tests, mean +- SD over seeds for the cost. A1 (5-seed per-stream average) vs every other method: wins, paired two-sided
Wilcoxon p, cost reduction 1 - A1 / method; Holm-Bonferroni within each suite (family = all comparisons of that suite)
and over all suites x methods (global family). Latency: idle single-thread mean / p95 per decision (latency_a1.json,
baselines/latency_b1.json, baselines/latency_b2.json; mean over the val40 / valm32 / sipht protocol pools).
  python results/tcc_v5/baselines/final_table_v5.py [OUT_NAME] -> results/tcc_v5/OUT_NAME (default sealed_full_table_v5.json)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent; V5 = HERE.parent; sys.path.insert(0, str(V5))
import hashlib                                                                  # noqa: E402
OUTN = sys.argv[1] if len(sys.argv) > 1 else "sealed_full_table_v5.json"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(V5 / "manifest_test_v5.json") == (V5 / "manifest_test_v5.json.sha256").read_text().split()[0]
E = json.loads((V5 / "sealed_raw_v5.json").read_text())
for f in ("sealed_raw_b1.json", "sealed_raw_b2.json"):
    if (HERE / f).exists(): E += json.loads((HERE / f).read_text())
LAB = [("FIFO Evict", lambda m: m.startswith("fifo_evict"), "heuristic"), ("Pool-Joint", lambda m: m.startswith("pool_joint"), "heuristic"),
       ("ReservePool-Joint (RPJ)", lambda m: m.startswith("rpj"), "heuristic"), ("HEFT", lambda m: m == "heft", "heuristic"),
       ("Reactive-MOHEFT-10", lambda m: m == "rmoheft10", "heuristic"), ("PACM-adapted (TCC 2025)", lambda m: m == "pacm", "heuristic"),
       ("GOODRL-adapted (ICLR 2025, 3 seeds)", lambda m: m.startswith("goodrl_s"), "drl"), ("GATES-adapted (IJCAI 2025, 3 seeds)", lambda m: m.startswith("gates_s"), "drl"),
       ("A1 (ours, 5 seeds)", lambda m: m.startswith("a1_s"), "ours"),
       ("RPES = A1 + prior (3 seeds)", lambda m: m.startswith("rpes_s"), "ablation"), ("A2: RPES w/o cache features (s0)", lambda m: m == "a2_nocache", "ablation"),
       ("Pool-ES: RPES w/o reservation slot (s0)", lambda m: m == "pool_es80", "ablation"), ("A3: RPES trained by PPO (s0, final)", lambda m: m == "a3_ppo", "ablation"),
       ("A3: RPES trained by PPO (s0, dev-best)", lambda m: m == "a3_ppo_dev", "ablation")]
SUITES = ["test_m16", "test_m32", "test_sipht", "test_trace"]; G = ("energy", "balanced", "delay")
F = ("primary", "viol", "cold_rate", "E_rel", "fairness")
LAT = {}
for f, keys in ((V5 / "latency_a1.json", {"A1": "A1 (ours, 5 seeds)", "RPES": "RPES = A1 + prior (3 seeds)", "RPJ": "ReservePool-Joint (RPJ)"}),
                (HERE / "latency_b1.json", {"HEFT": "HEFT", "PACM": "PACM-adapted (TCC 2025)", "R-MOHEFT-10": "Reactive-MOHEFT-10"}),
                (HERE / "latency_b2.json", {"GATES": "GATES-adapted (IJCAI 2025, 3 seeds)", "GOODRL": "GOODRL-adapted (ICLR 2025, 3 seeds)", "FIFO Evict": "FIFO Evict",
                                            "Pool-Joint": "Pool-Joint", "Pool-ES": "Pool-ES: RPES w/o reservation slot (s0)", "A1": "A1 (same process as GATES / GOODRL)"})):
    if not f.exists(): continue
    L = json.loads(f.read_text())
    for k, lab in keys.items():
        r = [L[f"{su}/{k}"] for su in ("val40", "valm32", "sipht") if f"{su}/{k}" in L]
        if r: LAT[lab] = dict(mean_ms=float(np.mean([x["mean_ms"] for x in r])), p95_ms=float(np.mean([x["p95_ms"] for x in r])),
                              max_p95_ms=float(max(x["p95_ms"] for x in r)), source=f.name)
for a in ("A2: RPES w/o cache features (s0)", "A3: RPES trained by PPO (s0, final)", "A3: RPES trained by PPO (s0, dev-best)"):
    if "RPES = A1 + prior (3 seeds)" in LAT: LAT[a] = dict(LAT["RPES = A1 + prior (3 seeds)"], note="same network / features as RPES")


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


out = dict(manifest_sha256=sha(V5 / "manifest_test_v5.json"), notes=__doc__, suites={}, latency=LAT)
validity = {}
for r in E:
    v = validity.setdefault(r["method"], dict(runs=0, bad=0)); v["runs"] += 1; v["bad"] += int(sum(r["valid"].values()) + r.get("cache_mismatch", 0))
out["validity"] = dict(total_runs=sum(v["runs"] for v in validity.values()), total_violations=sum(v["bad"] for v in validity.values()), per_method=validity)
allp = []
for su in SUITES:
    R = [r for r in E if r["suite"] == su]; ks = sorted({(r["cell"], r["d"]) for r in R}); o = out["suites"][su] = dict(n=len(ks), methods={})
    per = {}
    for lab, sel, kind in LAB:
        meths = sorted({r["method"] for r in R if sel(r["method"])})
        if not meths: continue
        D = {me: {(r["cell"], r["d"]): r for r in R if r["method"] == me} for me in meths}; assert all(sorted(D[me]) == ks for me in meths), (su, lab)
        avg = lambda f: np.mean([[D[me][k][f] for k in ks] for me in meths], 0)
        gavg = lambda g: np.mean([[D[me][k]["groups"].get(g, np.nan) for k in ks] for me in meths], 0)
        v = {f: float(avg(f).mean()) for f in F}; v.update({f"G_{g}": float(np.nanmean(gavg(g))) for g in G})
        if any("rsv_rate" in D[meths[0]][k] for k in ks[:1]): v["rsv_rate"] = float(avg("rsv_rate").mean())
        if len(meths) > 1: v["cost_sd_over_seeds"] = float(np.std([np.mean([D[me][k]["primary"] for k in ks]) for me in meths], ddof=1)); v["seeds"] = len(meths)
        v["kind"] = kind; v["methods"] = meths; o["methods"][lab] = v; per[lab] = avg("primary")
    a = per["A1 (ours, 5 seeds)"]; comp = [lab for lab in per if lab != "A1 (ours, 5 seeds)"]
    ps = [float(wilcoxon(a, per[l]).pvalue) if np.any(a != per[l]) else 1.0 for l in comp]; hs = holm(ps)
    for l, p, h in zip(comp, ps, hs):
        o["methods"][l]["A1_vs"] = dict(A1_cost_reduction=float(1 - a.mean() / per[l].mean()), A1_wins=int((a < per[l]).sum()), n=len(ks), p=p, p_holm_suite=float(h))
        allp.append((su, l, p))
        if o["methods"][l]["kind"] == "ablation" and l != "RPES = A1 + prior (3 seeds)":      # ablations of RPES: also vs RPES
            b = per["RPES = A1 + prior (3 seeds)"]
            o["methods"][l]["vs_RPES"] = dict(cost_increase=float(per[l].mean() / b.mean() - 1), p=float(wilcoxon(per[l], b).pvalue), RPES_wins=int((b < per[l]).sum()))
hg = holm([x[2] for x in allp])
for (su, l, _), h in zip(allp, hg): out["suites"][su]["methods"][l]["A1_vs"]["p_holm_global"] = float(h)
out["holm_global_family_size"] = len(allp)
labs = [lab for lab, _, _ in LAB if all(lab in out["suites"][su]["methods"] for su in SUITES)]
out["4-suite mean"] = {}
for lab in labs:
    M = [out["suites"][su]["methods"][lab] for su in SUITES]
    v = {f: float(np.mean([m[f] for m in M])) for f in F + tuple(f"G_{g}" for g in G)}
    if "A1_vs" in M[0]:
        v["A1_cost_reduction_mean"] = float(np.mean([m["A1_vs"]["A1_cost_reduction"] for m in M]))
        v["suites_A1_better_holm_global_0.05"] = int(sum(m["A1_vs"]["p_holm_global"] < 0.05 and m["A1_vs"]["A1_cost_reduction"] > 0 for m in M))
        v["suites_A1_worse_holm_global_0.05"] = int(sum(m["A1_vs"]["p_holm_global"] < 0.05 and m["A1_vs"]["A1_cost_reduction"] < 0 for m in M))
    out["4-suite mean"][lab] = v
(V5 / OUTN).write_text(json.dumps(out, indent=1))
print(f"validity: {out['validity']['total_runs']} runs, {out['validity']['total_violations']} violations; Holm global family {len(allp)}")
for su in SUITES:
    print(f"\n{su} (n {out['suites'][su]['n']})\n  {'method':38s} {'cost':>12s} {'viol':>5s} {'cold':>5s} {'E_rel':>5s} {'G_E':>6s} {'G_B':>6s} {'G_D':>6s} {'fair':>6s} {'A1 red.':>7s} {'wins':>5s} {'p_holm(s)':>9s} {'p_holm(g)':>9s}")
    for lab, v in out["suites"][su]["methods"].items():
        c = f"{v['primary']:.3f}" + (f"±{v['cost_sd_over_seeds']:.3f}" if "cost_sd_over_seeds" in v else ""); x = v.get("A1_vs")
        tail = f" {100 * x['A1_cost_reduction']:+6.1f}% {x['A1_wins']:2d}/{x['n']:2d} {x['p_holm_suite']:9.2g} {x['p_holm_global']:9.2g}" if x else "      -"
        print(f"  {lab:38s} {c:>12s} {v['viol']:5.3f} {v['cold_rate']:5.3f} {v['E_rel']:5.2f} {v['G_energy']:6.3f} {v['G_balanced']:6.3f} {v['G_delay']:6.3f} {v['fairness']:6.3f}{tail}")
print("\n4-suite mean")
for lab, v in out["4-suite mean"].items():
    extra = f" A1 red. {100 * v['A1_cost_reduction_mean']:+6.1f}% | A1 sig. better/worse in {v['suites_A1_better_holm_global_0.05']}/{v['suites_A1_worse_holm_global_0.05']} of 4" if "A1_cost_reduction_mean" in v else ""
    lt = LAT.get(lab); lt = f" | {lt['mean_ms']:.3f} ms (p95 {lt['p95_ms']:.3f})" if lt else ""
    print(f"  {lab:38s} cost {v['primary']:.3f} viol {v['viol']:.3f} cold {v['cold_rate']:.3f} E_rel {v['E_rel']:.2f} G_E {v['G_energy']:.3f} G_B {v['G_balanced']:.3f} G_D {v['G_delay']:.3f} fair {v['fairness']:.3f}{extra}{lt}")
print("\nlatency (idle, single thread, per decision):")
for lab, v in LAT.items(): print(f"  {lab:40s} mean {v['mean_ms']:.3f} ms  p95 {v['p95_ms']:.3f} ms  (max p95 {v['max_p95_ms']:.3f})")
