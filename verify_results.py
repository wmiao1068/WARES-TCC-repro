"""Recompute the reported statistics from the raw evaluation records (no scheduler is run) and check them against the
saved summaries:
  1. main comparison: results/tcc_v5/baselines/final_table_v5.py is rerun on the raw sealed records (sealed_raw_v5.json,
     baselines/sealed_raw_b1.json, baselines/sealed_raw_b2.json) and compared with results/tcc_v5/sealed_full_table_v5.json
     (mean cost per suite, cost reductions, paired Wilcoxon tests, Holm-Bonferroni over the 52 tests of the sealed family);
  2. ablations: each single-component variant against its parent on the same streams, Holm over the 24 ablation tests;
  3. warm-pool capacity sensitivity: recomputed from sealed_raw_cache_sens.json and compared with summary_cache_sens.json;
  4. development-pool mechanism diagnostic: summary of mech_dev_probe.json recomputed from its per-run records.
Exits with status 1 on any mismatch.
  python verify_results.py"""
import importlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
V5 = ROOT / "results/tcc_v5"
os.environ.setdefault("RSV_RHO", "ref")
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "results/tcc_v5_probe/pool_es_rsv"), os.environ.get("PYTHONPATH", "")])
SUITES = ["test_m16", "test_m32", "test_sipht", "test_trace"]
SU = {"test_m16": "M16", "test_m32": "M32", "test_sipht": "SIPHT", "test_trace": "Trace"}
FAIL = []


def same(a, b, path="", skip=("note", "notes")):
    """Recursive comparison of two JSON values (floats: relative tolerance 1e-9)."""
    if isinstance(a, dict):
        if set(a) - set(skip) != set(b) - set(skip):
            FAIL.append(f"{path}: keys differ")
            return
        for k in a:
            if k not in skip:
                same(a[k], b[k], f"{path}/{k}", skip)
    elif isinstance(a, list):
        if len(a) != len(b):
            FAIL.append(f"{path}: length differs")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]", skip)
    elif isinstance(a, float) or isinstance(b, float):
        equal = a == b or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12))
        if not equal:
            FAIL.append(f"{path}: {a} != {b}")
    elif a != b:
        FAIL.append(f"{path}: {a} != {b}")


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = running
    return adj


def check(name, n_before):
    result = "OK" if len(FAIL) == n_before else f"{len(FAIL) - n_before} MISMATCH(ES)"
    print(f"  -> {name}: {result}\n")


def load_json(path):
    return json.loads(Path(path).read_text())


# Main comparison (52-test Holm family)
print("1. Main sealed comparison (recomputed from the raw sealed records)")
n0 = len(FAIL)
(ROOT / "outputs").mkdir(exist_ok=True)
subprocess.run([sys.executable, str(V5 / "baselines/final_table_v5.py"), "../../outputs/recomputed_full_table.json"],
               check=True, stdout=subprocess.DEVNULL)
NEW = load_json(ROOT / "outputs/recomputed_full_table.json")
OLD = load_json(V5 / "sealed_full_table_v5.json")
same(NEW, OLD, "sealed_full_table")
NAME = {"FIFO Evict": "FIFO Evict", "Pool-Joint": "Pool-Joint", "ReservePool-Joint (RPJ)": "RPJ", "HEFT": "HEFT",
        "Reactive-MOHEFT-10": "R-MOHEFT-10", "PACM-adapted (TCC 2025)": "PACM-adapted",
        "GOODRL-adapted (ICLR 2025, 3 seeds)": "GOODRL-adapted", "A1 (ours, 5 seeds)": "WARES"}
BASE = [k for k in NAME if k != "A1 (ours, 5 seeds)"]
print(f"  runs {NEW['validity']['total_runs']}, invalid {NEW['validity']['total_violations']}; "
      f"Holm family {NEW['holm_global_family_size']} tests")
print(f"  {'method':16s} " + " ".join(f"{SU[s]:>7s}" for s in SUITES)
      + "   4-suite   WARES reduction  Holm p (M16/M32/SIPHT/Trace)")
for k, nm in NAME.items():
    costs = [NEW["suites"][s]["methods"][k]["primary"] for s in SUITES]
    m4 = NEW["4-suite mean"][k]
    line = f"  {nm:16s} " + " ".join(f"{x:7.3f}" for x in costs) + f"   {m4['primary']:7.3f}"
    if nm != "WARES":
        pvals = " ".join(f"{NEW['suites'][s]['methods'][k]['A1_vs']['p_holm_global']:.1e}" for s in SUITES)
        line += f"   {100 * m4['A1_cost_reduction_mean']:6.1f}%        " + pvals
    print(line)
nsig = sum(NEW["suites"][s]["methods"][k]["A1_vs"]["p_holm_global"] < 0.05 for k in BASE for s in SUITES)
print(f"  WARES vs the 7 baselines: {nsig} of {len(BASE) * 4} comparisons significant after Holm (global family)")
check("matches results/tcc_v5/sealed_full_table_v5.json", n0)

# Ablations (24-test Holm family)
print("2. Ablations (variant vs parent on the same streams; multi-seed methods averaged per stream)")
E = (load_json(V5 / "sealed_raw_v5.json") + load_json(V5 / "baselines/sealed_raw_b1.json")
     + load_json(V5 / "baselines/sealed_raw_b2.json"))
SEL = {"a1": lambda m: m.startswith("a1_s"), "rpes": lambda m: m.startswith("rpes_s"),
       "gates": lambda m: m.startswith("gates_s"), "a2": lambda m: m == "a2_nocache",
       "poolES": lambda m: m == "pool_es80", "a3": lambda m: m == "a3_ppo", "a3dev": lambda m: m == "a3_ppo_dev"}


def stream_cost(key, su):
    rows_ = [r for r in E if r["suite"] == su and SEL[key](r["method"])]
    methods = sorted({r["method"] for r in rows_})
    keys = sorted({(r["cell"], r["d"]) for r in rows_})
    per = {me: {(r["cell"], r["d"]): r["primary"] for r in rows_ if r["method"] == me} for me in methods}
    return keys, np.mean([[per[me][k] for k in keys] for me in methods], 0)


PAIRS = [("poolES", "rpes", "WARES+Prior w/o reservation"), ("a2", "rpes", "WARES+Prior w/o warm-pool feat."),
         ("a3", "rpes", "WARES+Prior (PPO, final)"), ("a3dev", "rpes", "WARES+Prior (PPO, dev-best)"),
         ("rpes", "a1", "WARES+Prior vs. WARES"), ("gates", "a1", "WARES-Attn vs. WARES")]
rows, ps = [], []
for k, p, lab in PAIRS:
    for su in SUITES:
        kx, x = stream_cost(k, su)
        ky, y = stream_cost(p, su)
        assert kx == ky
        rows.append((lab, su, 100 * (x.mean() / y.mean() - 1)))
        ps.append(float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0)
hp = holm(ps)
print(f"  {'variant (parent)':32s} " + "  ".join(f"{SU[s]:>16s}" for s in SUITES) + "   (cost change %, Holm p)")
for i in range(0, len(rows), 4):
    print(f"  {rows[i][0]:32s} " + "  ".join(f"{rows[i + j][2]:+6.1f}% p={hp[i + j]:.1e}" for j in range(4)))
print(f"  {sum(h < 0.05 for h in hp)} of {len(hp)} ablation tests significant after Holm\n")

# Warm-pool capacity sensitivity
print("3. Warm-pool capacity sensitivity (recomputed from sealed_raw_cache_sens.json + the reference-setting sealed records)")
n0 = len(FAIL)
sys.path[:0] = [str(V5 / "sensitivity_cache"), str(ROOT / "results/tcc_v5_probe/pool_es_rsv")]
CSN = importlib.import_module("cache_sens")  # the module has a __main__ guard; only its summary function is used
raw = load_json(V5 / "sensitivity_cache/sealed_raw_cache_sens.json")
ref_rows = load_json(V5 / "sealed_raw_v5.json") + load_json(V5 / "baselines/sealed_raw_b2.json")
ref = [dict(r, setting="S_ref") for r in ref_rows
       if r["method"].startswith(("fifo_evict", "pool_joint", "rpj", "rpes_s", "a1_s", "goodrl_s"))]
CS = CSN.summarise(raw["rows"] + ref)
CS["validity_sensitivity_runs"] = raw["validity"]
same(CS, load_json(V5 / "sensitivity_cache/summary_cache_sens.json"), "summary_cache_sens")
for st, nm in (("S_tight", "edge 1 / cloud 2"), ("S_ref", "edge 1 / cloud 3"), ("S_loose", "edge 2 / cloud 4")):
    m = CS["by_setting"][st]["4-suite mean"]
    print(f"  {nm}: WARES cost {m['A1 (5 seeds)']['primary']:.3f}; "
          f"reduction vs RPJ {100 * m['RPJ']['A1_cost_reduction_mean']:.1f}%, "
          f"vs GOODRL-adapted {100 * m['GOODRL-adapted (3 seeds)']['A1_cost_reduction_mean']:.1f}%, "
          f"vs FIFO Evict {100 * m['FIFO Evict']['A1_cost_reduction_mean']:.1f}%")
check("matches results/tcc_v5/sensitivity_cache/summary_cache_sens.json", n0)

# Development-pool mechanism diagnostic
print("4. Development-pool mechanism diagnostic (validation pool, not the sealed test set)")
n0 = len(FAIL)
MP = load_json(V5 / "paper_prep/mech_dev_probe.json")
R = MP["runs"]
S = {}
for me in dict.fromkeys(r["method"] for r in R):
    X = [r for r in R if r["method"] == me]
    nc = max(sum(r["n_cold"] for r in X), 1)
    S[me] = dict(primary=float(np.mean([r["primary"] for r in X])),
                 viol=float(np.mean([r["viol"] for r in X])),
                 cold_rate=float(np.mean([r["cold_rate"] for r in X])),
                 wait=float(np.mean([r["wait"] for r in X])),
                 overlap_share=float(sum(r["tr_overlap"] for r in X) / max(sum(r["tr_total"] for r in X), 1e-12)),
                 rsv_rate=float(np.mean([r["rsv_rate"] for r in X])),
                 cross_share=float(sum(r["cold_cross"] for r in X) / nc),
                 self_share=float(sum(r["cold_self"] for r in X) / nc),
                 cold_cross_per_stream=float(np.mean([r["cold_cross"] for r in X])),
                 n_cold_per_stream=float(np.mean([r["n_cold"] for r in X])))
W = [m for m in S if m.startswith("wares_s")]
S["wares_mean"] = {k: float(np.mean([S[m][k] for m in W])) for k in S[W[0]]}
same(S, MP["summary"], "mech_dev_probe.summary")
I, N, P_, Wm = S["rpj:idle_only"], S["rpj:reserve_noprefetch"], S["rpj:reserve_prefetch"], S["wares_mean"]
print(f"  RPJ idle-only -> reserve without prefetch: cost {100 * (N['primary'] / I['primary'] - 1):+.1f}%, "
      f"wait {100 * (N['wait'] / I['wait'] - 1):+.1f}%")
print(f"  RPJ idle-only -> reserve with prefetch:    cost {100 * (P_['primary'] / I['primary'] - 1):+.1f}%, "
      f"wait {100 * (P_['wait'] / I['wait'] - 1):+.1f}%, transfer overlap {100 * P_['overlap_share']:.1f}%")
print(f"  cross-workflow eviction cold starts per stream: RPJ {P_['cold_cross_per_stream']:.0f} -> "
      f"WARES {Wm['cold_cross_per_stream']:.0f}; reservation rate {100 * P_['rsv_rate']:.1f}% -> "
      f"{100 * Wm['rsv_rate']:.1f}%; runs {MP['validity']['runs']}, invalid {MP['validity']['invalid']}")
check("matches results/tcc_v5/paper_prep/mech_dev_probe.json", n0)

if FAIL:
    print("MISMATCHES:\n  " + "\n  ".join(FAIL[:30]))
    sys.exit(1)
print("ALL CHECKS PASSED: the saved summaries are reproduced from the raw records.")
