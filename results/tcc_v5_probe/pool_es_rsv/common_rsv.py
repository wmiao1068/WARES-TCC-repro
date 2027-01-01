"""ReservePool probe common pieces (2026-11-27). Re-uses pool_es/common.py (suites, stream / noise / alpha builders,
training streams, causal rate estimate) and adds
  * the unseen-family suite `sipht`: 16 machines, recalibrated bursty arrivals + cold start, 40 workflows drawn from the
    12 fresh SIPHT DAGs of sipht_dev/ (gen_sipht_dev.py, new seed namespace; the sealed test split is never read),
    6 cells x 3 streams, seeds 22000 + 100 c + d;
  * SIPHT container images: a 5th image family (images 20-24). Done by a runtime registration on the imported
    cloud_stream_v5 module (FAMS.index('SIPHT') -> 4, NIMG 25); iteration over FAMS still yields the 4 known families,
    and images 0-19 of the known families are unchanged (checked in diag_lowload.py: identical costs to pool_es);
  * measured stream load (total work / (arrival span x total speed)) used to split low / high load streams.
The registration happens at import, before any fork, so worker processes inherit it."""
from __future__ import annotations

import json, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT / "results/tcc_v5_probe/pool_es", HERE):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import common as CM                             # noqa: E402  (pool_es/common.py)
C = CM.C; PC = CM.PC
from cloud_stream_v4 import draw_stream_noise   # noqa: E402


class _Fams(list):
    def index(self, x, *a):
        return 4 if x == "SIPHT" else super().index(x, *a)


if not isinstance(C.FAMS, _Fams):
    C.FAMS = _Fams(C.FAMS); C.NIMG = 25

SUITES = dict(CM.SUITES, sipht=(22000, 16, 3, "sipht"))
_SIPHT = None


def sipht_pool():
    global _SIPHT
    if _SIPHT is None:
        from cloud_env_v3 import load_dax
        m = json.loads((HERE / "sipht_dev" / "manifest_sipht_dev.json").read_text())
        _SIPHT = [load_dax(str(HERE / "sipht_dev" / r["dax_path"]), "SIPHT", r["record_id"]) for r in m["records"]]
    return _SIPHT


def make_spec(suite, c, d):
    if suite != "sipht": return CM.make_spec(suite, c, d)
    base, m, _, _ = SUITES[suite]; sg = C.CELLS_SIGMA[c % 2]; seed = base + 100 * c + d; pf = C.platform(m)
    spec = C.make_bursty_stream(sipht_pool(), pf, seed, n=40)
    return spec, pf, draw_stream_noise(spec, sg, seed), np.random.default_rng(55_000 + seed).choice(C.ALPHAS, size=40)


def suite_jobs(suite):
    return [(suite, c, d) for c in range(C.N_CELLS) for d in range(SUITES[suite][2])]


def load_of(spec, pf):
    span = spec.arrivals[-1] - spec.arrivals[0]
    return float(sum(w.work.sum() for w in spec.workflows) / (span * pf.speed.sum()))


fifo_sim, pool_sim, train_spec = CM.fifo_sim, CM.pool_sim, CM.train_spec
RHO_MODE = os.environ.get("RSV_RHO", "ref")      # "ref" (pool_es: constant MEAN_WORK_REF) | "causal" (2026-11-27)


def rate_est_causal(sim):
    """(rho_hat, trend) with the constant MEAN_WORK_REF replaced by a causal online estimate of the mean workflow work:
    bias-corrected EWMA (weight max(EW_LONG, 1/(k+1))) over the nominal total work of the ALREADY ARRIVED workflows
    k < n only (no future information); rho_hat = (work_ewma / gap_ewma) / total speed, gap prior = work_ewma /
    (RHO_BAR x total speed) so the prior rho_hat is RHO_BAR for any family. Trend unchanged (cap-independent)."""
    arr = sim.spec.arrivals; n = max(int(np.searchsorted(arr, sim.now + 1e-12, side="right")), 1)
    if getattr(sim, "_rk_c", None) != n:
        W = [sim.spec.workflows[k].work.sum() for k in range(n)]; we = float(W[0])
        for k in range(1, n):
            a = max(C.EW_LONG, 1.0 / (k + 1)); we = (1 - a) * we + a * float(W[k])
        S = float(sim.pf.speed.sum()); cap = S / we; g0 = 1.0 / (C.RHO_BAR * cap); gs = gl = g0
        for k in range(1, n):
            gap = arr[k] - arr[k - 1]; gs = (1 - C.EW_SHORT) * gs + C.EW_SHORT * gap; gl = (1 - C.EW_LONG) * gl + C.EW_LONG * gap
        sim._rk_c = n; sim._rv_c = (gs, gl, float(arr[n - 1]), cap)
    gs, gl, last, cap = sim._rv_c; op = sim.now - last
    rs, rl = 1.0 / max(gs, op), 1.0 / max(gl, op)
    return rl / cap, float(np.log(rs / rl))


def rate_est(sim):
    return rate_est_causal(sim) if RHO_MODE == "causal" else CM.rate_est(sim)


def valid(sim):
    """5 schedule checks: precedence, machine overlap, start before arrival, duration shorter than work / speed x noise, NaN."""
    bad = dict(prec=0, overlap=0, arr=0, dur=0, nan=0); ivs = {k: [] for k in range(sim.pf.m)}
    for i, wf in enumerate(sim.spec.workflows):
        for t in range(wf.n):
            a, b, k = sim.sta[i][t], sim.fin[i][t], sim.asg[i][t]
            if np.isnan(a) or np.isnan(b) or k < 0: bad["nan"] += 1; continue
            ivs[k].append((a, b)); bad["arr"] += int(a < sim.spec.arrivals[i] - 1e-9)
            bad["prec"] += int(sum(a < sim.fin[i][j] - 1e-9 for j, _ in sim.info[i]["preds"][t]))
            bad["dur"] += int(b - a < wf.work[t] / sim.pf.speed[k] * sim.noise[i][0][t] - 1e-9)
    for L in ivs.values():
        L.sort(); bad["overlap"] += int(sum(y[0] < x[1] - 1e-9 for x, y in zip(L, L[1:])))
    return bad
