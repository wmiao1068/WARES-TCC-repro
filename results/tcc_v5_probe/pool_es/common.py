"""Pool-ES probe common pieces (2026-11-27): suites (dev_mix, dev_mix_m32 + route-1 val40 / valm32), simulator builders
for the FIFO (cloud_stream_v5.ColdSimV5) and the ready-pool (readypool/pool_cold_sim.PoolColdSim) environments on exactly
the same stream / noise / alpha, and a causal online arrival-rate estimate for the pool simulator (same formula as
ColdSimV5.rate_est: reads arrivals <= now only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT, ROOT / "results/tcc_v5_probe/route1", ROOT / "results/tcc_v5_probe/readypool", ROOT / "results/tcc_v5_probe/pq_queue"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import cloud_stream_v5 as C                    # noqa: E402
import pool_cold_sim as PC                     # noqa: E402
import pq_cold_sim as Q                        # noqa: E402
from cloud_stream_v4 import draw_stream_noise  # noqa: E402

# suite -> (base seed, machines, streams per cell, pool); 6 cells, cell c -> sigma (0, 0.2)[c % 2], seed base + 100 c + d
SUITES = {"dev_mix": (21000, 16, 4, "dev_mix"), "dev_mix_m32": (21500, 32, 3, "dev_mix"),
          "val40": (18000, 16, 3, "val"), "valm32": (18000, 32, 3, "val")}


def _pool(name):
    import stream_rl_v4 as S
    return Q.dev_mix_pool() if name == "dev_mix" else S.pools()[1]


def make_spec(suite, c, d):
    base, m, _, pn = SUITES[suite]; sg = C.CELLS_SIGMA[c % 2]; seed = base + 100 * c + d; pf = C.platform(m)
    spec = C.make_bursty_stream(_pool(pn), pf, seed, n=40)
    return spec, pf, draw_stream_noise(spec, sg, seed), np.random.default_rng(55_000 + seed).choice(C.ALPHAS, size=40)


def suite_jobs(suite):
    return [(suite, c, d) for c in range(C.N_CELLS) for d in range(SUITES[suite][2])]


def fifo_sim(spec, pf, noise, alpha):
    s = C.ColdSimV5(spec, pf, noise); s.alpha = alpha; return s


def pool_sim(spec, pf, noise, alpha):
    s = PC.PoolColdSim(spec, pf, noise); s.alpha = alpha; return s


def train_spec(rng, n=25, m=16):
    """Training stream: training split (all sizes), recalibrated bursty arrivals, sigma random; seeds disjoint from suites."""
    import stream_rl_v4 as S
    sg = float(rng.choice(C.CELLS_SIGMA)); seed = int(rng.integers(1 << 30)); pf = C.platform(m)
    spec = C.make_bursty_stream(S.pools()[0], pf, seed, n=n)
    return spec, pf, draw_stream_noise(spec, sg, seed), np.random.default_rng(77_000 + seed % 100_000).choice(C.ALPHAS, size=n)


def rate_est(sim):
    """(rho_hat, trend) as ColdSimV5.rate_est; cached per arrived count on the sim object."""
    arr = sim.spec.arrivals; n = int(np.searchsorted(arr, sim.now + 1e-12, side="right"))
    if getattr(sim, "_rk", None) != n:
        cap = float(sim.pf.speed.sum()) / C.MEAN_WORK_REF; g0 = 1.0 / (C.RHO_BAR * cap); gs = gl = g0
        for k in range(1, n):
            gap = arr[k] - arr[k - 1]; gs = (1 - C.EW_SHORT) * gs + C.EW_SHORT * gap; gl = (1 - C.EW_LONG) * gl + C.EW_LONG * gap
        sim._rk = n; sim._rv = (gs, gl, float(arr[max(n - 1, 0)]), cap)
    gs, gl, last, cap = sim._rv; op = sim.now - last
    rs, rl = 1.0 / max(gs, op), 1.0 / max(gl, op)
    return rl / cap, float(np.log(rs / rl))
