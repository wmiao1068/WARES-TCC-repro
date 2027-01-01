"""Ready-pool dispatch + container cold start: probe_readypool_v4.PoolSim (imported read-only) with the
recalibrated route-1 cold-start model of cloud_stream_v5.ColdSimV5 (NIMG 20 = 4 families x 5 rank stages, LRU warm pool
K_edge 1 / K_cloud 3, T_cold 1.0 / 0.4 x mean task time, cold time = execution time at busy power, attributed to the
workflow). Same streams, preferences, noise, deadlines (alpha) and C2 metrics as route1 (make_sim seeds).

Mechanism (PoolSim): tasks whose predecessors have finished enter a shared ready pool; whenever a machine is idle and the
pool is non-empty, the scheduler dispatches one (ready task, idle machine) pair or WAITs until the next event. A machine
runs one task at a time and starts it at dispatch (data transfers start no earlier than dispatch), so the cache checked at
dispatch is the cache at execution: a miss adds T_cold(m) to the run time, evicts the LRU image if the pool is full, and
the image becomes most recent. cand() includes the cold-start time / energy (busy machines judged with their current
cache, which already contains the running task's image).
"""
from __future__ import annotations

import copy, heapq, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT, ROOT / "results/tcc_v5_probe/route1"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from probe_readypool_v4 import PoolSim                                    # noqa: E402
from cloud_stream_v4 import draw_stream_noise                             # noqa: E402
import cloud_stream_v5 as C                                               # noqa: E402


class PoolColdSim(PoolSim):
    def __init__(self, spec, pf, noise=None, channels=8, kedge=C.K_EDGE, kcloud=C.K_CLOUD, tx_edge=C.TX_EDGE, tx_cloud=C.TX_CLOUD):
        mt = float(np.mean(1.0 / pf.speed))
        self.kcap = np.where(pf.tier == 1, kcloud, kedge).astype(int)
        self.tcold = np.where(pf.tier == 1, tx_cloud, tx_edge) * mt
        super().__init__(spec, pf, noise, channels)
        self.img_task = []
        for i, wf in enumerate(spec.workflows):
            f = C.FAMS.index(wf.family); r = self.info[i]["rank"]
            pos = np.empty(wf.n); pos[np.argsort(-r, kind="stable")] = np.arange(wf.n)
            self.img_task.append(f * C.NSTAGE + np.minimum((C.NSTAGE * pos / wf.n).astype(int), C.NSTAGE - 1))

    def reset(self):
        self.cache = [[] for _ in range(self.pf.m)]
        self.n_cold = 0; self.n_hit = 0; self.t_cold_total = 0.0
        super().reset()

    def miss(self, i, t):
        g = int(self.img_task[i][t]); return np.array([g not in c for c in self.cache])

    def cand(self, i, t):
        c = super().cand(i, t); ex = self.tcold * self.miss(i, t)
        c[:, 1] += ex; c[:, 2] = np.maximum(self.R_est[i], c[:, 1]) - self.R_est[i]; c[:, 3] += self.pf.p_busy * ex
        return c

    def dispatch(self, p, k):
        """PoolSim.dispatch with the cold-start extra (same accounting as ColdSimV5.step)."""
        _, i, t = self.pool.pop(p); pf = self.pf
        g = int(self.img_task[i][t]); cache = self.cache[k]; was_miss = g not in cache; extra = float(self.tcold[k]) if was_miss else 0.0
        if was_miss:
            if len(cache) >= self.kcap[k]: cache.pop(0)
            self.n_cold += 1; self.t_cold_total += extra
        else:
            cache.remove(g); self.n_hit += 1
        cache.append(g)
        free = np.full(pf.m, self.now)
        s_v, f_v, L_v, _, _ = self._place2(i, t, free, self.link_est, False)
        s, f, L, wan_b, lan_b = self._place2(i, t, free, self.link_true, True)
        s_k = max(s[k], self.now); f_k = s_k + (f[k] - s[k]) + extra
        self.asg[i][t] = k; self.sta[i][t], self.fin[i][t] = s_k, f_k
        self.busy_until[k] = f_k; self.est_free[k] = max(s_v[k], self.now) + self.spec.workflows[i].work[t] / pf.speed[k] + extra
        self.link_true = L[k].copy(); self.link_est = L_v[k].copy(); self.used[k] = True
        dur = f_k - s_k
        e = pf.p_busy[k] * dur + wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.e_busy_minus_idle += (pf.p_busy[k] - pf.p_idle[k]) * dur
        self.e_trans += wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.R_end[i] = max(self.R_end[i], f_k); self.R_est[i] = max(self.R_est[i], self.est_free[k]); self.E[i] += e
        self.dispatched[i] += 1; self.n_left -= 1
        heapq.heappush(self.ev, (f_k, 1, i, t, k))
        self._to_decision()

    def cold_rate(self):
        return self.n_cold / max(self.n_cold + self.n_hit, 1)


def view_clone(sim: PoolColdSim) -> PoolColdSim:
    """probe_readypool_v4.view_clone + cache copy: nominal clone at sim.now without future arrivals; running tasks end at
    their nominal estimate."""
    c = copy.copy(sim)
    c.noise = draw_stream_noise(sim.spec, 0.0, 0)
    c.fin = [a.copy() for a in sim.fin]; c.sta = [a.copy() for a in sim.sta]; c.asg = [a.copy() for a in sim.asg]
    c.npred_left = [a.copy() for a in sim.npred_left]
    c.link_true = sim.link_est.copy(); c.link_est = sim.link_est.copy()
    c.used = sim.used.copy(); c.R_end = sim.R_est.copy(); c.R_est = sim.R_est.copy(); c.E = sim.E.copy()
    c.done_true = sim.done_true.copy(); c.dispatched = sim.dispatched.copy(); c.pool = list(sim.pool)
    c.busy_until = np.where(sim.idle(), sim.busy_until, np.maximum(sim.est_free, sim.now + 1e-9)); c.est_free = sim.est_free.copy()
    c.cache = [list(x) for x in sim.cache]
    ev = []
    for (tm, kind, i, t, k) in sim.ev:
        if kind == 0: continue
        tt = float(c.busy_until[k]); c.fin[i][t] = tt; ev.append((tt, 1, i, t, k))
    heapq.heapify(ev); c.ev = ev
    return c


def make_pool_sim(suite, c, d):
    """Exactly the route-1 stream / noise / alpha of cloud_stream_v5.make_sim(suite, c, d), on the pool simulator."""
    import stream_rl_v4 as S, diag_val_c2_v4 as DV
    base, m, _ = C.SUITES[suite]; sg = C.CELLS_SIGMA[c % 2]; seed = base + 100 * c + d; pf = C.platform(m)
    pool = DV.dev_pool() if suite == "dev40" else S.pools()[1]
    spec = C.make_bursty_stream(pool, pf, seed, n=40)
    sim = PoolColdSim(spec, pf, draw_stream_noise(spec, sg, seed))
    sim.alpha = np.random.default_rng(55_000 + seed).choice(C.ALPHAS, size=len(spec.workflows))
    return sim
