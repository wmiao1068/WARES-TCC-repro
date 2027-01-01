"""Ready pool + depth-1 busy-machine reservation with prefetch (2026-11-27). Inherits readypool/pool_cold_sim.PoolColdSim.

Every machine k has one reservation slot reserved[k] (empty or one bound task). Decision points are unchanged (pool
non-empty and some machine idle; no WAIT). Candidate machines = idle  U  busy-and-unreserved (cand_mask()).
  * ("go", p, k) with k idle      -> PoolColdSim.dispatch (start now, LRU updated now).
  * ("go", p, k) with k busy, unreserved -> reserve(p, k): the task leaves the pool into reserved[k]; its input
    transfers (WAN / LAN edges and external input) start at `now` on the channels (prefetch), so its true start is
    max(true end of k's running task, true data arrival), finish = start + noisy work / speed + cold extra. The cold
    extra is decided on k's CURRENT cache (which already holds the running task's image) - exact, because nothing else
    can touch k's cache before the reserved task starts (k is busy, and a reserved k is not a candidate).
  * when k's running task completes, the reserved task is promoted: the LRU / cold counters are updated (same
    accounting as dispatch; consistency with the reservation-time decision is asserted and counted) and the slot is
    freed, so k can take the next reservation (strict depth 1: at most one running + one reserved task per machine).
Scheduler view: est_free[k] of a reserved machine = nominal end of its reserved task; cand() of a busy unreserved
machine = start at max(est_free, data arrival with transfers from now) - i.e. exactly the reservation semantics.
Counters: n_rsv (reservations), n_disp (idle dispatches), n_promote, cache_mismatch (must be 0)."""
from __future__ import annotations

import heapq

import numpy as np

import common_rsv as CR

PC = CR.PC


class ReservePoolSim(PC.PoolColdSim):
    def reset(self):
        self.reserved = [None] * self.pf.m
        self.n_rsv = 0; self.n_disp = 0; self.n_promote = 0; self.cache_mismatch = 0
        super().reset()

    def cand_mask(self):
        return self.idle() | np.array([r is None for r in self.reserved])

    # ---- events: promote the reservation of k when k's running task completes
    def _pop_events(self):
        while self.ev and self.ev[0][0] <= self.now + 1e-12:
            _, kind, i, t, k = heapq.heappop(self.ev)
            if kind == 0:
                for v in range(self.spec.workflows[i].n):
                    if self.npred_left[i][v] == 0:
                        self.pool.append((self.now, i, v))
            else:
                if self.reserved[k] is not None: self._promote(k)
                self.done_true[i] += 1
                for v, _ in self.info[i]["succs"][t]:
                    self.npred_left[i][v] -= 1
                    if self.npred_left[i][v] == 0:
                        self.pool.append((self.now, i, v))

    def _promote(self, k):
        i, t, g, was_miss = self.reserved[k]; cache = self.cache[k]
        self.cache_mismatch += int((g in cache) == was_miss)
        if was_miss:
            if len(cache) >= self.kcap[k]: cache.pop(0)
            self.n_cold += 1; self.t_cold_total += float(self.tcold[k])
        else:
            cache.remove(g); self.n_hit += 1
        cache.append(g); self.reserved[k] = None; self.n_promote += 1

    def dispatch(self, p, k):
        self.n_disp += 1; super().dispatch(p, k)

    def reserve(self, p, k):
        assert not self.idle()[k] and self.reserved[k] is None
        _, i, t = self.pool.pop(p); pf = self.pf
        g = int(self.img_task[i][t]); was_miss = g not in self.cache[k]; extra = float(self.tcold[k]) if was_miss else 0.0
        fv = np.full(pf.m, max(self.est_free[k], self.now)); ft = np.full(pf.m, float(self.busy_until[k]))
        s_v, f_v, L_v, _, _ = self._place2(i, t, fv, self.link_est, False)        # transfers from now (prefetch)
        s, f, L, wan_b, lan_b = self._place2(i, t, ft, self.link_true, True)
        s_k = max(s[k], float(self.busy_until[k])); f_k = s_k + (f[k] - s[k]) + extra
        self.asg[i][t] = k; self.sta[i][t], self.fin[i][t] = s_k, f_k
        self.busy_until[k] = f_k; self.est_free[k] = max(s_v[k], fv[k]) + self.spec.workflows[i].work[t] / pf.speed[k] + extra
        self.link_true = L[k].copy(); self.link_est = L_v[k].copy(); self.used[k] = True
        dur = f_k - s_k
        e = pf.p_busy[k] * dur + wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.e_busy_minus_idle += (pf.p_busy[k] - pf.p_idle[k]) * dur
        self.e_trans += wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.R_end[i] = max(self.R_end[i], f_k); self.R_est[i] = max(self.R_est[i], self.est_free[k]); self.E[i] += e
        self.dispatched[i] += 1; self.n_left -= 1
        self.reserved[k] = (i, t, g, was_miss); self.n_rsv += 1
        heapq.heappush(self.ev, (f_k, 1, i, t, k))
        self._to_decision()

    def rsv_rate(self):
        return self.n_rsv / max(self.n_rsv + self.n_disp, 1)


def apply(sim, a):
    _, p, k = a
    sim.dispatch(p, k) if sim.idle()[k] else sim.reserve(p, k)


def rsv_sim(spec, pf, noise, alpha):
    s = ReservePoolSim(spec, pf, noise); s.alpha = alpha; return s
