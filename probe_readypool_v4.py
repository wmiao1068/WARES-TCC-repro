"""Support module of the WARES simulator."""
from __future__ import annotations
import copy, heapq, json, sys, time
from pathlib import Path
import numpy as np
from cloud_stream_v4 import StreamSim, make_stream, stream_platform, draw_stream_noise
class PoolSim(StreamSim):

    def reset(self):
        m = self.pf.m
        self.fin = [np.full(wf.n, np.nan) for wf in self.spec.workflows]
        self.sta = [np.full(wf.n, np.nan) for wf in self.spec.workflows]
        self.asg = [-np.ones(wf.n, dtype=int) for wf in self.spec.workflows]
        self.npred_left = [np.array([len(p) for p in inf['preds']]) for inf in self.info]
        self.link_true = np.zeros(self.channels)
        self.link_est = np.zeros(self.channels)
        self.busy_until = np.zeros(m)
        self.est_free = np.zeros(m)
        self.used = np.zeros(m, dtype=bool)
        self.R_end = self.spec.arrivals.copy()
        self.R_est = self.spec.arrivals.copy()
        self.E = np.zeros(self.W)
        self.e_busy_minus_idle = 0.0
        self.e_trans = 0.0
        self.done_true = np.zeros(self.W, dtype=int)
        self.dispatched = np.zeros(self.W, dtype=int)
        self.pool = []
        self.ev = [(float(a), 0, i, -1, -1) for i, a in enumerate(self.spec.arrivals)]
        heapq.heapify(self.ev)
        self.now = 0.0
        self.n_left = sum((wf.n for wf in self.spec.workflows))
        self.waits = 0
        self._to_decision()

    def _pop_events(self):
        while self.ev and self.ev[0][0] <= self.now + 1e-12:
            _, kind, i, t, k = heapq.heappop(self.ev)
            if kind == 0:
                for v in range(self.spec.workflows[i].n):
                    if self.npred_left[i][v] == 0:
                        self.pool.append((self.now, i, v))
            else:
                self.done_true[i] += 1
                for v, _ in self.info[i]['succs'][t]:
                    self.npred_left[i][v] -= 1
                    if self.npred_left[i][v] == 0:
                        self.pool.append((self.now, i, v))

    def idle(self):
        return self.busy_until <= self.now + 1e-12

    def _to_decision(self, waited=False):
        while True:
            self._pop_events()
            if self.pool and self.idle().any() and (not waited):
                return
            waited = False
            if not self.ev:
                if self.pool:
                    return
                self.now = None
                return
            self.now = float(self.ev[0][0])

    @property
    def done(self):
        return self.now is None

    def can_wait(self):
        return bool(self.ev)

    def _place2(self, i, t, free, link, noisy):
        now = self.now
        a0 = self.spec.arrivals[i]
        self.spec.arrivals[i] = max(a0, now)
        try:
            return self._place(i, t, free, link, lambda j: max(self.fin[i][j], now), noisy=noisy)
        finally:
            self.spec.arrivals[i] = a0

    def cand(self, i, t):
        pf = self.pf
        free = np.where(self.idle(), self.now, np.maximum(self.est_free, self.now))
        free = np.maximum(free, self.spec.arrivals[i])
        s, f, _, wan_b, lan_b = self._place2(i, t, free, self.link_est, False)
        s = np.maximum(s, self.now)
        f = s + self.spec.workflows[i].work[t] / pf.speed
        dR = np.maximum(self.R_est[i], f) - self.R_est[i]
        dE = pf.p_busy * (self.spec.workflows[i].work[t] / pf.speed) + wan_b * pf.wan_energy_per_byte + lan_b * pf.lan_energy_per_byte
        return np.stack([s, f, dR, dE], 1)

    def dispatch(self, p, k):
        _, i, t = self.pool.pop(p)
        pf = self.pf
        free = np.full(pf.m, self.now)
        s_v, f_v, L_v, _, _ = self._place2(i, t, free, self.link_est, False)
        s, f, L, wan_b, lan_b = self._place2(i, t, free, self.link_true, True)
        s_k = max(s[k], self.now)
        f_k = s_k + (f[k] - s[k])
        self.asg[i][t] = k
        self.sta[i][t], self.fin[i][t] = (s_k, f_k)
        self.busy_until[k] = f_k
        self.est_free[k] = max(s_v[k], self.now) + self.spec.workflows[i].work[t] / pf.speed[k]
        self.link_true = L[k].copy()
        self.link_est = L_v[k].copy()
        self.used[k] = True
        dur = f_k - s_k
        e = pf.p_busy[k] * dur + wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.e_busy_minus_idle += (pf.p_busy[k] - pf.p_idle[k]) * dur
        self.e_trans += wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.R_end[i] = max(self.R_end[i], f_k)
        self.R_est[i] = max(self.R_est[i], self.est_free[k])
        self.E[i] += e
        self.dispatched[i] += 1
        self.n_left -= 1
        heapq.heappush(self.ev, (f_k, 1, i, t, k))
        self._to_decision()

    def wait(self):
        self.waits += 1
        self._to_decision(waited=True)

    def system_energy(self):
        horizon = float(max(self.busy_until.max(), self.spec.arrivals.max()))
        return (self.pf.p_site + float(self.pf.p_idle.sum())) * horizon + self.e_busy_minus_idle + self.e_trans

    def objectives(self):
        return np.stack([self.R_end - self.spec.arrivals, self.E], 1)

    def active(self):
        n = np.array([wf.n for wf in self.spec.workflows])
        return np.nonzero((self.spec.arrivals <= self.now + 1e-12) & (self.done_true < n))[0]
