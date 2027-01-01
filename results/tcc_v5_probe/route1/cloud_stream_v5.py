"""Route 1 simulator (2026-11-26; recalibrated 2026-11-27 to a stable load, v1 kept in v1_overload/): C2 SLA + energy on cloud_stream_v4.StreamSim (unchanged, imported read-only) with
(i) asymmetric edge / cloud container cold start and a per-machine LRU warm pool, (ii) non-stationary bursty arrivals
(2-state MMPP), (iii) a causal online arrival-rate estimate (only arrivals <= now are ever read).

Cold start (logic of probe_coldstart_v4.ColdSim, edge / cloud asymmetric):
  NIMG = 20 images = 4 families x 5 upward-rank stages (rank-position quintile inside the workflow).
  Warm pool capacity K_edge = 1 (tier 0), K_cloud = 3 (tier 1). A miss adds T_cold (edge 1.0, cloud 0.4 x mean task
  time = mean over machines of 1 / speed for a unit-work task) to the task's run time on that machine, at busy power
  (attributed to the workflow), and evicts the LRU image when the pool is full. Machines execute in commit order
  (append semantics), so the cache seen at commit is the cache at execution; candidates() includes the true current-step
  cold-start time and energy (all heuristics and the RL policy see exactly the same information).
Arrivals: make_bursty_stream - Markov-modulated Poisson process, low rho 0.35 / high rho 1.00 (rho = lambda x mean work /
  total speed, as make_stream), exponential (Markov) dwell times with stationary high share 0.375 so the time-average
  load is ~0.59; mean cycle = CYCLE_ARR expected arrivals, so a 40-workflow stream sees ~2-3 peaks.
"""
from __future__ import annotations

import heapq, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from cloud_stream_v4 import StreamSim, StreamSpec, normalise, GRID, stream_platform, draw_stream_noise   # noqa: E402
from probe_dynamic_v4 import ALPHAS                                                                     # noqa: E402

FAMS = ["CyberShake", "Epigenomics", "Inspiral", "Montage"]
NIMG, NSTAGE = 20, 5
K_EDGE, K_CLOUD = 1, 3
TX_EDGE, TX_CLOUD = 1.0, 0.4                             # v1 (overloaded, 2026-11-26): 2.5, 1.0; calib A 1.5, 0.6
RHO_LOW, RHO_HIGH, P_HIGH = 0.35, 1.00, 0.375          # 0.35 + 0.375 x 0.65 = 0.594 (v1: 1.40, 0.381 -> 0.75; calib A 1.15 -> 0.65)
RHO_BAR = RHO_LOW + P_HIGH * (RHO_HIGH - RHO_LOW)
CYCLE_ARR = [16.0]                                      # expected arrivals per low+high cycle
MEAN_WORK_REF = 112.25                                   # training-pool mean workflow work (rate -> rho_hat), constant
EW_SHORT, EW_LONG = 0.3, 0.05


def make_bursty_stream(pool, pf, seed, n=40, scored_from=0.2, rho_low=RHO_LOW, rho_high=RHO_HIGH, p_high=P_HIGH):
    """n workflows, uniform grid preferences, first 20 % unscored (layout 'train' of make_stream); arrivals from a
    2-state MMPP starting in a random state drawn from its stationary distribution."""
    rng = np.random.default_rng(seed)
    pool = [normalise(w) for w in pool]
    wfs = [pool[i] for i in rng.integers(len(pool), size=n)]
    mean_work = float(np.mean([w.work.sum() for w in pool])); cap = float(pf.speed.sum()) / mean_work
    lam = {0: rho_low * cap, 1: rho_high * cap}
    lam_bar = (1 - p_high) * lam[0] + p_high * lam[1]
    cyc = CYCLE_ARR[0] / lam_bar                         # mean cycle duration
    dwell = {0: (1 - p_high) * cyc, 1: p_high * cyc}
    state = int(rng.random() < p_high); t = 0.0; t_sw = rng.exponential(dwell[state]); arr = []; states = []
    while len(arr) < n:
        gap = rng.exponential(1.0 / lam[state])
        if t + gap < t_sw:
            t += gap; arr.append(t); states.append(state)
        else:                                            # memoryless: restart the arrival clock at the switch
            t = t_sw; state = 1 - state; t_sw = t + rng.exponential(dwell[state])
    arr = np.array(arr); arr -= arr[0]
    w1 = rng.choice(GRID, size=n).astype(float); scored = np.arange(n) >= int(scored_from * n)
    spec = StreamSpec(wfs, arr, w1, scored); spec.burst_state = np.array(states)   # diagnostics only, never read by policies
    return spec


class ColdSimV5(StreamSim):
    def __init__(self, spec, pf, noise=None, channels=8, kedge=K_EDGE, kcloud=K_CLOUD, tx_edge=TX_EDGE, tx_cloud=TX_CLOUD):
        mt = float(np.mean(1.0 / pf.speed))
        self.kcap = np.where(pf.tier == 1, kcloud, kedge).astype(int)
        self.tcold = np.where(pf.tier == 1, tx_cloud, tx_edge) * mt          # per machine
        super().__init__(spec, pf, noise, channels)
        self.img_task = []
        for i, wf in enumerate(spec.workflows):
            f = FAMS.index(wf.family); r = self.info[i]["rank"]
            pos = np.empty(wf.n); pos[np.argsort(-r, kind="stable")] = np.arange(wf.n)
            self.img_task.append(f * NSTAGE + np.minimum((NSTAGE * pos / wf.n).astype(int), NSTAGE - 1))

    def reset(self):
        self.cache = [[] for _ in range(self.pf.m)]          # LRU order: most recent last
        self.n_cold = 0; self.n_hit = 0; self.t_cold_total = 0.0; self.e_cold_total = 0.0
        self.last_evict_img = None; self.last_was_miss = False
        self._rate_key = None
        super().reset()

    # ---- cache
    def cur_img(self):
        i, t = self.cur
        return int(self.img_task[i][t])

    def miss(self, i, t=None):
        g = int(self.img_task[i][self.cur[1] if t is None else t])
        return np.array([g not in c for c in self.cache])

    def _place(self, i, t, free, link, finish_of, noisy=False, asg=None):
        start, fin, L, wan_b, lan_b = super()._place(i, t, free, link, finish_of, noisy=noisy, asg=asg)
        return start, fin + self.tcold * self.miss(i, t), L, wan_b, lan_b

    def candidates(self):
        c = super().candidates(); i, _ = self.cur
        c[:, 3] += self.pf.p_busy * self.tcold * self.miss(i)
        return c

    def step(self, node):
        """StreamSim.step with the cold-start time in the view queue entry (est_dur) and E_view; both placements see the
        pre-decision cache; the LRU is updated before the next decision point (as probe_coldstart_v4._step_cold)."""
        i, t = self.cur
        pf, node = self.pf, int(node)
        g = int(self.img_task[i][t]); was_miss = g not in self.cache[node]; extra = float(self.tcold[node]) if was_miss else 0.0
        s_v, f_v, L_v, _, _ = self._place(i, t, self.free_view, self.link_est, lambda j: self.fin[i][j])
        est_arr = float(self._arrival[node])
        est_dur = self.spec.workflows[i].work[t] / pf.speed[node] + extra
        s, f, L, wan_b, lan_b = self._place(i, t, self.free_true, self.link_true, lambda j: self.fin[i][j], noisy=True)
        cache = self.cache[node]; self.last_evict_img = None; self.last_was_miss = was_miss; self.last_node = node
        if not was_miss:
            cache.remove(g); self.n_hit += 1
        else:
            if len(cache) >= self.kcap[node]:
                self.last_evict_img = int(cache.pop(0))
            self.n_cold += 1; self.t_cold_total += extra; self.e_cold_total += pf.p_busy[node] * extra
        cache.append(g)
        self.asg[i][t] = node
        self.sta[i][t], self.fin[i][t] = s[node], f[node]
        self.est_fin[i][t] = f_v[node]
        self.free_true[node] = f[node]; self.link_true = L[node].copy(); self.link_est = L_v[node].copy()
        self.used[node] = True
        dur = f[node] - s[node]
        e_task = pf.p_busy[node] * dur + wan_b[node] * pf.wan_energy_per_byte + lan_b[node] * pf.lan_energy_per_byte
        self.e_busy_minus_idle += (pf.p_busy[node] - pf.p_idle[node]) * dur
        self.e_trans += wan_b[node] * pf.wan_energy_per_byte + lan_b[node] * pf.lan_energy_per_byte
        dR = max(self.R_end[i], f[node]) - self.R_end[i]
        self.R_end[i] += dR; self.E[i] += e_task
        self.R_view[i] = max(self.R_view[i], f_v[node])
        self.E_view[i] += pf.p_busy[node] * est_dur + wan_b[node] * pf.wan_energy_per_byte + lan_b[node] * pf.lan_energy_per_byte
        self.queue[node].append((i, t, est_arr, est_dur))
        self.committed[i] += 1; self.done_tasks[i] += 1
        for v, _ in self.info[i]["succs"][t]:
            self.npred_left[i][v] -= 1
            if self.npred_left[i][v] == 0:
                ready = max(self.spec.arrivals[i], max(self.fin[i][j] for j, _ in self.info[i]["preds"][v]))
                heapq.heappush(self.heap, (ready, -self.info[i]["rank"][v], i, v))
        self.n_left -= 1
        self._advance()
        return np.array([dR, e_task]), self.done

    def cold_rate(self):
        return self.n_cold / max(self.n_cold + self.n_hit, 1)

    # ---- causal online arrival-rate estimate (reads arrivals <= now only)
    def rate_est(self):
        """(rho_hat, trend): EWMA (alpha 0.05) of the inter-arrival gap -> rate x MEAN_WORK_REF / total speed, and
        log(short-EWMA rate / long-EWMA rate) (alpha 0.3 vs 0.05). An open gap (now - last arrival) longer than an
        estimate caps that estimate. Prior gap = nominal mean rho RHO_BAR. Cached per (arrived count)."""
        arr = self.spec.arrivals; n = int(np.searchsorted(arr, self.now + 1e-12, side="right"))
        if self._rate_key != n:
            cap = float(self.pf.speed.sum()) / MEAN_WORK_REF; g0 = 1.0 / (RHO_BAR * cap); gs = gl = g0
            for k in range(1, n):
                gap = arr[k] - arr[k - 1]; gs = (1 - EW_SHORT) * gs + EW_SHORT * gap; gl = (1 - EW_LONG) * gl + EW_LONG * gap
            self._rate_key = n; self._rate = (gs, gl, float(arr[n - 1]), cap)
        gs, gl, last, cap = self._rate; op = self.now - last
        rs, rl = 1.0 / max(gs, op), 1.0 / max(gl, op)
        return rl / cap, float(np.log(rs / rl))


def c2_cold_sim(spec, pf, noise, alpha_seed, **kw):
    sim = ColdSimV5(spec, pf, noise, **kw)
    sim.alpha = np.random.default_rng(alpha_seed).choice(ALPHAS, size=len(spec.workflows))
    return sim


# --------------------------------------------------------------------------- suites (validation / dev pools only)
CELLS_SIGMA = (0.0, 0.2)
SUITES = {"val40": (18000, 16, 3), "valm32": (18000, 32, 3), "dev40": (19100, 16, 4)}    # base seed, machines, streams/cell
N_CELLS = 6                                    # 6 cells x streams: cell c -> sigma CELLS_SIGMA[c % 2], seed base + 100 c + d
_PF = {}


def platform(m):
    if m not in _PF: _PF[m] = stream_platform(machines=m)
    return _PF[m]


def make_sim(suite, c, d):
    import stream_rl_v4 as S, diag_val_c2_v4 as DV
    base, m, _ = SUITES[suite]; sg = CELLS_SIGMA[c % 2]; seed = base + 100 * c + d; pf = platform(m)
    pool = DV.dev_pool() if suite == "dev40" else S.pools()[1]
    spec = make_bursty_stream(pool, pf, seed, n=40)
    return c2_cold_sim(spec, pf, draw_stream_noise(spec, sg, seed), 55_000 + seed)


def suite_jobs(suite):
    return [(suite, c, d) for c in range(N_CELLS) for d in range(SUITES[suite][2])]
