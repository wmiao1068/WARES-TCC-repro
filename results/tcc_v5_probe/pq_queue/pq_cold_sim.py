"""Machine-local queues with dynamic dequeue + container cold start. Event-driven re-implementation of the
cloud_stream_v4 / route-1 FIFO environment (StreamSim._place imported read-only, same streams / noise / alpha / C2):

  * commit (enqueue): a task is decided at its ready time (all predecessors truly finished), exactly as StreamSim; the
    chosen machine k gets it in its local queue and the WAN / LAN transfers start at commit (from each predecessor's
    finish, StreamSim convention), so they overlap with queueing. The true data arrival (noisy) is fixed at commit.
  * dequeue: whenever machine k is idle and its queue is non-empty, a dequeue rule picks the next task. 'fifo' takes the
    head (commit order) and waits for its data - this reproduces the FIFO StreamSim schedule. The other rules choose
    among the tasks whose data has arrived (true arrival <= now, observable at the machine); if none has, the machine
    sleeps until the earliest arrival and decides again.
  * cold start at execution start on the real (execution-order) LRU cache of k: a miss adds T_cold(k) to the run time
    at busy power (attributed energy), evicts the LRU image when full.
  * scheduler view (for enqueue heuristics): machine availability = the queue chain in current queue order
    (running task at its nominal end, queued tasks max(end, est data arrival) + est duration), cold start estimated with
    a commit-order 'virtual' LRU per machine (`cache`, what FIFO execution would produce; equals the real cache under
    'fifo'), so r1_baselines.slack_cold (Evict-Slack) runs unchanged on this simulator.
"""
from __future__ import annotations

import heapq, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT, ROOT / "results/tcc_v5_probe/route1"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from cloud_stream_v4 import StreamSim, draw_stream_noise, normalise                 # noqa: E402
import cloud_stream_v5 as C                                                         # noqa: E402

CQ = 3.0


class PQColdSim(StreamSim):
    def __init__(self, spec, pf, noise=None, channels=8, rule="fifo", kappa=0.3, bonus=0.0):
        mt = float(np.mean(1.0 / pf.speed))
        self.kcap = np.where(pf.tier == 1, C.K_CLOUD, C.K_EDGE).astype(int)
        self.tcold = np.where(pf.tier == 1, C.TX_CLOUD, C.TX_EDGE) * mt
        self.rule, self.dq_kappa, self.bonus = rule, kappa, bonus
        self._init_done = False
        super().__init__(spec, pf, noise, channels)
        self.img_task = []
        for i, wf in enumerate(spec.workflows):
            f = C.FAMS.index(wf.family); r = self.info[i]["rank"]
            pos = np.empty(wf.n); pos[np.argsort(-r, kind="stable")] = np.arange(wf.n)
            self.img_task.append(f * C.NSTAGE + np.minimum((C.NSTAGE * pos / wf.n).astype(int), C.NSTAGE - 1))
        self._init_done = True
        self.reset()

    # State
    def reset(self):
        if not getattr(self, "_init_done", False): return           # StreamSim.__init__ calls reset before img_task exists
        m, W = self.pf.m, self.W
        self.fin = [np.full(wf.n, np.nan) for wf in self.spec.workflows]
        self.sta = [np.full(wf.n, np.nan) for wf in self.spec.workflows]
        self.asg = [-np.ones(wf.n, dtype=int) for wf in self.spec.workflows]
        self.npred_done = [np.array([len(p) for p in inf["preds"]]) for inf in self.info]
        self.link_true = np.zeros(self.channels); self.link_est = np.zeros(self.channels)
        self.used = np.zeros(m, dtype=bool)
        self.R_end = self.spec.arrivals.copy(); self.R_view = self.spec.arrivals.copy()
        self.E = np.zeros(W); self.E_view = np.zeros(W); self.e_busy_minus_idle = 0.0; self.e_trans = 0.0
        self.done_tasks = np.zeros(W, dtype=int); self.committed = np.zeros(W, dtype=int)
        self.cache = [[] for _ in range(m)]          # virtual commit-order LRU (scheduler's estimate)
        self.xcache = [[] for _ in range(m)]         # real execution-order LRU
        self.mq = [[] for _ in range(m)]             # local queue entries: dict(seq, i, t, arr, est_arr, est_dur, wan, lan)
        self.run = [None] * m                        # running entry (+ start, est_end)
        self.busy_until = np.zeros(m); self.wake = [None] * m
        self.n_cold = 0; self.n_hit = 0; self.t_cold_total = 0.0; self.seq = 0
        self.n_dq = 0; self.n_dq_choice = 0; self.n_dq_reorder = 0   # dequeues / with >= 2 arrived options / not the head
        self.heap = []                               # decisions (ready, -rank, i, t)
        self.ev = []                                 # execution events (time, kind 0 = completion / 1 = wake, k, token)
        for i, inf in enumerate(self.info):
            for t in range(self.spec.workflows[i].n):
                if self.npred_done[i][t] == 0:
                    heapq.heappush(self.heap, (self.spec.arrivals[i], -inf["rank"][t], i, t))
        self.now = 0.0; self.cur = None; self.n_left = sum(wf.n for wf in self.spec.workflows)
        self._advance()

    @property
    def done(self):
        return self.cur is None

    # Execution side
    def _urg(self, e, tau):
        i, t = e["i"], e["t"]; inf = self.info[i]; lb = inf["lb"][0]
        if self.rule.startswith("urg_rank"): return -self.spec.w1[i] * inf["rank"][t] / lb
        return (self.spec.arrivals[i] + self.dq_kappa * self.alpha[i] * lb - tau - CQ * inf["rank"][t]) / lb

    def _try_start(self, k, tau):
        if self.run[k] is not None or not self.mq[k]: return
        q = self.mq[k]
        if self.rule == "fifo":
            j = 0
            if q[0]["arr"] > tau + 1e-12: self._sleep(k, q[0]["arr"]); return
            n_arr = sum(e["arr"] <= tau + 1e-12 for e in q)
        else:
            arrived = [j for j, e in enumerate(q) if e["arr"] <= tau + 1e-12]
            if not arrived: self._sleep(k, min(e["arr"] for e in q)); return
            n_arr = len(arrived)
            if self.rule == "cache":
                hit = [j for j in arrived if int(self.img_task[q[j]["i"]][q[j]["t"]]) in self.xcache[k]]
                pool = hit if hit else arrived
                j = min(pool, key=lambda j: (self._urg(q[j], tau), q[j]["seq"]))
            elif self.rule == "hybrid":
                j = min(arrived, key=lambda j: (self._urg(q[j], tau) - self.bonus * (int(self.img_task[q[j]["i"]][q[j]["t"]]) in self.xcache[k]), q[j]["seq"]))
            else:                                            # urg_slack / urg_rank
                j = min(arrived, key=lambda j: (self._urg(q[j], tau), q[j]["seq"]))
        self.n_dq += 1; self.n_dq_choice += n_arr >= 2; self.n_dq_reorder += j != 0
        e = q.pop(j); i, t = e["i"], e["t"]; pf = self.pf
        g = int(self.img_task[i][t]); ca = self.xcache[k]
        if g in ca: ca.remove(g); self.n_hit += 1; extra = 0.0
        else:
            if len(ca) >= self.kcap[k]: ca.pop(0)
            self.n_cold += 1; extra = float(self.tcold[k]); self.t_cold_total += extra
        ca.append(g)
        s = max(tau, e["arr"]); dur = self.spec.workflows[i].work[t] / pf.speed[k] * self.noise[i][0][t] + extra; f = s + dur
        self.sta[i][t], self.fin[i][t] = s, f; self.busy_until[k] = f
        self.run[k] = dict(e, start=s, est_end=s + e["est_dur"])
        en = pf.p_busy[k] * dur + e["wan"] * pf.wan_energy_per_byte + e["lan"] * pf.lan_energy_per_byte
        self.e_busy_minus_idle += (pf.p_busy[k] - pf.p_idle[k]) * dur; self.E[i] += en
        self.R_end[i] = max(self.R_end[i], f)
        heapq.heappush(self.ev, (f, 0, k, (i, t)))

    def _sleep(self, k, tm):
        if self.wake[k] is None or tm < self.wake[k] - 1e-12:
            self.wake[k] = tm; heapq.heappush(self.ev, (tm, 1, k, tm))

    def _process(self, tau):
        """All execution events with time <= tau (completions before wakes at equal times)."""
        while self.ev and self.ev[0][0] <= tau + 1e-12:
            tm, kind, k, tok = heapq.heappop(self.ev)
            if kind == 0:
                i, t = tok; self.run[k] = None; self.done_tasks[i] += 1
                for v, _ in self.info[i]["succs"][t]:
                    self.npred_done[i][v] -= 1
                    if self.npred_done[i][v] == 0:
                        heapq.heappush(self.heap, (max(self.spec.arrivals[i], tm), -self.info[i]["rank"][v], i, v))
                self._try_start(k, tm)
            else:
                if self.wake[k] is not None and abs(self.wake[k] - tok) < 1e-12:
                    self.wake[k] = None; self._try_start(k, tm)

    def _advance(self):
        while True:
            nd = self.heap[0][0] if self.heap else np.inf
            ne = self.ev[0][0] if self.ev else np.inf
            if ne <= nd and ne < np.inf:
                self._process(ne); continue
            if nd == np.inf:
                self.cur = None; return
            tau, _, i, t = heapq.heappop(self.heap); self.now, self.cur = float(tau), (i, t)
            self._refresh_view(); return

    def _refresh_view(self):
        tau = self.now; m = self.pf.m; self.free_view = np.zeros(m)
        for k in range(m):
            r = self.run[k]; end = max(tau, r["est_end"]) if r is not None else tau
            for e in self.mq[k]: end = max(end, e["est_arr"], tau) + e["est_dur"]
            self.free_view[k] = end

    # Decision side (StreamSim API)
    def cur_img(self):
        i, t = self.cur; return int(self.img_task[i][t])

    def miss(self, i, t=None):
        g = int(self.img_task[i][self.cur[1] if t is None else t]); return np.array([g not in c for c in self.cache])

    def candidates(self):
        i, t = self.cur; pf = self.pf; ex = self.tcold * self.miss(i)
        start, finish, _, wan_b, lan_b = self._place(i, t, self.free_view, self.link_est, lambda j: self.fin[i][j])
        finish = finish + ex
        dR = np.maximum(self.R_view[i], finish) - self.R_view[i]
        dE = pf.p_busy * (self.spec.workflows[i].work[t] / pf.speed + ex) + wan_b * pf.wan_energy_per_byte + lan_b * pf.lan_energy_per_byte
        return np.stack([start, finish, dR, dE, np.zeros(pf.m)], axis=1)

    def step(self, node):
        i, t = self.cur; pf, k = self.pf, int(node)
        g = int(self.img_task[i][t]); vc = self.cache[k]; vmiss = g not in vc; ex = float(self.tcold[k]) if vmiss else 0.0
        s_v, f_v, L_v, _, _ = self._place(i, t, self.free_view, self.link_est, lambda j: self.fin[i][j])
        est_arr = float(self._arrival[k]); est_dur = self.spec.workflows[i].work[t] / pf.speed[k] + ex
        _, _, L, wan_b, lan_b = self._place(i, t, np.zeros(pf.m), self.link_true, lambda j: self.fin[i][j], noisy=True)
        arr = float(self._arrival[k])
        if vmiss:
            if len(vc) >= self.kcap[k]: vc.pop(0)
        else: vc.remove(g)
        vc.append(g)
        self.asg[i][t] = k; self.used[k] = True
        self.link_true = L[k].copy(); self.link_est = L_v[k].copy()
        self.e_trans += wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.R_view[i] = max(self.R_view[i], f_v[k] + ex)
        self.E_view[i] += pf.p_busy[k] * est_dur + wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.mq[k].append(dict(seq=self.seq, i=i, t=t, arr=arr, est_arr=est_arr, est_dur=est_dur, wan=float(wan_b[k]), lan=float(lan_b[k])))
        self.seq += 1; self.committed[i] += 1; self.n_left -= 1
        self._try_start(k, self.now)
        self._advance()
        return None, self.done

    def objectives(self):
        return np.stack([self.R_end - self.spec.arrivals, self.E], axis=1)

    def cold_rate(self):
        return self.n_cold / max(self.n_cold + self.n_hit, 1)


# Suites
def dev_mix_pool():
    """Size-heterogeneous development pool from the TRAINING split only (never val / test): per family 5 DAGs of each
    size class (~50 / 100 / 200 tasks; the 100-task class = first 5 by name), so a uniform draw gives 1/3 each size, as
    the val pool (12 DAGs, 1/3 each)."""
    import stream_rl_v4 as S
    tr, _ = S.pools(); out = []
    for fam in C.FAMS:
        for cls in (50, 100, 200):
            v = sorted([w for w in tr if w.family == fam and abs(w.n - cls) <= 5], key=lambda w: w.name)[:5]
            assert len(v) == 5, (fam, cls, len(v)); out += v
    return out


SUITES = dict(C.SUITES, dev_mix=(21000, 16, 4))      # dev_mix: new seeds 21000 + 100 c + d, 6 cells x 4 streams


def make_spec(suite, c, d):
    import stream_rl_v4 as S, diag_val_c2_v4 as DV
    base, m, _ = SUITES[suite]; sg = C.CELLS_SIGMA[c % 2]; seed = base + 100 * c + d; pf = C.platform(m)
    pool = dev_mix_pool() if suite == "dev_mix" else DV.dev_pool() if suite == "dev40" else S.pools()[1]
    spec = C.make_bursty_stream(pool, pf, seed, n=40)
    return spec, pf, draw_stream_noise(spec, sg, seed), np.random.default_rng(55_000 + seed).choice(C.ALPHAS, size=40)


def make_pq_sim(suite, c, d, **kw):
    spec, pf, noise, alpha = make_spec(suite, c, d)
    sim = PQColdSim.__new__(PQColdSim); sim.alpha = alpha; PQColdSim.__init__(sim, spec, pf, noise, **kw)
    return sim


def make_fifo_sim(suite, c, d):
    spec, pf, noise, alpha = make_spec(suite, c, d)
    sim = C.ColdSimV5(spec, pf, noise); sim.alpha = alpha; return sim


def suite_jobs(suite):
    return [(suite, c, d) for c in range(C.N_CELLS) for d in range(SUITES[suite][2])]
