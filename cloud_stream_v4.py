"""Phase 4 multi-workflow stream simulator (protocol docs/preregistration/2026-11-19-phase4-stream-protocol.md).

Workflows arrive by a Poisson process onto one shared cloud_env_v3 platform (16 machines by default). Each workflow
carries its own preference w1 (weight on its response time; 1 - w1 on its attributable energy). Tasks are assigned at
their ready time (all predecessors finished and the workflow arrived), in event order; a machine serves its tasks in
assignment order (append semantics, as in cloud_env_v3).

Information model: the true state uses realised durations (runtime noise xi per task, zeta per transfer); the
scheduler sees a *view*: tasks finished by the decision time at their actual times, running tasks at
max(now, actual start + nominal duration), queued tasks re-chained with nominal durations; the WAN link at its
nominally estimated occupancy. At sigma = 0 the view equals the true state exactly (tested in test_cloud_stream_v4.py).

Per-workflow objectives: R_i = last finish - arrival; E_i = sum of busy power x actual duration of its tasks + transfer
energy of its edges and external inputs. Idle and site power are system costs (system_energy()).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from cloud_env_v3 import CloudEnvV3, Workflow, base_platform, CLOUD, GRID
from moheft_nodeonly import _nondominated_indices, _crowding_select


# --------------------------------------------------------------------------- workflows and streams
EXT_MODE = ["unit"]   # "edge": external bytes scaled with the edge factor (v3 ratio); "unit": mean external input = 1


def normalise(wf: Workflow) -> Workflow:
    """Mean task work 1; mean edge size 1. External inputs: EXT_MODE[0] == "edge" keeps v3's external/edge byte ratio;
    "unit" scales them so the mean external input (over tasks that have one) is 1, i.e. the same CCR control as edges."""
    w = wf.work / max(float(wf.work.mean()), 1e-12)
    pos = [b for _, _, b in wf.edges if b > 0]
    f = 1.0 / float(np.mean(pos)) if pos else 1.0
    xp = wf.ext_bytes[wf.ext_bytes > 0]
    fx = f if EXT_MODE[0] == "edge" or len(xp) == 0 else 1.0 / float(xp.mean())
    return Workflow(wf.name, wf.family, w, [(u, v, b * f) for u, v, b in wf.edges], wf.ext_bytes * fx)


def stream_platform(machines=16, ccr=0.5, p_site=0.05, idle_scale=0.25):
    unit = Workflow("unit", "", np.ones(2), [(0, 1, 1.0)], np.zeros(2))   # mean work 1, mean edge bytes 1
    return base_platform(unit, machines=machines, ccr=ccr, p_site=p_site,
                         idle_edge=0.4 * idle_scale, idle_cloud=0.6 * idle_scale)


_INFO: dict = {}


def _pf_sig(pf):
    """Content signature of a platform (2026-11-20 fix). The cache key used id(pf): a freed 16-machine platform's id could
    be taken by a later 32-machine one, which then read 16-machine ranks / LB_R. Equal platforms still share entries."""
    out = []
    for k, v in sorted(vars(pf).items()):
        if isinstance(v, np.ndarray): out.append((k, v.dtype.str, v.shape, v.tobytes()))
        elif isinstance(v, dict): out.append((k, tuple(sorted(v.items()))))
        else: out.append((k, repr(v)))
    return hash(tuple(out))


def wf_info(wf: Workflow, pf):
    """Per-workflow static quantities on the shared platform (cached): upward rank, local order, preds, bounds."""
    key = (wf.name, _pf_sig(pf), EXT_MODE[0])
    if key not in _INFO:
        env = CloudEnvV3(wf, pf)
        lb_r = env.delay_lower_bound()
        lb_e = float(wf.work.sum() * np.min(pf.p_busy / pf.speed))
        _INFO[key] = dict(rank=env.upward_rank, order=env.order, preds=env.preds, succs=env.succs,
                          lb=np.array([lb_r, max(lb_e, 1e-12)]))
    return _INFO[key]


@dataclass
class StreamSpec:
    workflows: list            # normalised Workflow objects
    arrivals: np.ndarray       # arrival time of each workflow
    w1: np.ndarray             # preference (weight on response time) of each workflow
    scored: np.ndarray         # bool mask of workflows that enter the metrics


def make_stream(pool, pf, rho, seed, layout="train", n_train=40):
    """layout 'train': n_train workflows, uniform grid preferences, all scored except the first 20 %.
    layout 'eval': 11 warm-up + 44 scored (stratified: each grid preference exactly 4 times) + 11 tail."""
    rng = np.random.default_rng(seed)
    pool = [normalise(w) for w in pool]
    n = n_train if layout == "train" else 66
    wfs = [pool[i] for i in rng.integers(len(pool), size=n)]
    mean_work = float(np.mean([w.work.sum() for w in pool]))
    lam = rho * float(pf.speed.sum()) / mean_work
    arr = np.cumsum(rng.exponential(1.0 / lam, size=n)); arr -= arr[0]
    if layout == "train":
        w1 = rng.choice(GRID, size=n); scored = np.arange(n) >= int(0.2 * n)
    else:
        w1 = np.concatenate([rng.choice(GRID, 11), rng.permutation(np.repeat(GRID, 4)), rng.choice(GRID, 11)])
        scored = np.zeros(n, bool); scored[11:55] = True
    return StreamSpec(wfs, arr, w1.astype(float), scored)


def draw_stream_noise(spec: StreamSpec, sigma_et, seed):
    """xi per task, zeta per edge and per external input (sigma_tt = sigma_et / 2); shared across methods."""
    rng = np.random.default_rng(10_000 + seed)
    out = []
    for wf in spec.workflows:
        if sigma_et <= 0:
            out.append((np.ones(wf.n), {(u, v): 1.0 for u, v, _ in wf.edges}, np.ones(wf.n)))
            continue
        xi = np.maximum(0.1, rng.normal(1.0, sigma_et, wf.n))
        ze = {(u, v): max(0.1, rng.normal(1.0, sigma_et / 2)) for u, v, _ in wf.edges}
        zx = np.maximum(0.1, rng.normal(1.0, sigma_et / 2, wf.n))
        out.append((xi, ze, zx))
    return out


# --------------------------------------------------------------------------- simulator
class StreamSim:
    def __init__(self, spec: StreamSpec, pf, noise=None, channels=8):   # Amendment 2: 8 WAN channels
        """channels: number of parallel WAN channels (each with the platform's WAN bandwidth); a transfer takes the
        earliest-free channel. channels = 1 is the cloud_env_v3 single shared link."""
        self.spec, self.pf, self.channels = spec, pf, int(channels)
        m = pf.m
        self.W = len(spec.workflows)
        self.info = [wf_info(wf, pf) for wf in spec.workflows]
        self.noise = noise if noise is not None else draw_stream_noise(spec, 0.0, 0)
        tier = pf.tier.astype(int)
        self.V = dict(idx=np.arange(m), tier=tier, cloud=(tier == CLOUD),
                      lat_same=np.array([pf.latency[(t, t)] for t in tier]),
                      bw_same=np.array([pf.bandwidth[(t, t)] for t in tier]),
                      lat_x=pf.latency[(0, 1)], bw_x=pf.bandwidth[(0, 1)])
        self.reset()

    # ---- state
    def reset(self):
        m, W = self.pf.m, self.W
        self.fin = [np.full(wf.n, np.nan) for wf in self.spec.workflows]       # actual finish (hidden until <= now)
        self.sta = [np.full(wf.n, np.nan) for wf in self.spec.workflows]       # actual start
        self.asg = [-np.ones(wf.n, dtype=int) for wf in self.spec.workflows]
        self.est_fin = [np.full(wf.n, np.nan) for wf in self.spec.workflows]   # nominal finish estimated at commit
        self.npred_left = [np.array([len(p) for p in inf["preds"]]) for inf in self.info]
        self.free_true = np.zeros(m); self.link_true = np.zeros(self.channels); self.link_est = np.zeros(self.channels)
        self.used = np.zeros(m, dtype=bool)
        self.queue = [[] for _ in range(m)]          # committed, not yet known-finished: (i, t, est_arr, est_dur)
        self.last_end = np.zeros(m)                 # actual finish of the last known-finished task per machine
        self.R_end = self.spec.arrivals.copy()      # true completion so far (absolute time)
        self.R_view = self.spec.arrivals.copy()     # view completion estimate (absolute time)
        self.E = np.zeros(self.W); self.E_view = np.zeros(self.W)
        self.e_busy_minus_idle = 0.0; self.e_trans = 0.0
        self.done_tasks = np.zeros(self.W, dtype=int)
        self.committed = np.zeros(self.W, dtype=int)
        self.heap = []
        for i, inf in enumerate(self.info):
            for t in range(self.spec.workflows[i].n):
                if self.npred_left[i][t] == 0:
                    heapq.heappush(self.heap, (self.spec.arrivals[i], -inf["rank"][t], i, t))
        self.now = 0.0
        self.cur = None
        self.n_left = sum(wf.n for wf in self.spec.workflows)
        self._advance()

    @property
    def done(self):
        return self.cur is None

    def _advance(self):
        if not self.heap:
            self.cur = None
            return
        tau, _, i, t = heapq.heappop(self.heap)
        self.now, self.cur = float(tau), (i, t)
        self._refresh_view()

    def _refresh_view(self):
        """Machine availability as the scheduler sees it at self.now."""
        tau = self.now
        m = self.pf.m
        self.free_view = np.zeros(m)
        for k in range(m):
            q = self.queue[k]
            while q and self.fin[q[0][0]][q[0][1]] <= tau:
                i, t, _, _ = q.pop(0)
                self.last_end[k] = self.fin[i][t]
            end = self.last_end[k]
            for j, (i, t, est_arr, est_dur) in enumerate(q):
                if j == 0 and self.sta[i][t] <= tau:          # running
                    end = max(tau, self.sta[i][t] + est_dur)
                else:                                          # queued
                    end = max(end, est_arr, tau) + est_dur
            self.free_view[k] = end

    def active_workflows(self):
        a = self.spec.arrivals <= self.now
        return int(np.sum(a & (self.done_tasks < np.array([wf.n for wf in self.spec.workflows]))))

    # ---- placement (vectorised over machines)
    def _place(self, i, t, free, link, finish_of, noisy=False, asg=None):
        """Data arrival, start, finish per machine for task t of workflow i. finish_of(j) -> finish of predecessor j;
        asg: local assignment array of workflow i (default: committed). Returns start, finish, new link (per machine),
        wan bytes, lan bytes; the data arrival is left in self._arrival."""
        asg = self.asg[i] if asg is None else asg
        wf, inf, V, pf = self.spec.workflows[i], self.info[i], self.V, self.pf
        xi, ze, zx = self.noise[i] if noisy else (None, None, None)
        m = pf.m
        ar = np.arange(m)
        L = np.tile(np.asarray(link, dtype=float), (m, 1)); arrival = np.full(m, self.spec.arrivals[i])
        wan_b = np.zeros(m); lan_b = np.zeros(m)
        for j, b in sorted(inf["preds"][t], key=lambda x: (finish_of(x[0]), x[0])):
            src = int(asg[j]); fj = finish_of(j)
            z = ze[(j, t)] if noisy else 1.0
            same = V["idx"] == src
            cross = V["tier"] != V["tier"][src]
            if pf.wan_shared:
                kk = np.argmin(L, axis=1); cur = L[ar, kk]
                Lc = np.maximum(fj, cur) + b / V["bw_x"] * z
                a_cross = Lc + V["lat_x"] * z
                L[ar, kk] = np.where(cross, Lc, cur)
            else:
                a_cross = fj + (V["lat_x"] + b / V["bw_x"]) * z
            a_lan = fj + (V["lat_same"] + b / V["bw_same"]) * z
            a = np.where(same, fj, np.where(cross, a_cross, a_lan))
            arrival = np.maximum(arrival, a)
            wan_b = wan_b + np.where(cross, b, 0.0)
            lan_b = lan_b + np.where(~same & ~cross, b, 0.0)
        x = wf.ext_bytes[t]
        if x > 0:
            z = zx[t] if noisy else 1.0
            cl = V["cloud"]
            kk = np.argmin(L, axis=1); cur = L[ar, kk]
            Lx = np.maximum(self.spec.arrivals[i], cur) + x / V["bw_x"] * z
            arrival = np.where(cl, np.maximum(arrival, Lx + V["lat_x"] * z), arrival)
            L[ar, kk] = np.where(cl, Lx, cur)
            wan_b = wan_b + np.where(cl, x, 0.0)
        start = np.maximum(free, arrival)
        dur = wf.work[t] / pf.speed * (xi[t] if noisy else 1.0)
        self._arrival = arrival
        return start, start + dur, L, wan_b, lan_b

    def candidates(self):
        """Per machine for the current task, on the view: start, finish, dR (own workflow), dE (own), power_on (0)."""
        i, t = self.cur
        pf = self.pf
        start, finish, _, wan_b, lan_b = self._place(i, t, self.free_view, self.link_est, lambda j: self.fin[i][j])
        dR = np.maximum(self.R_view[i], finish) - self.R_view[i]
        dE = pf.p_busy * (self.spec.workflows[i].work[t] / pf.speed) + wan_b * pf.wan_energy_per_byte + lan_b * pf.lan_energy_per_byte
        return np.stack([start, finish, dR, dE, np.zeros(pf.m)], axis=1)

    def step(self, node):
        """Commit the current task to `node`; returns the true own-workflow increment (dR, dE) and done flag."""
        i, t = self.cur
        pf, node = self.pf, int(node)
        # scheduler's estimate (view) for the queue chain and the link estimate
        s_v, f_v, L_v, _, _ = self._place(i, t, self.free_view, self.link_est, lambda j: self.fin[i][j])
        est_arr = float(self._arrival[node])          # nominal data arrival, used to re-chain the queue in the view
        est_dur = self.spec.workflows[i].work[t] / pf.speed[node]
        # true placement
        s, f, L, wan_b, lan_b = self._place(i, t, self.free_true, self.link_true, lambda j: self.fin[i][j], noisy=True)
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

    # ---- metrics
    def objectives(self):
        """[W, 2] per-workflow (response time, attributable energy) after completion."""
        return np.stack([self.R_end - self.spec.arrivals, self.E], axis=1)

    def system_energy(self):
        horizon = float(max(self.free_true.max(), self.spec.arrivals.max()))
        return (self.pf.p_site + float(self.pf.p_idle.sum())) * horizon + self.e_busy_minus_idle + self.e_trans

    def lower_bounds(self):
        return np.stack([inf["lb"] for inf in self.info])


# --------------------------------------------------------------------------- clone for look-ahead teachers
def view_clone(sim: StreamSim) -> StreamSim:
    """A copy of the simulator whose *true* state is the scheduler's view at sim.now: committed-but-unfinished tasks at
    their view (re-chained nominal) times, nominal durations from here on, and only the workflows that have arrived.
    Used by the rollout teachers so they never see realised durations or future arrivals."""
    import copy
    c = copy.copy(sim)
    c.noise = draw_stream_noise(sim.spec, 0.0, 0)
    c.fin = [a.copy() for a in sim.fin]; c.sta = [a.copy() for a in sim.sta]; c.asg = [a.copy() for a in sim.asg]
    c.est_fin = [a.copy() for a in sim.est_fin]; c.npred_left = [a.copy() for a in sim.npred_left]
    c.used = sim.used.copy(); c.last_end = sim.last_end.copy()
    c.R_end = sim.R_end.copy(); c.R_view = sim.R_view.copy(); c.E = sim.E.copy(); c.E_view = sim.E_view.copy()
    c.done_tasks = sim.done_tasks.copy(); c.committed = sim.committed.copy()
    c.free_true = sim.free_view.copy(); c.link_true = sim.link_est.copy(); c.link_est = sim.link_est.copy()
    tau = sim.now
    c.queue = []
    for k in range(sim.pf.m):
        end = sim.last_end[k]; q2 = []
        for j, (i, t, est_arr, est_dur) in enumerate(sim.queue[k]):
            if j == 0 and sim.sta[i][t] <= tau:
                s = sim.sta[i][t]; end = max(tau, s + est_dur)
            else:
                s = max(end, est_arr, tau); end = s + est_dur
            c.sta[i][t], c.fin[i][t] = s, end
            q2.append((i, t, est_arr, est_dur))
        c.queue.append(q2)
    # truth-consistent completion so far for every workflow (view times)
    for i in range(sim.W):
        done = c.asg[i] >= 0
        c.R_end[i] = max(sim.spec.arrivals[i], float(np.max(c.fin[i][done]))) if done.any() else sim.spec.arrivals[i]
    c.E = sim.E_view.copy()
    arrived = sim.spec.arrivals <= tau + 1e-12
    heap = []
    for i in np.nonzero(arrived)[0]:
        inf = sim.info[i]
        for t in range(sim.spec.workflows[i].n):
            if c.asg[i][t] < 0 and c.npred_left[i][t] == 0 and (i, t) != sim.cur:
                ready = max(sim.spec.arrivals[i], max([c.fin[i][j] for j, _ in inf["preds"][t]], default=sim.spec.arrivals[i]))
                heap.append((ready, -inf["rank"][t], int(i), int(t)))
    i0, t0 = sim.cur
    heap.append((tau, -sim.info[i0]["rank"][t0], i0, t0))
    heapq.heapify(heap)
    c.heap = heap; c.arrived_mask = arrived
    c._advance()
    return c
