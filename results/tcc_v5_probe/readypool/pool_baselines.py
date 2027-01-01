"""Ready-pool + cold-start heuristics. Machine score = Evict-Slack-Greedy c_q3 of route1 (r1_baselines.slack_cold)
on the pool simulator's nominal candidates: D_k = a + kappa alpha LB_R, T = max(0, f + 3 rem - D_k),
s = w (T / LB_R + 1[T > 0]) + (1 - w) dE / LB_E, evict penalty lam T_cold(m) on finish (and lam p_busy T_cold on dE) when
the task misses on m, m's pool is full and its LRU victim is still needed by an undispatched task of an active workflow.
Task urgency u = (D_k - now - 3 rank[t]) / LB_R, preference-weighted so a higher w1 is always more urgent
(u / (w1 + 0.1) if u > 0 else u (w1 + 0.1)); smaller = more urgent.

  pool_fifo      : (ready_time, -rank) head of the pool -> best idle machine
  pool_urg       : most urgent task -> best idle machine
  pool_cache     : most urgent task that hits a warm idle machine -> best warm idle machine; else pool_urg
  pool_joint     : top-K (8) urgent tasks x idle machines, J = s(t, m) - min_all s(t, .) + gamma rank_u(t) / K -> argmin
  pool_joint_w   : pool_joint + WAIT when the best pair's regret > theta and that task's best (busy) machine frees before
                   the task would finish on the chosen idle machine
  pool_roll      : short look-ahead over the top-4 joint pairs (+ the base action) - see ShortRollout
All work-conserving except pool_joint_w / pool_roll (WAIT allowed)."""
from __future__ import annotations

import numpy as np

import pool_cold_sim as PC
from probe_dynamic_v4 import sla_cost

CQ = 3.0


class Ctx:
    """Per-step cache: images still needed (counts) by undispatched tasks of active workflows."""
    def __init__(self, sim):
        n = np.array([wf.n for wf in sim.spec.workflows])
        act = np.nonzero((sim.spec.arrivals <= sim.now + 1e-12) & (sim.dispatched < n))[0]
        cnt = np.zeros(PC.C.NIMG, int)
        for j in act:
            cnt += np.bincount(sim.img_task[j][sim.asg[j] < 0], minlength=PC.C.NIMG)
        self.cnt = cnt; self.idle = sim.idle(); self.idle_idx = np.nonzero(self.idle)[0]


def mscore(sim, i, t, kappa, lam, ctx):
    """Evict-Slack score on every machine (busy ones at their estimated free time); returns (score, finish)."""
    c = sim.cand(i, t); inf = sim.info[i]; lb = inf["lb"]; w = sim.spec.w1[i]
    rem = max((inf["rank"][s] for s, _ in inf["succs"][t]), default=0.0)
    f, dE = c[:, 1].copy(), c[:, 3].copy()
    if lam > 0:
        g = int(sim.img_task[i][t]); miss = sim.miss(i, t); cnt = ctx.cnt.copy(); cnt[g] -= 1   # exclude the task itself
        for k in np.nonzero(miss)[0]:
            ca = sim.cache[k]
            if len(ca) >= sim.kcap[k] and ca[0] != g and cnt[ca[0]] > 0:
                f[k] += lam * sim.tcold[k]; dE[k] += lam * sim.pf.p_busy[k] * sim.tcold[k]
    D = sim.spec.arrivals[i] + kappa * sim.alpha[i] * lb[0]
    T = np.maximum(0.0, f + CQ * rem - D)
    return w * (T / lb[0] + (T > 1e-9)) + (1 - w) * dE / lb[1], c[:, 1]


def best_idle(sim, i, t, kappa, lam, ctx, mask=None):
    s, f = mscore(sim, i, t, kappa, lam, ctx); idx = ctx.idle_idx if mask is None else ctx.idle_idx[mask[ctx.idle_idx]]
    j = np.lexsort((idx, f[idx], s[idx]))[0]
    return int(idx[j]), s, f


def urgency(sim, p, kappa):
    _, i, t = sim.pool[p]; inf = sim.info[i]; lb = inf["lb"]; w = sim.spec.w1[i]
    u = (sim.spec.arrivals[i] + kappa * sim.alpha[i] * lb[0] - sim.now - CQ * inf["rank"][t]) / lb[0]
    return u / (w + 0.1) if u > 0 else u * (w + 0.1)


def order_urg(sim, kappa):
    return sorted(range(len(sim.pool)), key=lambda p: (urgency(sim, p, kappa), sim.pool[p][0], p))


def order_fifo(sim):
    return sorted(range(len(sim.pool)), key=lambda p: (sim.pool[p][0], -sim.info[sim.pool[p][1]]["rank"][sim.pool[p][2]], p))


def make_policy(name, kappa, lam=1.0, K=8, gamma=0.3, theta=0.1):
    def fifo(sim):
        ctx = Ctx(sim); p = order_fifo(sim)[0]; _, i, t = sim.pool[p]
        return ("go", p, best_idle(sim, i, t, kappa, lam, ctx)[0])

    def urg(sim):
        ctx = Ctx(sim); p = order_urg(sim, kappa)[0]; _, i, t = sim.pool[p]
        return ("go", p, best_idle(sim, i, t, kappa, lam, ctx)[0])

    def cache(sim):
        ctx = Ctx(sim); od = order_urg(sim, kappa)
        for p in od:
            _, i, t = sim.pool[p]; hit = ~sim.miss(i, t)
            if (hit & ctx.idle).any():
                return ("go", p, best_idle(sim, i, t, kappa, lam, ctx, mask=hit)[0])
        _, i, t = sim.pool[od[0]]
        return ("go", od[0], best_idle(sim, i, t, kappa, lam, ctx)[0])

    def joint_pairs(sim, ctx):
        od = order_urg(sim, kappa)[:K]; out = []
        for r, p in enumerate(od):
            _, i, t = sim.pool[p]; s, f = mscore(sim, i, t, kappa, lam, ctx); b = int(np.argmin(s))
            for k in ctx.idle_idx:
                out.append((s[k] - s[b] + gamma * r / K, f[k], p, int(k), s[k] - s[b], b, i, t))
        out.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        return out

    def joint(sim):
        ctx = Ctx(sim); J = joint_pairs(sim, ctx); return ("go", J[0][2], J[0][3])

    def joint_w(sim):
        ctx = Ctx(sim); J = joint_pairs(sim, ctx); _, _, p, k, reg, b, i, t = J[0]
        if reg > theta and sim.can_wait() and not ctx.idle[b]:
            if sim.est_free[b] - sim.now < sim.spec.workflows[i].work[t] / sim.pf.speed[k] + sim.tcold[k] * sim.miss(i, t)[k]:
                return ("wait",)
        return ("go", p, k)

    pols = dict(pool_fifo=fifo, pool_urg=urg, pool_cache=cache, pool_joint=joint, pool_joint_w=joint_w)
    if name in pols: return pols[name]
    raise ValueError(name)


def apply(sim, a):
    sim.wait() if a[0] == "wait" else sim.dispatch(a[1], a[2])


class ShortRollout:
    """Top-NC joint pairs (+ the base policy's action, + WAIT if possible) each evaluated on a nominal view clone (no
    future arrivals) by continuing with the base policy until a common time cut now + H_T (or the clone finishes); score
    = mean over the workflows active at the decision of the C2 cost of a projected response: R_hat = max(R_est,
    max over undispatched tasks of (earliest data-ready estimate + c_q rank)) and E + the undispatched tasks' minimum
    busy energy. Only decisions with more than one distinct candidate are rolled out."""

    def __init__(self, base, kappa, lam=1.0, nc=4, h_mult=6.0, max_steps=150, allow_wait=True):
        self.allow_wait = allow_wait; self.base = make_policy(base, kappa, lam); self.joint_kw = (kappa, lam); self.nc = nc; self.h_mult = h_mult
        self.max_steps = max_steps; self.calls = 0; self.deviate = 0

    def _score(self, cl, act):
        sc = []; pf = cl.pf; now = cl.now if cl.now is not None else 0.0
        for j in act:
            inf = cl.info[j]; un = np.nonzero(cl.asg[j] < 0)[0]; R = cl.R_est[j]; E = cl.E[j]
            for t in un:
                rd = max([cl.R_est[j] if np.isnan(cl.fin[j][u]) else cl.fin[j][u] for u, _ in inf["preds"][t]] + [now])
                R = max(R, rd + CQ * inf["rank"][t])
            if len(un): E += float(np.sum(cl.spec.workflows[j].work[un])) * float(np.min(pf.p_busy / pf.speed))
            sc.append(sla_cost(R - cl.spec.arrivals[j], E, inf["lb"], cl.spec.w1[j], cl.alpha[j]))
        return float(np.mean(sc))

    def __call__(self, sim):
        kappa, lam = self.joint_kw; base_a = self.base(sim); ctx = Ctx(sim)
        od = order_urg(sim, kappa)[:8]; pairs = []
        for r, p in enumerate(od):
            _, i, t = sim.pool[p]; s, f = mscore(sim, i, t, kappa, lam, ctx); b = s.min()
            pairs += [(s[k] - b + 0.3 * r / 8, f[k], p, int(k)) for k in ctx.idle_idx]
        pairs.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        cands = [base_a] + [("go", p, k) for _, _, p, k in pairs[: self.nc] if ("go", p, k) != base_a]
        if self.allow_wait and sim.can_wait(): cands.append(("wait",))
        if len(cands) == 1: return base_a
        n = np.array([wf.n for wf in sim.spec.workflows])
        act = np.nonzero((sim.spec.arrivals <= sim.now + 1e-12) & (sim.done_true < n))[0]
        H = self.h_mult * float(np.mean(1.0 / sim.pf.speed)) * float(np.mean([w.work.mean() for w in sim.spec.workflows]))
        cut = sim.now + H; best, bs = base_a, np.inf
        for a in cands:
            cl = PC.view_clone(sim); apply(cl, a); k = 0
            while not cl.done and cl.now < cut and k < self.max_steps:
                apply(cl, self.base(cl)); k += 1
            sc = self._score(cl, act)
            if sc < bs - 1e-9: best, bs = a, sc
        self.calls += 1; self.deviate += best != base_a
        return best
