"""Pool-ES policy: permutation-equivariant pairwise scorer over (ready task, idle machine) + WAIT head,
numpy forward, flat parameter vector (for ES).

Candidates: top-8 most urgent pool tasks U (urgency of pool_baselines: (D_k - now - 3 rank) / LB_R, kappa 0.5,
preference-weighted) plus up to 8 more of the most urgent tasks that hit the warm cache of some idle machine (<= 16 tasks)
x all idle machines. WAIT is offered only if sim.can_wait(), some machine is busy, some candidate task scores better on a
busy machine than on its best idle one by > WAIT_MARGIN, and fewer than MAX_WAIT consecutive WAITs were taken.

Pair logit = -10 * J(t, m) + MLP(x(t, m)), J = Pool-Joint's regret s(t, m) - min_all s(t, .) + 0.3 pos(t) / 8 (prior, so
the zero-output network is Pool-Joint on the extended candidate set); x = 20 compact physical features (see FEATS).
WAIT logit = -10 J(best pair) + 5 x small MLP of 5 features (best-pair regret, best busy-vs-idle gain, its remaining busy time / LB_R, idle
fraction, rho_hat). Greedy argmax over pairs and WAIT."""
from __future__ import annotations

import numpy as np

import common as CM
import pool_baselines as PB

KAPPA, LAM, NU, NC = 0.5, 1.0, 8, 8          # urgency / score kappa, evict lam, urgent tasks, extra cache-hit tasks
WAIT_MARGIN, MAX_WAIT = 0.02, 3
NF, NH, NW, NHW = 20, 48, 5, 16
FEATS = ["slog_u", "u<0", "w1", "log_rel_work", "log_n/100", "slog_s", "slog_regret_all", "slog_regret_idle", "slog_(f-now)/LB_R",
         "dE/LB_E", "warm_hit", "evicts", "victim_need_all", "victim_need_urg", "victim_last_copy", "is_cloud", "speed_rel",
         "rho_hat", "trend", "pos/16"]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


# Parameters
SHAPES = [("W1", (NF, NH)), ("b1", (NH,)), ("W2", (NH, NH)), ("b2", (NH,)), ("w3", (NH,)), ("b3", ()),
          ("V1", (NW, NHW)), ("c1", (NHW,)), ("v2", (NHW,)), ("c2", ())]
NPAR = int(sum(np.prod(s) for _, s in SHAPES))


def unpack(theta):
    out = {}; o = 0
    for k, s in SHAPES:
        n = int(np.prod(s)); out[k] = theta[o:o + n].reshape(s); o += n
    return out


def init_theta(seed=0):
    r = np.random.default_rng(seed); P = {}
    P["W1"] = r.normal(0, 1 / np.sqrt(NF), (NF, NH)); P["b1"] = np.zeros(NH)
    P["W2"] = r.normal(0, 1 / np.sqrt(NH), (NH, NH)); P["b2"] = np.zeros(NH)
    P["w3"] = r.normal(0, 0.1 / np.sqrt(NH), NH); P["b3"] = np.zeros(())
    P["V1"] = r.normal(0, 1 / np.sqrt(NW), (NW, NHW)); P["c1"] = np.zeros(NHW)
    P["v2"] = r.normal(0, 0.1 / np.sqrt(NHW), NHW); P["c2"] = np.full((), -0.2)
    return np.concatenate([np.asarray(P[k], float).ravel() for k, _ in SHAPES])


# Features
def machine_cache_cols(sim, ctx):
    """Per machine (task independent): pool full, LRU victim, victim needed (all / urgent), victim last copy on its tier."""
    m = sim.pf.m; tier = sim.pf.tier
    full = np.array([len(sim.cache[k]) >= sim.kcap[k] for k in range(m)])
    vic = np.array([sim.cache[k][0] if sim.cache[k] else -1 for k in range(m)])
    n = np.array([wf.n for wf in sim.spec.workflows])
    act = np.nonzero((sim.spec.arrivals <= sim.now + 1e-12) & (sim.dispatched < n))[0]
    urg = np.zeros(CM.C.NIMG, int)
    for j in act:
        if sim.spec.w1[j] >= 0.6: urg += np.bincount(sim.img_task[j][sim.asg[j] < 0], minlength=CM.C.NIMG)
    last = np.array([float(vic[k] >= 0 and not any(vic[k] in sim.cache[kk] for kk in range(m) if kk != k and tier[kk] == tier[k])) for k in range(m)])
    return full, vic, urg, last


def decision(sim, theta, state=None, return_feats=False):
    """Returns the action ('go', p, k) or ('wait',), plus diagnostics."""
    P = unpack(theta) if not isinstance(theta, dict) else theta
    ctx = PB.Ctx(sim); idle = ctx.idle_idx; pool = sim.pool
    od = PB.order_urg(sim, KAPPA)
    cand = list(od[:NU]); idle_caches = set(g for k in idle for g in sim.cache[k])
    extra = [p for p in od[NU:] if int(sim.img_task[pool[p][1]][pool[p][2]]) in idle_caches][:NC]
    cand += extra
    full, vic, urg, last = machine_cache_cols(sim, ctx)
    rho, tr = CM.rate_est(sim); pf = sim.pf; mean_speed = pf.speed.mean()
    X = []; J = []; meta = []; best_gain = (-np.inf, 0.0); best_reg = np.inf
    busy = ~ctx.idle; nid = len(idle); is_cloud = (pf.tier[idle] == 1).astype(float); spd = pf.speed[idle] / mean_speed
    for pos, p in enumerate(cand):
        _, i, t = pool[p]; inf = sim.info[i]; lb = inf["lb"]; w = sim.spec.w1[i]; wf = sim.spec.workflows[i]
        c = sim.cand(i, t); f, dE = c[:, 1].copy(), c[:, 3].copy(); dE0 = dE.copy()
        g = int(sim.img_task[i][t]); miss = sim.miss(i, t); cnt = ctx.cnt.copy(); cnt[g] -= 1
        evm = miss & full & (vic != g) & (vic >= 0)
        needv = np.where(vic >= 0, cnt[np.maximum(vic, 0)], 0)
        pen = evm & (needv > 0)                                   # Evict-Slack penalty (pool_baselines.mscore)
        f[pen] += LAM * sim.tcold[pen]; dE[pen] += LAM * pf.p_busy[pen] * sim.tcold[pen]
        rem = max((inf["rank"][q] for q, _ in inf["succs"][t]), default=0.0)
        D = sim.spec.arrivals[i] + KAPPA * sim.alpha[i] * lb[0]; T = np.maximum(0.0, f + PB.CQ * rem - D)
        s = w * (T / lb[0] + (T > 1e-9)) + (1 - w) * dE / lb[1]
        smin = s.min(); si = s[idle]; sidle = si.min()
        if busy.any():
            kb = int(np.nonzero(busy)[0][np.argmin(s[busy])]); gain = sidle - s[kb]
            if gain > best_gain[0]: best_gain = (gain, (sim.est_free[kb] - sim.now) / lb[0])
        u = (sim.spec.arrivals[i] + KAPPA * sim.alpha[i] * lb[0] - sim.now - PB.CQ * inf["rank"][t]) / lb[0]
        ev = evm[idle].astype(float); hit = (~miss[idle]).astype(float)
        na = ev * np.log1p(np.maximum(needv[idle], 0)) / 5; nu = ev * np.log1p(urg[np.maximum(vic[idle], 0)]) / 5
        rel_work = wf.work[t] * wf.n / wf.work.sum(); one = np.ones(nid)
        X.append(np.stack([one * slog(u), one * float(u < 0), one * w, one * np.log(max(rel_work, 1e-3)), one * np.log(wf.n / 100),
                           slog(si), slog(si - smin), slog(si - sidle), slog((f[idle] - sim.now) / lb[0]), np.minimum(dE0[idle] / lb[1], 5.0),
                           hit, ev, na, nu, last[idle] * ev, is_cloud, spd, one * min(rho, 3.0), one * float(np.clip(tr, -2, 2)), one * pos / 16], 1))
        J.append(si - smin + 0.3 * pos / NU); meta += [(p, int(k)) for k in idle]
        best_reg = min(best_reg, float((si - smin).min()))
    X = np.concatenate(X); J = np.concatenate(J)
    h = np.tanh(X @ P["W1"] + P["b1"]); h = np.tanh(h @ P["W2"] + P["b2"]); logit = -10.0 * J + h @ P["w3"] + P["b3"]
    j = int(np.argmax(logit)); act = ("go", *meta[j]); wl = -np.inf
    st = state if state is not None else {}
    can_w = sim.can_wait() and (~ctx.idle).any() and best_gain[0] > WAIT_MARGIN and st.get("consec", 0) < MAX_WAIT
    if can_w:
        xw = np.array([slog(best_reg), slog(best_gain[0]), slog(best_gain[1]), len(idle) / pf.m, min(rho, 3.0)])
        # WAIT logit relative to the best pair's prior: wait iff 5 * waitMLP > MLP(best pair) (+ its prior offset cancels)
        wl = -10.0 * J[j] + 5.0 * float(np.tanh(xw @ P["V1"] + P["c1"]) @ P["v2"] + P["c2"])
        if wl > logit[j]: act = ("wait",)
    st["consec"] = st.get("consec", 0) + 1 if act[0] == "wait" else 0
    if return_feats: return act, X, can_w
    return act


def run_policy(sim, theta, return_stats=False):
    P = unpack(theta); st = {}; sim.reset(); dec = 0; nw = 0; ncw = 0
    while not sim.done:
        a = decision(sim, P, st); dec += 1; nw += a[0] == "wait"
        PB.apply(sim, a)
    return (dec, nw) if return_stats else None
