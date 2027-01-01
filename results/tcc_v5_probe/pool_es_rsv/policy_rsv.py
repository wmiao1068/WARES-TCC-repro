"""ReservePool-ES policy: permutation-equivariant pairwise scorer over (ready task, candidate machine) on
ReservePoolSim, candidate machines = idle U busy_unreserved. No WAIT head (removed: zero contribution in pool_es).

Candidates: top-8 most urgent pool tasks (pool_baselines urgency, kappa 0.5) plus up to 8 more of the most urgent tasks
that hit the warm cache of some candidate machine (<= 16 tasks) x all candidate machines.
Pair logit = -10 * J(t, m) + MLP(x(t, m)); J = ReservePool-Joint's regret s(t, m) - min_all s(t, .) + 0.3 pos(t) / 8, so
the zero-output network is ReservePool-Joint (kappa 0.5, lam 1) on the extended task set. Greedy argmax.
x = 22 features: the 20 of pool_es/policy.py (the "idle" regret is now vs the best candidate machine) + is_busy and
slog(remaining busy time / LB_R) (nominal: est_free - now; 0 for idle machines)."""
from __future__ import annotations

import numpy as np

import common_rsv as CR
import pool_baselines as PB
import reserve_pool_sim as RS

KAPPA, LAM, NU, NC = 0.5, 1.0, 8, 8
NF, NH = 22, 48
FEATS = ["slog_u", "u<0", "w1", "log_rel_work", "log_n/100", "slog_s", "slog_regret_all", "slog_regret_cand", "slog_(f-now)/LB_R",
         "dE/LB_E", "warm_hit", "evicts", "victim_need_all", "victim_need_urg", "victim_last_copy", "is_cloud", "speed_rel",
         "rho_hat", "trend", "pos/16", "is_busy", "slog_rem_busy/LB_R"]
SHAPES = [("W1", (NF, NH)), ("b1", (NH,)), ("W2", (NH, NH)), ("b2", (NH,)), ("w3", (NH,)), ("b3", ())]
NPAR = int(sum(np.prod(s) for _, s in SHAPES))


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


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
    return np.concatenate([np.asarray(P[k], float).ravel() for k, _ in SHAPES])


def machine_cache_cols(sim):
    m = sim.pf.m; tier = sim.pf.tier
    full = np.array([len(sim.cache[k]) >= sim.kcap[k] for k in range(m)])
    vic = np.array([sim.cache[k][0] if sim.cache[k] else -1 for k in range(m)])
    n = np.array([wf.n for wf in sim.spec.workflows])
    act = np.nonzero((sim.spec.arrivals <= sim.now + 1e-12) & (sim.dispatched < n))[0]
    urg = np.zeros(CR.C.NIMG, int)
    for j in act:
        if sim.spec.w1[j] >= 0.6: urg += np.bincount(sim.img_task[j][sim.asg[j] < 0], minlength=CR.C.NIMG)
    last = np.array([float(vic[k] >= 0 and not any(vic[k] in sim.cache[kk] for kk in range(m) if kk != k and tier[kk] == tier[k])) for k in range(m)])
    return full, vic, urg, last


def decision(sim, P, return_feats=False):
    ctx = PB.Ctx(sim); M = np.nonzero(sim.cand_mask())[0]; pool = sim.pool
    od = PB.order_urg(sim, KAPPA)
    cand = list(od[:NU]); mc = set(g for k in M for g in sim.cache[k])
    cand += [p for p in od[NU:] if int(sim.img_task[pool[p][1]][pool[p][2]]) in mc][:NC]
    full, vic, urg, last = machine_cache_cols(sim)
    rho, tr = CR.rate_est(sim); pf = sim.pf; mean_speed = pf.speed.mean()
    nm = len(M); is_cloud = (pf.tier[M] == 1).astype(float); spd = pf.speed[M] / mean_speed
    busy = (~ctx.idle[M]).astype(float); remb = np.maximum(sim.est_free[M] - sim.now, 0.0) * busy
    X = []; J = []; meta = []
    for pos, p in enumerate(cand):
        _, i, t = pool[p]; inf = sim.info[i]; lb = inf["lb"]; w = sim.spec.w1[i]; wf = sim.spec.workflows[i]
        c = sim.cand(i, t); f, dE = c[:, 1].copy(), c[:, 3].copy(); dE0 = dE.copy()
        g = int(sim.img_task[i][t]); miss = sim.miss(i, t); cnt = ctx.cnt.copy(); cnt[g] -= 1
        evm = miss & full & (vic != g) & (vic >= 0)
        needv = np.where(vic >= 0, cnt[np.maximum(vic, 0)], 0)
        pen = evm & (needv > 0)
        f[pen] += LAM * sim.tcold[pen]; dE[pen] += LAM * pf.p_busy[pen] * sim.tcold[pen]
        rem = max((inf["rank"][q] for q, _ in inf["succs"][t]), default=0.0)
        D = sim.spec.arrivals[i] + KAPPA * sim.alpha[i] * lb[0]; T = np.maximum(0.0, f + PB.CQ * rem - D)
        s = w * (T / lb[0] + (T > 1e-9)) + (1 - w) * dE / lb[1]
        smin = s.min(); sm = s[M]; scand = sm.min()
        u = (sim.spec.arrivals[i] + KAPPA * sim.alpha[i] * lb[0] - sim.now - PB.CQ * inf["rank"][t]) / lb[0]
        ev = evm[M].astype(float); hit = (~miss[M]).astype(float)
        na = ev * np.log1p(np.maximum(needv[M], 0)) / 5; nu = ev * np.log1p(urg[np.maximum(vic[M], 0)]) / 5
        rel_work = wf.work[t] * wf.n / wf.work.sum(); one = np.ones(nm)
        X.append(np.stack([one * slog(u), one * float(u < 0), one * w, one * np.log(max(rel_work, 1e-3)), one * np.log(wf.n / 100),
                           slog(sm), slog(sm - smin), slog(sm - scand), slog((f[M] - sim.now) / lb[0]), np.minimum(dE0[M] / lb[1], 5.0),
                           hit, ev, na, nu, last[M] * ev, is_cloud, spd, one * min(rho, 3.0), one * float(np.clip(tr, -2, 2)), one * pos / 16,
                           busy, slog(remb / lb[0])], 1))
        J.append(sm - smin + 0.3 * pos / NU); meta += [(p, int(k)) for k in M]
    X = np.concatenate(X); J = np.concatenate(J)
    h = np.tanh(X @ P["W1"] + P["b1"]); h = np.tanh(h @ P["W2"] + P["b2"]); logit = -10.0 * J + h @ P["w3"] + P["b3"]
    j = int(np.argmax(logit)); act = ("go", *meta[j])
    if return_feats: return act, X
    return act


def run_policy(sim, theta, return_stats=False):
    P = unpack(theta) if not isinstance(theta, dict) else theta; sim.reset(); dec = 0
    while not sim.done:
        a = decision(sim, P); dec += 1; RS.apply(sim, a)
    return (dec, sim.n_rsv) if return_stats else None
