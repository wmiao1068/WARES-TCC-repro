"""Ablation variants of the ReservePool-ES policy. policy_rsv.py is NOT modified; this file re-implements
its decision() with a module-level MODE (set from env ABL_MODE at import, or configure(); worker processes are forked
after the parent set it, so they inherit it):
  rpes    : identical to policy_rsv.decision (regression-checked in preflight_abl.py).
  noprior : A1 - same 22 features, same 22-48-48-1 MLP, logit = MLP(x) (no -10 J residual prior).
  nocache : A2 - same prior form and MLP, cache / eviction information removed everywhere it enters the policy:
            (i) the 5 cache features (warm_hit, evicts, victim_need_all, victim_need_urg, victim_last_copy) are 0,
            (ii) lam = 0: no eviction penalty in f / dE, hence neither in J nor in the regret features 5-8,
            (iii) the 8 extra candidate tasks are the next 8 most urgent (od[8:16]) instead of the 8 most urgent
                  tasks that hit a warm cache (that selection is itself cache information).
            Kept: sim.cand() includes the candidate machine's own cold-start delay in its finish time / energy
            (physical EFT, available to every EFT scheduler including the cache-unaware Pool-Joint).
pairs(sim) returns (X, J, meta) for the PPO ablation (A3), which shares these features and the -10 J prior."""
from __future__ import annotations

import os

import numpy as np

import common_rsv as CR
import pool_baselines as PB
import reserve_pool_sim as RS
import policy_rsv as PR

KAPPA, NU, NC, NF, NH = PR.KAPPA, PR.NU, PR.NC, PR.NF, PR.NH
FEATS, SHAPES, NPAR, unpack, init_theta, slog = PR.FEATS, PR.SHAPES, PR.NPAR, PR.unpack, PR.init_theta, PR.slog
CACHE_IDX = [FEATS.index(k) for k in ("warm_hit", "evicts", "victim_need_all", "victim_need_urg", "victim_last_copy")]
MODES = ("rpes", "noprior", "nocache")
MODE = os.environ.get("ABL_MODE", "rpes")
assert MODE in MODES, MODE


def configure(mode):
    global MODE
    assert mode in MODES, mode; MODE = mode


def pairs(sim):
    nocache = MODE == "nocache"; lam = 0.0 if nocache else PR.LAM
    ctx = PB.Ctx(sim); M = np.nonzero(sim.cand_mask())[0]; pool = sim.pool
    od = PB.order_urg(sim, KAPPA)
    cand = list(od[:NU])
    if nocache:
        cand += list(od[NU:NU + NC])
    else:
        mc = set(g for k in M for g in sim.cache[k])
        cand += [p for p in od[NU:] if int(sim.img_task[pool[p][1]][pool[p][2]]) in mc][:NC]
    full, vic, urg, last = PR.machine_cache_cols(sim)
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
        f[pen] += lam * sim.tcold[pen]; dE[pen] += lam * pf.p_busy[pen] * sim.tcold[pen]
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
    if nocache: X[:, CACHE_IDX] = 0.0
    return X, J, meta


def mlp(P, X):
    h = np.tanh(X @ P["W1"] + P["b1"]); h = np.tanh(h @ P["W2"] + P["b2"]); return h @ P["w3"] + P["b3"]


def logits(P, X, J):
    return mlp(P, X) if MODE == "noprior" else -10.0 * J + mlp(P, X)


def decision(sim, P, return_feats=False):
    X, J, meta = pairs(sim); j = int(np.argmax(logits(P, X, J))); act = ("go", *meta[j])
    if return_feats: return act, X
    return act


def run_policy(sim, theta, return_stats=False):
    P = unpack(theta) if not isinstance(theta, dict) else theta; sim.reset(); dec = 0
    while not sim.done:
        a = decision(sim, P); dec += 1; RS.apply(sim, a)
    return (dec, sim.n_rsv) if return_stats else None
