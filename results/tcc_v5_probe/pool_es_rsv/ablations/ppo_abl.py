"""A3: PPO on exactly the RPES decision problem - ReservePoolSim, the RPES candidate set (top-8 urgent +
8 warm-cache hits) x candidate machines, the 22 pairwise features and the same 22-48-48-1 tanh scorer with the same
-10 J residual prior and the same initial theta as ES seed 0 (policy_abl MODE rpes):
    pi(a | s) = softmax_a( (-10 J_a + MLP(x_a)) / tau ),   greedy evaluation = argmax (tau-invariant, = RPES decision rule).
Training recipe = our strongest PPO recipe (stream_ppo_c2_v5 S05; v4 / v5 sources are not modified or imported for
training): per-step reward from the S05 projected-response potential (kappa_s 0.5, c_q 3: while workflow i has a
committed task u with an uncommitted successor v, R_hat = max(R_end - a, (max fin[u] + 3 rank[v] - a) / 0.5), else the
true R; r_t = -(Phi_i(after) - Phi_i(before)) for the workflow of the committed task, scored workflows only, so
sum_t r_t = -sum_i c_i exactly - checked per trajectory), gamma 0.99, GAE lambda 0.95, critic targets x vscale 0.5,
clip 0.2, 4 actor epochs + 6 critic epochs, Adam actor LR cosine 2e-4 -> 1e-5, critic LR 1e-3, entropy 0.003 -> 0.0002,
grad clip 0.5 / 1.0, critic burn-in (actor frozen) for the first BURN iterations, advantages normalized per batch.
Critic (training only, may use privileged state): DeepSets over the decision's pair rows (22 -> 64 -> 64 tanh, mean and
max pooled) + 8 global state features -> 64 -> 1.
Training streams: CM.train_spec(n=20) (= ES training-stream distribution), 16 streams x 2 trajectories per iteration.
  preflight : PYTHONPATH=... python .../ablations/ppo_abl.py preflight
  train     : PYTHONPATH=... python .../ablations/ppo_abl.py train SEED ITERS TAU [--workers W] [--burn B]
Outputs ablations/ppo/ (theta_ppo_seed{S}_it{k}.npy every 10 iterations, _final.npy, log json)."""
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common_rsv as CM, reserve_pool_sim as RS, rsv_baselines as RB, policy_abl as PA
from eval_sealed_c2_v4 import metrics
from probe_dynamic_v4 import sla_cost
OUT = HERE / "ppo"; OUT.mkdir(exist_ok=True)
KS, CQ, GAMMA, LAMBDA, VS = 0.5, 3.0, 0.99, 0.95, 0.5
N_WF, N_STREAMS, N_TRAJ = 20, 16, 2
LR_COS, LR_C, ENT, CLIP, EP_A, EP_C, MB = (2e-4, 1e-5), 1e-3, (0.003, 0.0002), 0.2, 4, 6, 256
VAL_EVERY = 10; VAL_JOBS = [("dev_mix", c, 0) for c in range(6)]
NG = 8


def proj_R(sim, i):
    inf = sim.info[i]; wf = sim.spec.workflows[i]
    if "_abl_edges" not in inf:
        uv = np.array([(u, v) for u in range(wf.n) for v, _ in inf["succs"][u]], dtype=int).reshape(-1, 2)
        inf["_abl_edges"] = (uv[:, 0], uv[:, 1], inf["rank"][uv[:, 1]] if len(uv) else np.zeros(0))
    U, V, rk = inf["_abl_edges"]; a = sim.spec.arrivals[i]; R = sim.R_end[i] - a
    if len(U):
        com = sim.asg[i] >= 0; m = com[U] & ~com[V]
        if m.any(): R = max(R, (float(np.max(sim.fin[i][U[m]] + CQ * rk[m])) - a) / KS)
    return R


def phi(sim, i):
    return sla_cost(proj_R(sim, i), sim.E[i], sim.info[i]["lb"], sim.spec.w1[i], sim.alpha[i])


def glob(sim, M):
    n = np.array([wf.n for wf in sim.spec.workflows]); arr = sim.spec.arrivals <= sim.now + 1e-12
    act = int(np.sum(arr & (sim.dispatched < n))); rho, tr = CM.rate_est(sim)
    return np.array([np.log1p(len(sim.pool)), len(M) / sim.pf.m, float(np.mean(sim.idle())), np.log1p(act), min(rho, 3.0),
                     float(np.clip(tr, -2, 2)), arr.mean(), 1.0 - sim.n_left / n.sum()], np.float32)


def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


def rollout(args):
    theta, tau, stream_seed, traj_seed, kind = args
    spec, pf, noise, alpha = CM.train_spec(np.random.default_rng(stream_seed), n=N_WF); s = RS.rsv_sim(spec, pf, noise, alpha)
    if kind == "ref":
        pol = RB.rpj(0.5, 1.0); s.reset()
        while not s.done: RS.apply(s, pol(s))
        return dict(ref=metrics(s, s.objectives())["primary"])
    P = PA.unpack(theta); rng = np.random.default_rng(traj_seed); s.reset(); O = dict(X=[], J=[], a=[], lp=[], r=[], g=[], H=[])
    while not s.done:
        X, J, meta = PA.pairs(s); M = np.nonzero(s.cand_mask())[0]
        if kind == "greedy":
            a = int(np.argmax(PA.logits(P, X, J))); p = None
        else:
            p = softmax(PA.logits(P, X, J) / tau); a = int(rng.choice(len(p), p=p))
        g = glob(s, M); i = s.pool[meta[a][0]][1]; sc = bool(s.spec.scored[i]); b = phi(s, i) if sc else 0.0
        RS.apply(s, ("go", *meta[a])); r = -(phi(s, i) - b) if sc else 0.0
        if p is not None:
            O["X"].append(X.astype(np.float32)); O["J"].append(J.astype(np.float32)); O["a"].append(a); O["lp"].append(float(np.log(p[a] + 1e-30)))
            O["g"].append(g); O["H"].append(float(-(p * np.log(p + 1e-30)).sum()))
        O["r"].append(r)
    m = metrics(s, s.objectives()); tele = float(np.sum(O["r"]) + m["primary"] * m["n_scored"])
    st = dict(primary=m["primary"], viol=m["viol"], cold=s.cold_rate(), rsv=s.rsv_rate(), steps=len(O["r"]), tele=tele)
    if kind == "greedy": return dict(stat=st)
    L = np.array([len(x) for x in O["X"]])
    return dict(X=np.concatenate(O["X"]), J=np.concatenate(O["J"]), L=L, a=np.array(O["a"]), lp=np.array(O["lp"], np.float32),
                r=np.array(O["r"], np.float32), g=np.stack(O["g"]), stat=dict(st, entropy=float(np.mean(O["H"])), rows=int(L.sum())))


def val_job(args):
    theta, (su, c, d) = args; spec, pf, noise, alpha = CM.make_spec(su, c, d); s = RS.rsv_sim(spec, pf, noise, alpha)
    dec, nr = PA.run_policy(s, theta, return_stats=True); m = metrics(s, s.objectives())
    return dict(primary=m["primary"], viol=m["viol"], cold=s.cold_rate(), rsv=nr / dec)


def gae(r, v):
    n = len(r); adv = np.zeros(n, np.float32); last = 0.0
    for t in range(n - 1, -1, -1):
        nv = v[t + 1] if t + 1 < n else 0.0
        last = r[t] + GAMMA * nv - v[t] + GAMMA * LAMBDA * last; adv[t] = last
    return adv


# Torch learner
def build_torch():
    import torch, torch.nn as nn

    class Actor(nn.Module):
        def __init__(self, theta):
            super().__init__(); P = PA.unpack(np.asarray(theta, np.float64))
            self.p = nn.ParameterDict({k: nn.Parameter(torch.tensor(np.asarray(P[k]), dtype=torch.float32)) for k, _ in PA.SHAPES})

        def forward(self, X, J):
            h = torch.tanh(X @ self.p["W1"] + self.p["b1"]); h = torch.tanh(h @ self.p["W2"] + self.p["b2"])
            return -10.0 * J + h @ self.p["w3"] + self.p["b3"]

        def theta(self):
            return np.concatenate([self.p[k].detach().double().numpy().ravel() for k, _ in PA.SHAPES])

    class Critic(nn.Module):
        def __init__(self):
            super().__init__(); self.phi = nn.Sequential(nn.Linear(PA.NF, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head = nn.Sequential(nn.Linear(128 + NG, 64), nn.Tanh(), nn.Linear(64, 1))

        def forward(self, X, seg, nd, L, G):
            h = self.phi(X); s = torch.zeros(nd, 64).index_add_(0, seg, h) / L[:, None]
            mx = torch.full((nd, 64), -1e9).scatter_reduce(0, seg[:, None].expand(-1, 64), h, "amax", include_self=True)
            return self.head(torch.cat([s, mx, G], 1)).squeeze(-1)
    return torch, Actor, Critic


def seg_logp(torch, logit, seg, nd, chosen):
    mx = torch.full((nd,), -1e30).scatter_reduce(0, seg, logit.detach(), "amax", include_self=True)
    z = logit - mx[seg]; se = torch.zeros(nd).index_add_(0, seg, torch.exp(z)); lse = torch.log(se)
    lp_all = z - lse[seg]; ent = -torch.zeros(nd).index_add_(0, seg, torch.exp(lp_all) * lp_all)
    return lp_all[chosen], ent


def batch_rows(off, idx):
    L = off[idx + 1] - off[idx]; start = np.repeat(off[idx], L); within = np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L)
    return start + within, np.repeat(np.arange(len(idx)), L), L


def train(seed, iters, tau, workers, burn):
    torch, Actor, Critic = build_torch(); torch.manual_seed(seed); torch.set_num_threads(4); F = torch.nn.functional
    PA.configure("rpes"); assert CM.RHO_MODE == "ref"
    actor = Actor(PA.init_theta(seed)); critic = Critic()
    oa = torch.optim.Adam(actor.parameters(), lr=LR_COS[0]); oc = torch.optim.Adam(critic.parameters(), lr=LR_C)
    rng = np.random.default_rng(31_000 + seed); name = f"ppo_seed{seed}"; logp_ = OUT / f"{name}.log.json"; t0 = time.monotonic(); n_ep = n_dec = 0
    pool = mp.get_context("fork").Pool(workers)
    v0 = pool.map(val_job, [(actor.theta(), j) for j in VAL_JOBS])
    log = [dict(iter=-1, tau=tau, burn=burn, workers=workers, recipe=dict(KS=KS, CQ=CQ, GAMMA=GAMMA, LAMBDA=LAMBDA, VS=VS, LR_COS=LR_COS, LR_C=LR_C,
                ENT=ENT, CLIP=CLIP, EP_A=EP_A, EP_C=EP_C, MB=MB, N_WF=N_WF, N_STREAMS=N_STREAMS, N_TRAJ=N_TRAJ),
                val_cost=float(np.mean([r["primary"] for r in v0])), val_cold=float(np.mean([r["cold"] for r in v0])))]
    print(json.dumps(log[0]), flush=True)
    for it in range(iters):
        fr = it / max(iters - 1, 1); ent_c = ENT[0] + (ENT[1] - ENT[0]) * fr
        for gp in oa.param_groups: gp["lr"] = LR_COS[1] + 0.5 * (LR_COS[0] - LR_COS[1]) * (1 + np.cos(np.pi * fr))
        th = actor.theta(); ss = [int(rng.integers(1 << 30)) for _ in range(N_STREAMS)]
        jobs = [(th, tau, s_, int(rng.integers(1 << 30)), "ppo") for s_ in ss for _ in range(N_TRAJ)] + [(th, tau, s_, 0, "ref") for s_ in ss]
        Rr = pool.map(rollout, jobs, chunksize=1); T = Rr[:len(ss) * N_TRAJ]; ref = [x["ref"] for x in Rr[len(ss) * N_TRAJ:]]
        # flatten; only steps where a choice was sampled carry data (all steps here); r has one entry per decision
        X = torch.as_tensor(np.concatenate([t["X"] for t in T])); J = torch.as_tensor(np.concatenate([t["J"] for t in T]))
        Ls = np.concatenate([t["L"] for t in T]); off = np.concatenate([[0], np.cumsum(Ls)]); nd = len(Ls)
        G = torch.as_tensor(np.concatenate([t["g"] for t in T])); Lt = torch.as_tensor(Ls, dtype=torch.float32)
        A = torch.as_tensor(off[:-1] + np.concatenate([t["a"] for t in T])); LP = torch.as_tensor(np.concatenate([t["lp"] for t in T]))
        with torch.no_grad():
            V = []
            for k in range(0, nd, 2048):
                idx = np.arange(k, min(k + 2048, nd)); rows, seg, L = batch_rows(off, idx)
                V.append(critic(X[rows], torch.as_tensor(seg), len(idx), torch.as_tensor(L, dtype=torch.float32), G[idx]).numpy() / VS)
            V = np.concatenate(V)
        ADV, RET, o = [], [], 0
        for t in T:
            n = len(t["r"]); v = V[o:o + n]; adv = gae(t["r"], v); ADV.append(adv); RET.append(adv + v); o += n
        ADV = np.concatenate(ADV); RET = np.concatenate(RET); ADVn = torch.as_tensor((ADV - ADV.mean()) / (ADV.std() + 1e-8)); RETt = torch.as_tensor(RET)
        huber_lin = float(np.mean(np.abs(VS * RET - VS * V) > 1.0))
        freeze = it < burn; kl = cf = en = vl = 0.0; na = nb = 0
        for ep in range(max(EP_A, EP_C)):
            perm = np.random.default_rng([seed, it, ep]).permutation(nd)
            for k in range(0, nd, MB):
                idx = np.sort(perm[k:k + MB]); rows, seg, L = batch_rows(off, idx); segt = torch.as_tensor(seg); ti = torch.as_tensor(idx)
                if ep < EP_C:
                    vp = critic(X[rows], segt, len(idx), torch.as_tensor(L, dtype=torch.float32), G[ti])
                    vloss = F.smooth_l1_loss(vp, VS * RETt[ti]); oc.zero_grad(); vloss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); oc.step(); vl += float(vloss); nb += 1
                if ep >= EP_A or freeze: continue
                chosen = torch.as_tensor(np.searchsorted(rows, A[ti].numpy()))
                logit = actor(X[rows], J[rows]) / tau; lp, ent = seg_logp(torch, logit, segt, len(idx), chosen)
                ratio = torch.exp(lp - LP[ti]); ad = ADVn[ti]
                pl = -torch.min(ratio * ad, torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * ad).mean(); e = ent.mean()
                oa.zero_grad(); (pl - ent_c * e).backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5); oa.step()
                with torch.no_grad():
                    kl += float((LP[ti] - lp).mean()); cf += float(((ratio - 1).abs() > CLIP).float().mean()); en += float(e); na += 1
        n_ep += len(T); n_dec += nd; st = [t["stat"] for t in T]; na = max(na, 1)
        rec = dict(iter=it, lr=oa.param_groups[0]["lr"], ent_coef=ent_c, freeze=freeze, decisions=nd, rows=int(off[-1]), episodes_total=n_ep,
                   decisions_total=n_dec, train_cost=float(np.mean([s_["primary"] for s_ in st])),
                   train_rel_rpj=float(np.mean([st[j]["primary"] / ref[j // N_TRAJ] - 1 for j in range(len(st))])),
                   train_cold=float(np.mean([s_["cold"] for s_ in st])), entropy_sampled=float(np.mean([s_["entropy"] for s_ in st])),
                   tele_max=float(np.max(np.abs([s_["tele"] for s_ in st]))), ret_mean=float(RET.mean()), ret_absmax=float(np.abs(RET).max()),
                   huber_linear_frac=huber_lin, vloss=vl / max(nb, 1), kl=kl / na, clipfrac=cf / na, entropy=en / na, sec=time.monotonic() - t0)
        if (it + 1) % VAL_EVERY == 0 or it == iters - 1:
            th = actor.theta(); v = pool.map(val_job, [(th, j) for j in VAL_JOBS]); np.save(OUT / f"theta_{name}_it{it + 1}.npy", th)
            rec.update(val_cost=float(np.mean([r["primary"] for r in v])), val_cold=float(np.mean([r["cold"] for r in v])), val_rsv=float(np.mean([r["rsv"] for r in v])))
        log.append(rec); logp_.write_text(json.dumps(log, indent=1))
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    np.save(OUT / f"theta_{name}_final.npy", actor.theta()); pool.close(); print("done", f"{time.monotonic() - t0:.0f}s", flush=True)


def preflight():
    """(1) torch Actor == numpy logits on a real decision; segment log-softmax == numpy; (2) per tau: sampled vs greedy
    cost on 4 training streams, entropy, decisions, rows; exact telescoping; return / value-target scale (Huber zone)."""
    torch, Actor, Critic = build_torch(); PA.configure("rpes"); out = {}
    th = PA.init_theta(0); act = Actor(th); P = PA.unpack(th)
    spec, pf, noise, alpha = CM.train_spec(np.random.default_rng(5), n=N_WF); s = RS.rsv_sim(spec, pf, noise, alpha); s.reset()
    for _ in range(300): RS.apply(s, PA.decision(s, P))
    X, J, _ = PA.pairs(s); ln = PA.logits(P, X, J)
    lt = act(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(J, dtype=torch.float32)).detach().numpy()
    seg = torch.zeros(len(X), dtype=torch.long); lp, ent = seg_logp(torch, torch.as_tensor(ln / 0.5, dtype=torch.float32), seg, 1, torch.tensor([3]))
    pn = softmax(ln / 0.5); out["torch_vs_numpy_logit_maxdiff"] = float(np.abs(lt - ln).max())
    out["seglogp_diff"] = float(abs(float(lp[0]) - np.log(pn[3]))); out["segent_diff"] = float(abs(float(ent[0]) + (pn * np.log(pn)).sum()))
    out["theta_roundtrip"] = float(np.abs(act.theta() - th).max()); print(out, flush=True)
    seeds = [101, 202, 303, 404]; rows = []
    with mp.get_context("fork").Pool(10) as pool:
        gr = pool.map(rollout, [(th, 1.0, s_, 0, "greedy") for s_ in seeds]); ref = pool.map(rollout, [(th, 1.0, s_, 0, "ref") for s_ in seeds])
        for tau in (1.0, 0.5, 0.25, 0.1):
            T = pool.map(rollout, [(th, tau, s_, 7, "ppo") for s_ in seeds])
            rets = []
            for t in T:
                rets.append(gae(t["r"], np.zeros(len(t["r"]), np.float32)))   # value 0 -> lambda-return = discounted-ish return target
            R = np.concatenate(rets)
            rows.append(dict(tau=tau, sampled_cost=float(np.mean([t["stat"]["primary"] for t in T])), greedy_cost=float(np.mean([g["stat"]["primary"] for g in gr])),
                             rpj_cost=float(np.mean([r["ref"] for r in ref])), entropy=float(np.mean([t["stat"]["entropy"] for t in T])),
                             decisions=float(np.mean([t["stat"]["steps"] for t in T])), rows_per_dec=float(np.mean([t["stat"]["rows"] / t["stat"]["steps"] for t in T])),
                             tele_max=float(max(abs(t["stat"]["tele"]) for t in T)), greedy_tele_max=float(max(abs(g["stat"]["tele"]) for g in gr)),
                             r_mean=float(np.mean(np.concatenate([t["r"] for t in T]))), r_min=float(np.min(np.concatenate([t["r"] for t in T]))),
                             target_mean=float(R.mean()), target_absmax=float(np.abs(R).max()), huber_linear_frac_at_v0=float(np.mean(np.abs(VS * R) > 1.0))))
            print(rows[-1], flush=True)
    out["tau_scan"] = rows; (HERE / "preflight_ppo.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", type=int, nargs="?", default=0)
    ap.add_argument("iters", type=int, nargs="?", default=120); ap.add_argument("tau", type=float, nargs="?", default=0.5)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--burn", type=int, default=4); a = ap.parse_args()
    if a.cmd == "preflight": preflight()
    else: train(a.seed, a.iters, a.tau, a.workers, a.burn)
