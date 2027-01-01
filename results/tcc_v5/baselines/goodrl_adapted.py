"""GOODRL-adapted: the offline-online DRL paradigm of GOODRL (ICLR 2025) - offline imitation of a strong
heuristic, then online PPO with a decoupled, more frequently updated critic - placed natively on ReservePoolSim with
exactly A1's decision problem: same candidate set (top-8 urgent + up to 8 warm-cache tasks x idle U busy-unreserved
machines), same 22 pairwise features (policy_abl.pairs), same 22-48-48-1 tanh scorer, logit = MLP(x) (no -10 J prior,
as A1); greedy argmax at evaluation (policy_abl noprior decision rule, so it is evaluated by the same runner as A1).
Stage 1, offline BC: teacher = ReservePool-Joint at its dev_mix-selected (kappa 0.7, lam 4) - the strongest heuristic,
the RPJ row of the sealed table. N_BC training streams (CM.train_spec(n=20), rng 41_000 + seed, disjoint from ES / PPO
training rngs); at every teacher decision the 22-feature candidate rows are recorded with the teacher's (task, machine)
when it lies in A1's candidate set (coverage logged; the teacher's top-8 urgency order uses kappa 0.7, A1's 0.5); half
of the decisions are kept at random. Loss: per-step softmax cross-entropy (tau = 1), Adam 1e-3, BC_EPOCHS epochs,
minibatch 256 decisions; the last N_BC_HOLD streams are held out (top-1 agreement, CE) and the epoch of lowest held-out CE
is kept (training streams only). Preflight (baselines/goodrl/preflight_goodrl.json): coverage 0.86, telescoping 7e-15.
Stage 2, online PPO (ablations/ppo_abl.py framework: rollout, S05 potential reward with exact telescoping, GAE 0.99 /
0.95, DeepSets critic over the pair rows + 8 global features, clip 0.2, actor LR cosine 2e-4 -> 1e-5, entropy 0.003 ->
0.0002, 16 streams x 2 trajectories per iteration), actor initialised from BC, sampling temperature TAU = 1 (the BC
temperature, so the sampled policy starts as the imitated one), with the decoupled high-frequency critic:
  * critic warm-up: BURN iterations with the actor frozen (the critic must not start from random on a BC actor);
  * EP_C = 16 critic epochs per iteration vs EP_A = 4 actor epochs (A3: 6 vs 4); critic LR 1e-3.
ITERS online iterations; checkpoints every 10 iterations and the BC actor (iteration 0) are scored on dev_mix (cells 0-5,
stream 0; development pool) and the dev-best one is used (selection on development data only - more favorable to the
baseline than A1's fixed generation 225).
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/baselines/goodrl_adapted.py preflight
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/baselines/goodrl_adapted.py train SEED [--iters 60]
  Overnight run: --iters 120 (= A3 PPO budget, 120 x 32 trajectories).
  -> baselines/goodrl/theta_goodrl_seed{S}_{bc,itK,final,devbest}.npy, goodrl_seed{S}.log.json"""
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tcc_v5_probe/pool_es_rsv/ablations")]
import common_rsv as CM, reserve_pool_sim as RS, rsv_baselines as RB, policy_abl as PA   # noqa: E402
import ppo_abl as PP                                                                      # noqa: E402
from eval_sealed_c2_v4 import metrics                                                     # noqa: E402
OUT = HERE / "goodrl"
TEACHER = (0.7, 4.0); N_BC, N_BC_HOLD, KEEP, BC_EPOCHS, BC_LR, BC_MB = 80, 8, 0.5, 30, 1e-3, 256
TAU, BURN, EP_A, EP_C = 1.0, 6, 4, 16


def bc_collect(args):
    sseed, kseed = args; rng = np.random.default_rng(kseed)
    spec, pf, noise, alpha = CM.train_spec(np.random.default_rng(sseed), n=PP.N_WF); s = RS.rsv_sim(spec, pf, noise, alpha)
    pol = RB.rpj(*TEACHER); s.reset(); X, A, L = [], [], []; n = cov = 0
    while not s.done:
        a = pol(s); keep = rng.random() < KEEP
        if keep:
            Xd, _, meta = PA.pairs(s); n += 1
            try: j = meta.index((a[1], a[2]))
            except ValueError: j = -1
            if j >= 0: cov += 1; X.append(Xd.astype(np.float32)); A.append(j); L.append(len(Xd))
        RS.apply(s, a)
    return dict(X=np.concatenate(X), A=np.array(A), L=np.array(L), n=n, cov=cov, cost=metrics(s, s.objectives())["primary"])


def build():
    torch, _, Critic = PP.build_torch(); import torch.nn as nn

    class Actor(nn.Module):                      # noprior: logit = MLP(x) (policy_abl MODE noprior)
        def __init__(self, theta):
            super().__init__(); P = PA.unpack(np.asarray(theta, np.float64))
            self.p = nn.ParameterDict({k: nn.Parameter(torch.tensor(np.asarray(P[k]), dtype=torch.float32)) for k, _ in PA.SHAPES})

        def forward(self, X, J=None):
            h = torch.tanh(X @ self.p["W1"] + self.p["b1"]); h = torch.tanh(h @ self.p["W2"] + self.p["b2"])
            return h @ self.p["w3"] + self.p["b3"]

        def theta(self):
            return np.concatenate([self.p[k].detach().double().numpy().ravel() for k, _ in PA.SHAPES])
    return torch, Actor, Critic


def bc_fit(torch, actor, D, seed, log):
    tr, ho = D[:-N_BC_HOLD], D[-N_BC_HOLD:]
    cat = lambda S: (torch.as_tensor(np.concatenate([d["X"] for d in S])), np.concatenate([[0], np.cumsum(np.concatenate([d["L"] for d in S]))]),
                     np.concatenate([d["A"] for d in S]))
    X, off, A = cat(tr); Xh, offh, Ah = cat(ho); nd = len(A); opt = torch.optim.Adam(actor.parameters(), lr=BC_LR)

    def logp_chosen(Xs, offs, As, idx):
        rows, seg, L = PP.batch_rows(offs, idx); segt = torch.as_tensor(seg)
        chosen = torch.as_tensor(np.searchsorted(rows, offs[idx] + As[idx]))
        lg = actor(Xs[rows]); lp, _ = PP.seg_logp(torch, lg, segt, len(idx), chosen)
        mx = torch.full((len(idx),), -1e30).scatter_reduce(0, segt, lg.detach(), "amax", include_self=True)
        top1 = (lg.detach()[chosen] >= mx - 1e-6).float()
        return lp, top1

    def evalh():
        with torch.no_grad():
            idx = np.arange(len(Ah)); lp, t1 = logp_chosen(Xh, offh, Ah, idx); return float(-lp.mean()), float(t1.mean())
    l0 = evalh(); best = (l0[0], 0, {k: v.detach().clone() for k, v in actor.state_dict().items()}); log.append(dict(stage="bc", epoch=0, hold_ce=l0[0], hold_top1=l0[1], train_decisions=int(nd), hold_decisions=int(len(Ah))))
    print(json.dumps(log[-1]), flush=True)
    for ep in range(BC_EPOCHS):
        perm = np.random.default_rng([seed, 7, ep]).permutation(nd); tl = 0.0; nb = 0
        for k in range(0, nd, BC_MB):
            idx = np.sort(perm[k:k + BC_MB]); lp, _ = logp_chosen(X, off, A, idx); loss = -lp.mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt.step(); tl += float(loss.detach()); nb += 1
        h = evalh(); log.append(dict(stage="bc", epoch=ep + 1, train_ce=tl / nb, hold_ce=h[0], hold_top1=h[1])); print(json.dumps(log[-1]), flush=True)
        if h[0] < best[0]: best = (h[0], ep + 1, {k: v.detach().clone() for k, v in actor.state_dict().items()})
    actor.load_state_dict(best[2]); log.append(dict(stage="bc_best", epoch=best[1], hold_ce=best[0])); print(json.dumps(log[-1]), flush=True)


def ppo(torch, actor, critic, pool, seed, iters, log, name):
    F = torch.nn.functional; oa = torch.optim.Adam(actor.parameters(), lr=PP.LR_COS[0]); oc = torch.optim.Adam(critic.parameters(), lr=PP.LR_C)
    rng = np.random.default_rng(31_500 + seed); t0 = time.monotonic(); n_ep = 0
    for it in range(iters):
        fr = it / max(iters - 1, 1); ent_c = PP.ENT[0] + (PP.ENT[1] - PP.ENT[0]) * fr; freeze = it < BURN
        for gp in oa.param_groups: gp["lr"] = PP.LR_COS[1] + 0.5 * (PP.LR_COS[0] - PP.LR_COS[1]) * (1 + np.cos(np.pi * fr))
        th = actor.theta(); ss = [int(rng.integers(1 << 30)) for _ in range(PP.N_STREAMS)]
        jobs = [(th, TAU, s_, int(rng.integers(1 << 30)), "ppo") for s_ in ss for _ in range(PP.N_TRAJ)] + [(th, TAU, s_, 0, "ref") for s_ in ss]
        Rr = pool.map(PP.rollout, jobs, chunksize=1); T = Rr[:len(ss) * PP.N_TRAJ]; ref = [x["ref"] for x in Rr[len(ss) * PP.N_TRAJ:]]
        X = torch.as_tensor(np.concatenate([t["X"] for t in T])); Ls = np.concatenate([t["L"] for t in T]); off = np.concatenate([[0], np.cumsum(Ls)]); nd = len(Ls)
        G = torch.as_tensor(np.concatenate([t["g"] for t in T])); A = torch.as_tensor(off[:-1] + np.concatenate([t["a"] for t in T]))
        LP = torch.as_tensor(np.concatenate([t["lp"] for t in T]))
        with torch.no_grad():
            V = []
            for k in range(0, nd, 2048):
                idx = np.arange(k, min(k + 2048, nd)); rows, seg, L = PP.batch_rows(off, idx)
                V.append(critic(X[rows], torch.as_tensor(seg), len(idx), torch.as_tensor(L, dtype=torch.float32), G[idx]).numpy() / PP.VS)
            V = np.concatenate(V)
        ADV, RET, o = [], [], 0
        for t in T:
            n = len(t["r"]); v = V[o:o + n]; adv = PP.gae(t["r"], v); ADV.append(adv); RET.append(adv + v); o += n
        ADV = np.concatenate(ADV); RET = np.concatenate(RET); ADVn = torch.as_tensor((ADV - ADV.mean()) / (ADV.std() + 1e-8)); RETt = torch.as_tensor(RET)
        ev = float(1 - np.var(RET - V) / max(np.var(RET), 1e-12)); kl = cf = en = vl = 0.0; na = nb = 0
        for ep in range(max(EP_A, EP_C)):
            perm = np.random.default_rng([seed, it, ep]).permutation(nd)
            for k in range(0, nd, PP.MB):
                idx = np.sort(perm[k:k + PP.MB]); rows, seg, L = PP.batch_rows(off, idx); segt = torch.as_tensor(seg); ti = torch.as_tensor(idx)
                if ep < EP_C:
                    vp = critic(X[rows], segt, len(idx), torch.as_tensor(L, dtype=torch.float32), G[ti])
                    vloss = F.smooth_l1_loss(vp, PP.VS * RETt[ti]); oc.zero_grad(); vloss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); oc.step(); vl += float(vloss.detach()); nb += 1
                if ep >= EP_A or freeze: continue
                chosen = torch.as_tensor(np.searchsorted(rows, A[ti].numpy()))
                lp, ent = PP.seg_logp(torch, actor(X[rows]) / TAU, segt, len(idx), chosen)
                ratio = torch.exp(lp - LP[ti]); ad = ADVn[ti]
                pl = -torch.min(ratio * ad, torch.clamp(ratio, 1 - PP.CLIP, 1 + PP.CLIP) * ad).mean(); e = ent.mean()
                oa.zero_grad(); (pl - ent_c * e).backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5); oa.step()
                with torch.no_grad():
                    kl += float((LP[ti] - lp).mean()); cf += float(((ratio - 1).abs() > PP.CLIP).float().mean()); en += float(e); na += 1
        n_ep += len(T); st = [t["stat"] for t in T]; na = max(na, 1)
        rec = dict(stage="ppo", iter=it, lr=oa.param_groups[0]["lr"], ent_coef=ent_c, freeze=freeze, decisions=nd, episodes_total=n_ep,
                   train_cost=float(np.mean([s_["primary"] for s_ in st])), train_rel_rpj=float(np.mean([st[j]["primary"] / ref[j // PP.N_TRAJ] - 1 for j in range(len(st))])),
                   train_cold=float(np.mean([s_["cold"] for s_ in st])), entropy_sampled=float(np.mean([s_["entropy"] for s_ in st])),
                   tele_max=float(np.max(np.abs([s_["tele"] for s_ in st]))), ret_mean=float(RET.mean()), expl_var=ev,
                   huber_linear_frac=float(np.mean(np.abs(PP.VS * RET - PP.VS * V) > 1.0)), vloss=vl / max(nb, 1), kl=kl / na, clipfrac=cf / na, entropy=en / na,
                   sec=time.monotonic() - t0)
        if (it + 1) % PP.VAL_EVERY == 0 or it == iters - 1:
            th = actor.theta(); v = pool.map(PP.val_job, [(th, j) for j in PP.VAL_JOBS]); np.save(OUT / f"theta_{name}_it{it + 1}.npy", th)
            rec.update(val_cost=float(np.mean([r["primary"] for r in v])), val_cold=float(np.mean([r["cold"] for r in v])))
        log.append(rec); (OUT / f"{name}.log.json").write_text(json.dumps(log, indent=1))
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)


def train(seed, iters, workers):
    assert CM.RHO_MODE == "ref"; PA.configure("noprior"); torch, Actor, Critic = build(); torch.manual_seed(seed); torch.set_num_threads(4)
    name = f"goodrl_seed{seed}"; log = [dict(teacher=f"rpj_k{TEACHER[0]}_l{TEACHER[1]}", N_BC=N_BC, KEEP=KEEP, BC_EPOCHS=BC_EPOCHS, TAU=TAU, BURN=BURN,
                                               EP_A=EP_A, EP_C=EP_C, iters=iters)]; t0 = time.monotonic()
    actor = Actor(PA.init_theta(seed)); critic = Critic(); r0 = np.random.default_rng(41_000 + seed)
    with mp.get_context("fork").Pool(workers) as pool:
        D = pool.map(bc_collect, [(int(r0.integers(1 << 30)), int(r0.integers(1 << 30))) for _ in range(N_BC)])
        log.append(dict(stage="bc_data", decisions_seen=int(sum(d["n"] for d in D)), coverage=float(sum(d["cov"] for d in D) / sum(d["n"] for d in D)),
                        teacher_train_cost=float(np.mean([d["cost"] for d in D])), sec=time.monotonic() - t0)); print(json.dumps(log[-1]), flush=True)
        bc_fit(torch, actor, D, seed, log); del D
        th = actor.theta(); np.save(OUT / f"theta_{name}_bc.npy", th)
        v = pool.map(PP.val_job, [(th, j) for j in PP.VAL_JOBS])
        log.append(dict(stage="bc_done", val_cost=float(np.mean([r["primary"] for r in v])), val_cold=float(np.mean([r["cold"] for r in v])), sec=time.monotonic() - t0))
        print(json.dumps(log[-1]), flush=True)
        ppo(torch, actor, critic, pool, seed, iters, log, name)
    np.save(OUT / f"theta_{name}_final.npy", actor.theta())
    cands = [(r["val_cost"], f"it{r['iter'] + 1}") for r in log if r.get("stage") == "ppo" and "val_cost" in r]
    cands.append((next(r["val_cost"] for r in log if r.get("stage") == "bc_done"), "bc")); best = min(cands)
    np.save(OUT / f"theta_{name}_devbest.npy", np.load(OUT / f"theta_{name}_{best[1]}.npy"))
    log.append(dict(stage="select", devbest=best[1], dev_cost=best[0], candidates=sorted(cands), sec=time.monotonic() - t0)); (OUT / f"{name}.log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log[-1]), "\ndone", f"{time.monotonic() - t0:.0f}s", flush=True)


def preflight():
    """(1) torch noprior actor == numpy PA.logits (noprior); (2) BC data coverage / size on 4 streams and a 2-epoch BC fit
    on them: does the BC actor's greedy decision rule follow the teacher (top-1) and what does it cost on 2 training
    streams vs the teacher; (3) at TAU: sampled vs greedy cost, entropy, exact telescoping, return scale / Huber zone of
    the BC actor (one PPO-style rollout per stream)."""
    PA.configure("noprior"); torch, Actor, Critic = build(); out = {}
    th = PA.init_theta(0); act = Actor(th); P = PA.unpack(th)
    spec, pf, noise, alpha = CM.train_spec(np.random.default_rng(5), n=PP.N_WF); s = RS.rsv_sim(spec, pf, noise, alpha); s.reset()
    for _ in range(300): RS.apply(s, PA.decision(s, P))
    X, J, _ = PA.pairs(s); out["torch_vs_numpy_logit_maxdiff"] = float(np.abs(act(torch.as_tensor(X, dtype=torch.float32)).detach().numpy() - PA.logits(P, X, J)).max())
    global N_BC_HOLD, BC_EPOCHS
    with mp.get_context("fork").Pool(10) as pool:
        t0 = time.monotonic(); D = pool.map(bc_collect, [(1000 + k, 2000 + k) for k in range(10)]); out["bc_collect_sec_10_streams_parallel"] = time.monotonic() - t0
        out["coverage"] = float(sum(d["cov"] for d in D) / sum(d["n"] for d in D)); out["kept_decisions_per_stream"] = float(np.mean([d["cov"] for d in D]))
        out["rows_per_decision"] = float(np.mean([d["L"].mean() for d in D])); out["MB_per_stream"] = float(np.mean([d["X"].nbytes for d in D]) / 2 ** 20)
        log = []; N_BC_HOLD, BC_EPOCHS = 2, 3; t0 = time.monotonic(); bc_fit(torch, act, D, 0, log); out["bc_fit_sec"] = time.monotonic() - t0; out["bc_log"] = log
        th = act.theta(); seeds = [101, 202, 303, 404]
        gr = pool.map(PP.rollout, [(th, TAU, s_, 0, "greedy") for s_ in seeds]); ref = pool.map(bc_teacher_cost, seeds)
        T = pool.map(PP.rollout, [(th, TAU, s_, 7, "ppo") for s_ in seeds])
    R = np.concatenate([PP.gae(t["r"], np.zeros(len(t["r"]), np.float32)) for t in T])
    out["tau"] = dict(tau=TAU, bc_greedy_cost=float(np.mean([g["stat"]["primary"] for g in gr])), teacher_cost=float(np.mean(ref)),
                      init_sampled_cost=float(np.mean([t["stat"]["primary"] for t in T])), entropy=float(np.mean([t["stat"]["entropy"] for t in T])),
                      tele_max=float(max(abs(t["stat"]["tele"]) for t in T)), target_mean=float(R.mean()), target_absmax=float(np.abs(R).max()),
                      huber_linear_frac_at_v0=float(np.mean(np.abs(PP.VS * R) > 1.0)), rollout_steps=float(np.mean([t["stat"]["steps"] for t in T])))
    print(json.dumps(out, indent=1)); (OUT / "preflight_goodrl.json").write_text(json.dumps(out, indent=1))


def bc_teacher_cost(sseed):
    spec, pf, noise, alpha = CM.train_spec(np.random.default_rng(sseed), n=PP.N_WF); s = RS.rsv_sim(spec, pf, noise, alpha)
    pol = RB.rpj(*TEACHER); s.reset()
    while not s.done: RS.apply(s, pol(s))
    return metrics(s, s.objectives())["primary"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", type=int, nargs="?", default=0)
    ap.add_argument("--iters", type=int, default=60); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    preflight() if a.cmd == "preflight" else train(a.seed, a.iters, a.workers)
