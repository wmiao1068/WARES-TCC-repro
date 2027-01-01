"""ReservePool-ES, two-phase schedule. Same ES as es_train_rsv.py (CRN antithetic, 4 streams x 16 pairs,
centered ranks, L2 0.005, sigma 0.03), imports its run_one / val_job / Adam / centered_ranks unchanged.
  phase 1 (generations 0 .. P1-1): Adam, constant LR 0.015 (= es_train_rsv.py);
  phase 2 (generations P1 .. GENS-1): fresh Adam, LR 0.008 cosine-annealed to 0.0008 over the phase
    (es_train_rsv.py saved no Adam state, so the continuation of seed 0 restarts Adam at the smaller LR).
--resume THETA.npy starts phase 2 directly from a saved generation-P1 theta (seed 0 continuation); the training-stream
rng of phase 2 is then default_rng([92_000 + seed, P1]) (fresh streams, not a replay of phase 1).
A full run (seeds 1, 2) uses the same phase-2 rng at the switch, so a resumed and a full run follow the same recipe.
rho_hat mode from env RSV_RHO (ref | causal), recorded in the log. Dev check + checkpoint every 15 generations
(6 dev_mix streams); checkpoints es/theta_seed{S}{TAG}_gen{g}.npy, log es/es_seed{S}{TAG}.log.json.
  RSV_RHO=causal PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python .../es_train_rsv2.py SEED GENS [--resume PATH] [--tag T] [--stop S]
--stop S ends the run after generation S-1 while the cosine schedule stays planned over GENS (so seed k with
"300 --stop 225" follows exactly the recipe of seed 0's generation-225 checkpoint)."""
import argparse, json, time, multiprocessing as mp
import numpy as np
import common_rsv as CM, policy_rsv as PO
from es_train_rsv import run_one, val_job, Adam, centered_ranks, OUT, N_STREAMS, N_PAIRS, N_WF, SIGMA, LR, L2, VAL_EVERY, VAL_JOBS

P1, LR2, LR2_MIN = 150, 0.008, 0.0008

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("gens", type=int)
    ap.add_argument("--resume"); ap.add_argument("--tag", default=""); ap.add_argument("--stop", type=int); a = ap.parse_args(); seed, G = a.seed, a.gens
    name = f"seed{seed}{a.tag}"; logp = OUT / f"es_{name}.log.json"
    if a.resume:
        theta = np.load(a.resume); g0 = P1; rng = np.random.default_rng([92_000 + seed, P1]); opt = Adam(PO.NPAR, LR2)
    else:
        theta = PO.init_theta(seed); g0 = 0; rng = np.random.default_rng(92_000 + seed); opt = Adam(PO.NPAR, LR)
    stop = a.stop or G; log = [dict(gen=-1, rho_mode=CM.RHO_MODE, resume=a.resume, gens=G, stop=stop, P1=P1)]; t0 = time.monotonic()
    with mp.get_context("fork").Pool(10) as pool:
        vpj = pool.map(val_job, [(None, j) for j in VAL_JOBS]); v0 = pool.map(val_job, [(theta, j) for j in VAL_JOBS])
        log[0].update(val_cost=float(np.mean([r[0] for r in v0])), val_pj=float(np.mean([r[0] for r in vpj])),
                      val_rsv=float(np.mean([r[1] for r in v0]))); print(json.dumps(log[0]), flush=True)
        for gen in range(g0, stop):
            if gen == P1 and not a.resume:
                opt = Adam(PO.NPAR, LR2); rng = np.random.default_rng([92_000 + seed, P1])
            if gen >= P1:
                opt.lr = LR2_MIN + 0.5 * (LR2 - LR2_MIN) * (1 + np.cos(np.pi * (gen - P1) / max(G - P1, 1)))
            specs = [CM.train_spec(rng, n=N_WF) for _ in range(N_STREAMS)]
            eps = rng.standard_normal((N_PAIRS, PO.NPAR))
            pop = [theta + SIGMA * e for e in eps] + [theta - SIGMA * e for e in eps]
            jobs = [(th, sp, "es") for th in pop for sp in specs] + [(theta, sp, "es") for sp in specs] + [(None, sp, "pj") for sp in specs]
            R = pool.map(run_one, jobs, chunksize=1)
            C_ = np.array([r[0] for r in R[: len(pop) * N_STREAMS]]).reshape(len(pop), N_STREAMS)
            cen = R[len(pop) * N_STREAMS: len(pop) * N_STREAMS + N_STREAMS]; pj = R[-N_STREAMS:]
            u = centered_ranks(-C_.mean(1))
            g = ((u[:N_PAIRS] - u[N_PAIRS:])[:, None] * eps).sum(0) / (2 * N_PAIRS * SIGMA) - L2 * theta
            theta = theta + opt.step(g)
            rec = dict(gen=gen, lr=float(opt.lr), centre_cost=float(np.mean([r[0] for r in cen])), pj_cost=float(np.mean([r[0] for r in pj])),
                       centre_rel_pj=float(np.mean([r[0] for r in cen]) / np.mean([r[0] for r in pj]) - 1),
                       pop_mean=float(C_.mean()), centre_rsv=float(np.mean([r[1] for r in cen])),
                       grad_norm=float(np.linalg.norm(g)), theta_norm=float(np.linalg.norm(theta)), sec=time.monotonic() - t0)
            if (gen + 1) % VAL_EVERY == 0:
                v = pool.map(val_job, [(theta, j) for j in VAL_JOBS])
                rec.update(val_cost=float(np.mean([r[0] for r in v])), val_pj=log[0]["val_pj"], val_rsv=float(np.mean([r[1] for r in v])))
                np.save(OUT / f"theta_{name}_gen{gen + 1}.npy", theta)
            log.append(rec); logp.write_text(json.dumps(log, indent=1))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    np.save(OUT / f"theta_{name}_final.npy", theta); print("done", f"{time.monotonic() - t0:.0f}s", flush=True)
