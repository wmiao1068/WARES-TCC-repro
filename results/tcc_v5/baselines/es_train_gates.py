"""ES training of GATES-adapted: A1's recipe unchanged (ablations/es_train_abl.py: CRN antithetic OpenAI-ES,
4 training streams x 16 pairs per generation, sigma 0.03, L2 0.005, centered ranks; phase 1 Adam LR 0.015 for 150
generations, phase 2 fresh Adam LR 0.008 cosine to 0.0008 planned over 300 - 150, stopped at 225 = A1's budget; same
training-stream rng 92_000 + seed as A1 seed k), only the policy is policy_gates (attention scorer). Reference row per
generation: ReservePool-Joint kappa 0.5 lam 1 (as A1). Training streams only (CM.train_spec); dev_mix validation every
15 generations for monitoring only (gen 225 is used, no selection, as A1).
  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/baselines/es_train_gates.py SEED 300 --stop 225 --workers 10
  -> baselines/gates/theta_gates_seed{S}_gen{g}.npy, es_gates_seed{S}.log.json"""
import argparse, json, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tcc_v5_probe/pool_es_rsv/ablations")]
import common_rsv as CM, reserve_pool_sim as RS, rsv_baselines as RB, policy_gates as PO     # noqa: E402
from es_train_rsv import Adam, centered_ranks, N_STREAMS, N_PAIRS, N_WF, SIGMA, LR, L2, VAL_EVERY, VAL_JOBS   # noqa: E402
from es_train_rsv2 import P1, LR2, LR2_MIN                                                    # noqa: E402
from eval_sealed_c2_v4 import metrics                                                         # noqa: E402
OUT = HERE / "gates"


def run_one(args):
    theta, spec_args, kind = args
    spec, pf, noise, alpha = spec_args; s = RS.rsv_sim(spec, pf, noise, alpha)
    if kind == "pj":
        pol = RB.rpj(0.5, 1.0); s.reset()
        while not s.done: RS.apply(s, pol(s))
        nw = s.n_rsv; dec = s.n_rsv + s.n_disp
    else:
        dec, nw = PO.run_policy(s, theta, return_stats=True)
    m = metrics(s, s.objectives()); return m["primary"], nw / max(dec, 1), m["viol"], s.cold_rate()


def val_job(args):
    theta, (su, c, d) = args
    return run_one((theta, CM.make_spec(su, c, d), "es" if theta is not None else "pj"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("gens", type=int)
    ap.add_argument("--stop", type=int); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    assert CM.RHO_MODE == "ref"; seed, G = a.seed, a.gens; stop = a.stop or G
    name = f"gates_seed{seed}"; logp = OUT / f"es_{name}.log.json"
    theta = PO.init_theta(seed); rng = np.random.default_rng(92_000 + seed); opt = Adam(PO.NPAR, LR)
    log = [dict(gen=-1, policy="gates", npar=PO.NPAR, rho_mode=CM.RHO_MODE, gens=G, stop=stop, P1=P1, workers=a.workers)]; t0 = time.monotonic()
    with mp.get_context("fork").Pool(a.workers) as pool:
        vpj = pool.map(val_job, [(None, j) for j in VAL_JOBS]); v0 = pool.map(val_job, [(theta, j) for j in VAL_JOBS])
        log[0].update(val_cost=float(np.mean([r[0] for r in v0])), val_pj=float(np.mean([r[0] for r in vpj])),
                      val_rsv=float(np.mean([r[1] for r in v0])), val_cold=float(np.mean([r[3] for r in v0]))); print(json.dumps(log[0]), flush=True)
        for gen in range(stop):
            if gen == P1:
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
                       pop_mean=float(C_.mean()), centre_rsv=float(np.mean([r[1] for r in cen])), centre_cold=float(np.mean([r[3] for r in cen])),
                       grad_norm=float(np.linalg.norm(g)), theta_norm=float(np.linalg.norm(theta)), sec=time.monotonic() - t0)
            if (gen + 1) % VAL_EVERY == 0:
                v = pool.map(val_job, [(theta, j) for j in VAL_JOBS])
                rec.update(val_cost=float(np.mean([r[0] for r in v])), val_pj=log[0]["val_pj"], val_rsv=float(np.mean([r[1] for r in v])),
                           val_cold=float(np.mean([r[3] for r in v])))
                np.save(OUT / f"theta_{name}_gen{gen + 1}.npy", theta)
            log.append(rec); logp.write_text(json.dumps(log, indent=1))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    np.save(OUT / f"theta_{name}_final.npy", theta); print("done", f"{time.monotonic() - t0:.0f}s", flush=True)
