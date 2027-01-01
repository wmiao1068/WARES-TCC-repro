"""CRN antithetic OpenAI-ES for the Pool-ES policy (2026-11-27). Fitness = -mean C2 primary cost over the generation's
streams (undiscounted, true objective). Each generation: N_STREAMS fresh 16-machine training streams (training split,
N_WF workflows, recalibrated bursty + cold start), N_PAIRS antithetic perturbations theta +- sigma eps; all 2 N_PAIRS
individuals run on the same streams / noise (common random numbers). Centered-rank fitness shaping, Adam ascent with L2.
Logged per generation: centre-theta cost and Pool-Joint (kappa 0.5) cost on the same streams, population spread,
WAIT rate; every VAL_EVERY generations the centre is evaluated on 6 dev_mix streams (development pool).
  PYTHONPATH=results/tcc_v5_probe/pool_es python results/tcc_v5_probe/pool_es/es_train.py SEED"""
import json, sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
import common as CM, policy as PO, pool_baselines as PB
from eval_sealed_c2_v4 import metrics

OUT = Path(__file__).resolve().parent / "es"; OUT.mkdir(exist_ok=True)
GENS, N_STREAMS, N_PAIRS, N_WF = 80, 4, 16, 20
SIGMA, LR, L2 = 0.03, 0.015, 0.005
VAL_EVERY = 10; VAL_JOBS = [("dev_mix", c, 0) for c in range(6)]


def run_one(args):
    theta, spec_args, kind = args
    spec, pf, noise, alpha = spec_args
    s = CM.pool_sim(spec, pf, noise, alpha)
    if kind == "pj":
        pol = PB.make_policy("pool_joint", 0.5); s.reset()
        while not s.done: PB.apply(s, pol(s))
        nw = 0; dec = 1
    else:
        dec, nw = PO.run_policy(s, theta, return_stats=True)
    m = metrics(s, s.objectives())
    return m["primary"], nw / max(dec, 1), m["viol"], s.cold_rate()


def val_job(args):
    theta, (su, c, d) = args
    return run_one((theta, CM.make_spec(su, c, d), "es" if theta is not None else "pj"))


class Adam:
    def __init__(self, n, lr, b1=0.9, b2=0.999):
        self.m = np.zeros(n); self.v = np.zeros(n); self.t = 0; self.lr, self.b1, self.b2 = lr, b1, b2

    def step(self, g):
        self.t += 1; self.m = self.b1 * self.m + (1 - self.b1) * g; self.v = self.b2 * self.v + (1 - self.b2) * g * g
        return self.lr * (self.m / (1 - self.b1 ** self.t)) / (np.sqrt(self.v / (1 - self.b2 ** self.t)) + 1e-8)


def centered_ranks(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1) - 0.5


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = np.random.default_rng(91_000 + seed); theta = PO.init_theta(seed); opt = Adam(PO.NPAR, LR); log = []; t0 = time.monotonic()
    with mp.get_context("fork").Pool(10) as pool:
        vpj = pool.map(val_job, [(None, j) for j in VAL_JOBS]); v0 = pool.map(val_job, [(theta, j) for j in VAL_JOBS])
        log.append(dict(gen=-1, val_cost=float(np.mean([r[0] for r in v0])), val_pj=float(np.mean([r[0] for r in vpj])),
                        val_wait=float(np.mean([r[1] for r in v0])))); print(json.dumps(log[-1]), flush=True)
        for gen in range(GENS):
            specs = [CM.train_spec(rng, n=N_WF) for _ in range(N_STREAMS)]
            eps = rng.standard_normal((N_PAIRS, PO.NPAR))
            pop = [theta + SIGMA * e for e in eps] + [theta - SIGMA * e for e in eps]
            jobs = [(th, sp, "es") for th in pop for sp in specs] + [(theta, sp, "es") for sp in specs] + [(None, sp, "pj") for sp in specs]
            R = pool.map(run_one, jobs, chunksize=1)
            C_ = np.array([r[0] for r in R[: len(pop) * N_STREAMS]]).reshape(len(pop), N_STREAMS)
            cen = R[len(pop) * N_STREAMS: len(pop) * N_STREAMS + N_STREAMS]; pj = R[-N_STREAMS:]
            fit = -C_.mean(1); u = centered_ranks(fit)
            g = ((u[:N_PAIRS] - u[N_PAIRS:])[:, None] * eps).sum(0) / (2 * N_PAIRS * SIGMA) - L2 * theta
            theta = theta + opt.step(g)
            rec = dict(gen=gen, centre_cost=float(np.mean([r[0] for r in cen])), pj_cost=float(np.mean([r[0] for r in pj])),
                       centre_rel_pj=float(np.mean([r[0] for r in cen]) / np.mean([r[0] for r in pj]) - 1),
                       pop_mean=float(C_.mean()), pop_best=float(C_.mean(1).min()), pop_worst=float(C_.mean(1).max()),
                       centre_wait=float(np.mean([r[1] for r in cen])), pop_wait=float(np.mean([r[1] for r in R[: len(pop) * N_STREAMS]])),
                       grad_norm=float(np.linalg.norm(g)), theta_norm=float(np.linalg.norm(theta)), wait_bias=float(PO.unpack(theta)["c2"]),
                       sec=time.monotonic() - t0)
            if (gen + 1) % VAL_EVERY == 0:
                v = pool.map(val_job, [(theta, j) for j in VAL_JOBS])
                rec.update(val_cost=float(np.mean([r[0] for r in v])), val_pj=log[0]["val_pj"], val_wait=float(np.mean([r[1] for r in v])))
                np.save(OUT / f"theta_seed{seed}_gen{gen + 1}.npy", theta)
            log.append(rec); (OUT / f"es_seed{seed}.log.json").write_text(json.dumps(log, indent=1))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    np.save(OUT / f"theta_seed{seed}_final.npy", theta)
    print("done", f"{time.monotonic() - t0:.0f}s", flush=True)
