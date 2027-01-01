"""Development-pool mechanism diagnostics for the v5 paper. NO sealed stream is read, nothing is retrained,
no locked source file is modified: the simulator is extended by subclassing ReservePoolSim inside this script.

Pool: val40 (development/validation pool, 16 machines, 6 cells x 3 streams = 18 streams; seeds 18000 + 100 c + d).

Probe 1 - reservation / prefetch switches under ONE fixed rule, RPJ(kappa 0.7, lam 4.0) (the dev-selected 16-machine
parameters), same streams, arrivals and runtime noise:
  idle_only           candidates = idle machines only (no busy-machine reservation)
  reserve_noprefetch  depth-1 reservation allowed, but the reserved task's input transfers start only when the running
                      task of the machine ends (no overlap)
  reserve_prefetch    full depth-1 reservation with transfers starting at the decision (= ReservePoolSim)
Recorded: mean primary SLA cost; mean ready wait (task start - time it entered the ready pool, in units of the mean
unit-work task time t_bar); share of input-transfer time that overlaps the machine's running task; reservation rate.

Probe 2 - cross-workflow eviction-induced cold starts, RPJ(0.7, 4.0) vs WARES seeds 0-4 (generation 225) on the same
streams: a cold start of image g on machine k by workflow i is "cross-workflow eviction-induced" if g was earlier in
k's warm pool and its last eviction from k was caused by a task of another workflow j != i.

  PYTHONPATH=results/tcc_v5_probe/pool_es_rsv python results/tcc_v5/paper_prep/mech_dev_probe.py
  -> results/tcc_v5/paper_prep/mech_dev_probe.json"""
from __future__ import annotations

import heapq, json, sys, time, multiprocessing as mp
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
for p in ("results/tcc_v5_probe/pool_es_rsv", "results/tcc_v5_probe/pool_es_rsv/ablations", "results/tcc_v5_probe/pool_es",
          "results/tcc_v5_probe/readypool", "results/tcc_v5_probe/route1", ""):
    if str(ROOT / p) not in sys.path: sys.path.insert(0, str(ROOT / p))
import common_rsv as CR, reserve_pool_sim as RS, rsv_baselines as RB, policy_abl as PA   # noqa: E402
from eval_sealed_c2_v4 import metrics                                                     # noqa: E402

SUITE = "val40"
TH_A1 = {s: ROOT / f"results/tcc_v5_probe/pool_es_rsv/ablations/es/theta_noprior_seed{s}_gen225.npy" for s in range(5)}
RPJ_K, RPJ_L = 0.7, 4.0


class DiagSim(RS.ReservePoolSim):
    """ReservePoolSim + event bookkeeping; mode in {idle_only, reserve_noprefetch, reserve_prefetch}."""
    mode = "reserve_prefetch"

    def reset(self):
        self.rwaits = []; self.tr_total = 0.0; self.tr_overlap = 0.0
        self.last_evictor = {}; self.cold_cross = 0; self.cold_self = 0; self.cold_first = 0
        super().reset()

    def cand_mask(self):
        return self.idle() if self.mode == "idle_only" else super().cand_mask()

    # ---- eviction bookkeeping: called around every LRU update
    def _cache_update(self, k, i, before):
        after = self.cache[k]; g_new = after[-1]
        for g in before:
            if g not in after: self.last_evictor[(k, g)] = i
        if g_new not in before:                                     # cold start of g_new on k by workflow i
            j = self.last_evictor.get((k, g_new))
            if j is None: self.cold_first += 1
            elif j != i: self.cold_cross += 1
            else: self.cold_self += 1

    def _data_ready(self, i, t, k, t0):
        """Earliest arrival of all inputs of (i, t) on k when every transfer starts no earlier than t0 (true links)."""
        now = self.now; self.now = t0
        try:
            s, _, _, _, _ = self._place2(i, t, np.full(self.pf.m, t0), self.link_true, True)
        finally:
            self.now = now
        return float(s[k])

    def dispatch(self, p, k):
        ready, i, t = self.pool[p]; before = list(self.cache[k])
        d = self._data_ready(i, t, k, self.now); self.tr_total += max(0.0, d - self.now)
        super().dispatch(p, k); self._cache_update(k, i, before); self.rwaits.append(self.sta[i][t] - ready)

    def _promote(self, k):
        i = self.reserved[k][0]; before = list(self.cache[k])
        super()._promote(k); self._cache_update(k, i, before)

    def reserve(self, p, k):
        ready, i, t = self.pool[p]; end = float(self.busy_until[k])
        if self.mode == "reserve_prefetch":
            d = self._data_ready(i, t, k, self.now)
            self.tr_total += max(0.0, d - self.now); self.tr_overlap += max(0.0, min(d, end) - self.now)
            super().reserve(p, k)
        else:                                                       # transfers start when the running task ends
            d = self._data_ready(i, t, k, end); self.tr_total += max(0.0, d - end)
            self._reserve_late(p, k, end)
        self.rwaits.append(self.sta[i][t] - ready)

    def _reserve_late(self, p, k, end):
        """ReservePoolSim.reserve with the transfer origin moved from now to the end of k's running task."""
        assert not self.idle()[k] and self.reserved[k] is None
        _, i, t = self.pool.pop(p); pf = self.pf
        g = int(self.img_task[i][t]); was_miss = g not in self.cache[k]; extra = float(self.tcold[k]) if was_miss else 0.0
        now = self.now; ev_end = max(self.est_free[k], now)
        self.now = ev_end; fv = np.full(pf.m, ev_end)
        s_v, f_v, L_v, _, _ = self._place2(i, t, fv, self.link_est, False)
        self.now = end; ft = np.full(pf.m, end)
        s, f, L, wan_b, lan_b = self._place2(i, t, ft, self.link_true, True)
        self.now = now
        s_k = max(s[k], end); f_k = s_k + (f[k] - s[k]) + extra
        self.asg[i][t] = k; self.sta[i][t], self.fin[i][t] = s_k, f_k
        self.busy_until[k] = f_k; self.est_free[k] = max(s_v[k], fv[k]) + self.spec.workflows[i].work[t] / pf.speed[k] + extra
        self.link_true = L[k].copy(); self.link_est = L_v[k].copy(); self.used[k] = True
        dur = f_k - s_k
        e = pf.p_busy[k] * dur + wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.e_busy_minus_idle += (pf.p_busy[k] - pf.p_idle[k]) * dur
        self.e_trans += wan_b[k] * pf.wan_energy_per_byte + lan_b[k] * pf.lan_energy_per_byte
        self.R_end[i] = max(self.R_end[i], f_k); self.R_est[i] = max(self.R_est[i], self.est_free[k]); self.E[i] += e
        self.dispatched[i] += 1; self.n_left -= 1
        self.reserved[k] = (i, t, g, was_miss); self.n_rsv += 1
        heapq.heappush(self.ev, (f_k, 1, i, t, k))
        self._to_decision()


def job(a):
    c, d, method = a
    spec, pf, noise, alpha = CR.make_spec(SUITE, c, d)
    s = DiagSim(spec, pf, noise); s.alpha = alpha
    if method.startswith("rpj:"):
        s.mode = method[4:]; pol = RB.rpj(RPJ_K, RPJ_L); s.reset()
        while not s.done: RS.apply(s, pol(s))
    else:                                                           # wares_s{seed}, full reservation + prefetch
        PA.configure("noprior"); PA.run_policy(s, np.load(TH_A1[int(method.split("_s")[1])]))
    m = metrics(s, s.objectives()); tbar = float(np.mean(1.0 / pf.speed)); bad = CR.valid(s)
    n_cold = s.cold_first + s.cold_cross + s.cold_self
    return dict(cell=c, d=d, method=method, primary=m["primary"], viol=m["viol"], E_rel=m["E_rel"], cold_rate=s.cold_rate(),
                wait=float(np.mean(s.rwaits)) / tbar, tr_total=s.tr_total / tbar, tr_overlap=s.tr_overlap / tbar,
                rsv_rate=s.rsv_rate(), n_cold=n_cold, cold_cross=s.cold_cross, cold_self=s.cold_self, cold_first=s.cold_first,
                invalid=int(sum(bad.values())), cache_mismatch=s.cache_mismatch)


if __name__ == "__main__":
    t0 = time.time(); J = CR.suite_jobs(SUITE)
    assert len(J) == 18 and all(j[0] == SUITE for j in J)
    methods = ["rpj:idle_only", "rpj:reserve_noprefetch", "rpj:reserve_prefetch"] + [f"wares_s{s}" for s in TH_A1]
    with mp.get_context("fork").Pool(10) as pool:
        R = pool.map(job, [(c, d, me) for _, c, d in J for me in methods], chunksize=1)
    out = dict(note=__doc__, suite=SUITE, n_streams=len(J), rpj=dict(kappa=RPJ_K, lam=RPJ_L), runs=R, summary={})
    for me in methods:
        X = [r for r in R if r["method"] == me]
        out["summary"][me] = dict(primary=float(np.mean([r["primary"] for r in X])), viol=float(np.mean([r["viol"] for r in X])),
                                  cold_rate=float(np.mean([r["cold_rate"] for r in X])), wait=float(np.mean([r["wait"] for r in X])),
                                  overlap_share=float(sum(r["tr_overlap"] for r in X) / max(sum(r["tr_total"] for r in X), 1e-12)),
                                  rsv_rate=float(np.mean([r["rsv_rate"] for r in X])),
                                  cross_share=float(sum(r["cold_cross"] for r in X) / max(sum(r["n_cold"] for r in X), 1)),
                                  self_share=float(sum(r["cold_self"] for r in X) / max(sum(r["n_cold"] for r in X), 1)),
                                  cold_cross_per_stream=float(np.mean([r["cold_cross"] for r in X])),
                                  n_cold_per_stream=float(np.mean([r["n_cold"] for r in X])))
    W = [r for r in R if r["method"].startswith("wares_s")]
    out["summary"]["wares_mean"] = {k: float(np.mean([out["summary"][f"wares_s{s}"][k] for s in TH_A1])) for k in out["summary"]["wares_s0"]}
    out["validity"] = dict(runs=len(R), invalid=int(sum(r["invalid"] for r in R)), cache_mismatch=int(sum(r["cache_mismatch"] for r in R)))
    out["runtime_s"] = time.time() - t0
    (HERE / "mech_dev_probe.json").write_text(json.dumps(out, indent=1))
    for k, v in out["summary"].items(): print(k, {a: round(b, 4) for a, b in v.items()})
    print("validity", out["validity"], f"{out['runtime_s']:.0f}s")
