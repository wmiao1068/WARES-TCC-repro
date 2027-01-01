"""Route 1 heuristic baselines on the cold-start + bursty simulator (run from the repo root):
  HEFT; Slack-Greedy c_q3 kappa {0.3, 0.5, 0.7}; Evict-Slack-Greedy c_q3 kappa {0.3, 0.5, 0.7} x lam_evict {0.25, 0.5, 1}.
Evict penalty: on a machine where the current task misses, the pool is full and the LRU victim image is still needed by
an uncommitted task of an arrived active workflow (and is not the current image), finish += lam T_cold(m) and
dE += lam p_busy(m) T_cold(m) inside the Slack score.
  PYTHONPATH=results/tcc_v5_probe/route1 python results/tcc_v5_probe/route1/r1_baselines.py [suites]
  -> results/tcc_v5_probe/route1/baselines_raw.json, baselines_summary.json"""
import json, sys
import multiprocessing as mp
from pathlib import Path
import numpy as np
import cloud_stream_v5 as C
from stream_baselines_v4 import heft
from eval_sealed_c2_v4 import metrics

OUT = Path("results/tcc_v5_probe/route1")


def needed_images(sim):
    i, t = sim.cur; n = np.array([wf.n for wf in sim.spec.workflows])
    act = np.nonzero((sim.spec.arrivals <= sim.now + 1e-12) & (sim.committed < n))[0]; need = set()
    for j in act:
        un = sim.asg[j] < 0
        if j == i: un = un.copy(); un[t] = False
        need.update(int(x) for x in np.unique(sim.img_task[j][un]))
    return need


def slack_cold(kappa, cq=3.0, lam=0.0):
    def ch(sim):
        c = sim.candidates(); i, t = sim.cur; inf = sim.info[i]; lb = inf["lb"]; w = sim.spec.w1[i]
        rem = max((inf["rank"][s] for s, _ in inf["succs"][t]), default=0.0)
        f, dE = c[:, 1].copy(), c[:, 3].copy()
        if lam > 0:
            miss = sim.miss(i); need = needed_images(sim); g = sim.cur_img()
            for k in np.nonzero(miss)[0]:
                ca = sim.cache[k]
                if len(ca) >= sim.kcap[k] and ca[0] in need and ca[0] != g:
                    f[k] += lam * sim.tcold[k]; dE[k] += lam * sim.pf.p_busy[k] * sim.tcold[k]
        D = sim.spec.arrivals[i] + kappa * sim.alpha[i] * lb[0]
        T = np.maximum(0.0, f + cq * rem - D)
        s = w * (T / lb[0] + (T > 1e-9)) + (1 - w) * dE / lb[1]
        return int(np.lexsort((np.arange(len(s)), c[:, 1], s))[0])
    return ch


KAPPAS = (0.3, 0.5, 0.7); LAMS = (0.25, 0.5, 1.0)
METHODS = ["heft"] + [f"slack_k{k}" for k in KAPPAS] + [f"evict_k{k}_l{l}" for k in KAPPAS for l in LAMS]


def chooser(me):
    if me == "heft": return heft
    if me.startswith("slack_k"): return slack_cold(float(me[7:]))
    k, l = me[7:].split("_l"); return slack_cold(float(k), lam=float(l))


def job(a):
    su, c, d, me = a
    sim = C.make_sim(su, c, d); ch = chooser(me); sim.reset()
    while not sim.done: sim.step(ch(sim))
    m = metrics(sim, sim.objectives())
    rl = np.array([(sim.R_end[i] - sim.spec.arrivals[i]) / sim.info[i]["lb"][0] for i in range(sim.W)])   # R / LB_R by arrival order
    rlb_q = [float(np.mean(q)) for q in np.array_split(rl, 5)]
    return dict(suite=su, cell=c, d=d, method=me, primary=m["primary"], viol=m["viol"], E_rel=m["E_rel"], cold_rate=sim.cold_rate(),
                rlb_q=rlb_q,
                cold_time_share=sim.t_cold_total / max(float(np.nansum([np.nansum(sim.fin[i] - sim.sta[i]) for i in range(sim.W)])), 1e-12))


def summarise(R, suites):
    out = {}
    for su in suites:
        rs = [r for r in R if r["suite"] == su]; meths = sorted({r["method"] for r in rs})
        out[su] = {me: {k: float(np.mean([r[k] for r in rs if r["method"] == me])) for k in ("primary", "viol", "E_rel", "cold_rate", "cold_time_share")}
                   for me in meths}
        for me in meths: out[su][me]["rlb_q"] = np.mean([r["rlb_q"] for r in rs if r["method"] == me], 0).round(2).tolist()
    return out


if __name__ == "__main__":
    suites = sys.argv[1].split(",") if len(sys.argv) > 1 else ["dev40", "val40", "valm32"]
    jobs = [j + (me,) for su in suites for j in C.suite_jobs(su) for me in METHODS]
    with mp.get_context("fork").Pool(10) as p:
        R = p.map(job, jobs, chunksize=2)
    (OUT / "baselines_raw.json").write_text(json.dumps(R, indent=0))
    S_ = summarise(R, suites); (OUT / "baselines_summary.json").write_text(json.dumps(S_, indent=1))
    for su in suites:
        print(su)
        for me, v in sorted(S_[su].items(), key=lambda x: x[1]["primary"]):
            print(f"  {me:18s} cost {v['primary']:.3f} viol {v['viol']:.3f} cold {v['cold_rate']:.3f} cold_t {v['cold_time_share']:.3f} E_rel {v['E_rel']:.2f} R/LB_R by quintile {v['rlb_q']}")
