"""Support module of the WARES simulator."""
from __future__ import annotations
import time
import numpy as np
from cloud_stream_v4 import StreamSim
from moheft_nodeonly import _nondominated_indices, _crowding_select
def _nz(x):
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 1e-12 else np.zeros_like(x)
def heft(sim):
    c = sim.candidates()
    return int(np.lexsort((np.arange(len(c)), c[:, 1]))[0])
def green(sim):
    c = sim.candidates()
    return int(np.lexsort((np.arange(len(c)), c[:, 1], c[:, 3]))[0])
def greedy(sim, w1=None, rho=0.01):
    c = sim.candidates()
    i, _ = sim.cur
    w = sim.spec.w1[i] if w1 is None else w1
    dT, dE = (_nz(c[:, 1]), _nz(c[:, 3]))
    s = np.maximum(w * dT, (1 - w) * dE) + rho * (dT + dE)
    return int(np.lexsort((np.arange(len(c)), c[:, 1], s))[0])
def run(sim: StreamSim, chooser):
    sim.reset()
    dec = 0.0
    steps = 0
    while not sim.done:
        c0 = time.perf_counter()
        a = chooser(sim)
        dec += time.perf_counter() - c0
        steps += 1
        sim.step(a)
    return dict(obj=sim.objectives(), sys_energy=sim.system_energy(), decide_seconds=dec, steps=steps, horizon=float(sim.free_true.max()))
def ownset_select(P, w1, rho=0.01):
    lo, hi = (P.min(0), P.max(0))
    Z = (P - lo) / np.maximum(hi - lo, 1e-12)
    return int(np.argmin(np.max(np.array([w1, 1 - w1]) * Z, 1) + rho * Z.sum(1)))
def lb_select(P, lb, w1, rho=0.01):
    Z = (P - lb) / np.maximum(lb, 1e-12)
    return int(np.argmin(np.max(np.array([w1, 1 - w1]) * Z, 1) + rho * Z.sum(1)))
def _prune(points, beam):
    eff = _nondominated_indices(points)
    sel = _crowding_select(points, eff, beam)
    if len(sel) < beam:
        chosen = set(sel)
        rest = [k for k in range(len(points)) if k not in chosen]
        mins, spans = (points.min(0), np.maximum(points.max(0) - points.min(0), 1e-12))
        norm = (points - mins) / spans
        rest.sort(key=lambda k: float(norm[k].sum()))
        sel = list(sel) + rest[:beam - len(sel)]
    return sel
def plan_workflow(sim: StreamSim, i, beam):
    pf, wf, inf = (sim.pf, sim.spec.workflows[i], sim.info[i])
    m = pf.m
    known = np.where(np.isnan(sim.fin[i]) | (sim.fin[i] > sim.now), sim.est_fin[i], sim.fin[i])
    base_fin = np.where(sim.asg[i] >= 0, known, np.nan)
    e0 = sim.E_view[i]
    r0 = float(np.nanmax(np.append(base_fin, sim.spec.arrivals[i])))
    beams = [(sim.asg[i].copy(), base_fin.copy(), sim.free_view.copy(), sim.link_est.copy(), r0, e0)]
    todo = [t for t in inf['order'] if sim.asg[i][t] < 0]
    for t in todo:
        exp = []
        for asg, fin, free, link, r, e in beams:
            s, f, L, wb, lb_ = sim._place(i, t, free, link, lambda j: fin[j], asg=asg)
            dE = pf.p_busy * (wf.work[t] / pf.speed) + wb * pf.wan_energy_per_byte + lb_ * pf.lan_energy_per_byte
            for k in range(m):
                exp.append((asg, fin, free, link, r, e, k, f[k], L[k].copy(), dE[k]))
        pts = np.array([[max(x[4], x[7]) - sim.spec.arrivals[i], x[5] + x[9]] for x in exp])
        keep = _prune(pts, beam)
        nb = []
        for kk in keep:
            asg, fin, free, link, r, e, k, fk, Lk, dEk = exp[kk]
            a2, f2, fr2 = (asg.copy(), fin.copy(), free.copy())
            a2[t] = k
            f2[t] = fk
            fr2[k] = fk
            nb.append((a2, f2, fr2, Lk, max(r, fk), e + dEk))
        beams = nb
    P = np.array([[b[4] - sim.spec.arrivals[i], b[5]] for b in beams])
    nd = _nondominated_indices(P)
    return ([(beams[k][0], beams[k][1]) for k in nd], P[nd])
class MoheftChooser:

    def __init__(self, beam=10, selection='lb', reactive=True, theta=0.05, w1_override=None):
        self.beam, self.selection, self.reactive, self.theta = (beam, selection, reactive, theta)
        self.w1_override = w1_override
        self.plans, self.plan_seconds, self.replans, self.calls = ({}, 0.0, 0, 0)

    def _plan(self, sim, i):
        c0 = time.perf_counter()
        plans, P = plan_workflow(sim, i, self.beam)
        w1 = sim.spec.w1[i] if self.w1_override is None else self.w1_override
        k = lb_select(P, sim.info[i]['lb'], w1) if self.selection == 'lb' else ownset_select(P, w1)
        asg, fin = plans[k]
        self.plans[i] = (asg, fin, float(P[k, 0]))
        self.plan_seconds += time.perf_counter() - c0
        self.calls += 1

    def __call__(self, sim):
        i, t = sim.cur
        if i not in self.plans:
            self._plan(sim, i)
        elif self.reactive:
            asg, fin, R_plan = self.plans[i]
            c = sim.candidates()
            if abs(c[asg[t], 1] - fin[t]) > self.theta * max(R_plan, 1e-12):
                self._plan(sim, i)
                self.replans += 1
        return int(self.plans[i][0][t])
def _own_cost(R, E, lb, w1, rho=0.01):
    z = np.array([(R - lb[0]) / lb[0], (E - lb[1]) / lb[1]])
    return max(w1 * z[0], (1 - w1) * z[1]) + rho * z.sum()
