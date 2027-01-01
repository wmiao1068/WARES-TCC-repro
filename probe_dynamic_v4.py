"""Support module of the WARES simulator."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from stream_baselines_v4 import heft, green, greedy, run, _own_cost, MoheftChooser, plan_workflow
ALPHAS = (10.0, 16.0, 24.0)
def sla_cost(R, E, lb, w1, alpha, beta=1.0):
    D = alpha * lb[0]
    tard = max(0.0, R - D)
    return w1 * (tard / lb[0] + beta * float(R > D + 1e-09)) + (1 - w1) * E / lb[1]
class SlaMoheft(MoheftChooser):

    def _plan(self, sim, i):
        c0 = time.perf_counter()
        plans, P = plan_workflow(sim, i, self.beam)
        lb = sim.info[i]['lb']
        k = int(np.argmin([sla_cost(p[0], p[1], lb, sim.spec.w1[i], sim.alpha[i]) for p in P]))
        asg, fin = plans[k]
        self.plans[i] = (asg, fin, float(P[k, 0]))
        self.plan_seconds += time.perf_counter() - c0
        self.calls += 1
