"""Support module of the WARES simulator."""
from __future__ import annotations
import zlib
import numpy as np
from cloud_env_v3 import CloudEnvV3
THETA = 1.5
_STATIC: dict = {}
def _static(wf, pf, seed_salt=0):
    key = (wf.name, pf.m, len(wf.edges), seed_salt)
    if key in _STATIC:
        return _STATIC[key]
    env = CloudEnvV3(wf, pf)
    n = wf.n
    succs, preds = (env.succs, env.preds)
    et_f = wf.work / pf.speed.max()
    et_avg = wf.work * float(np.mean(1.0 / pf.speed))
    tt = {(u, v): env._avg_transfer(b) for u, v, b in wf.edges}
    topo = env._topo()
    rng = np.random.default_rng(zlib.crc32(wf.name.encode()) + seed_salt)
    mr = np.zeros(n)
    for t in reversed(topo):
        best = 0.0
        for s, _ in succs[t]:
            tau = et_f[t] / max(tt[t, s], 1e-12)
            gamma = 0.0 if 1.0 - THETA ** (-tau) < rng.random() else 1.0
            best = max(best, mr[s] + gamma * tt[t, s])
        mr[t] = et_f[t] + best
    cpl_u = np.zeros(n)
    cpl_d = np.zeros(n)
    for t in reversed(topo):
        cpl_u[t] = et_avg[t] + max([tt[t, s] + cpl_u[s] for s, _ in succs[t]], default=0.0)
    for t in topo:
        cpl_d[t] = max([tt[p, t] + cpl_d[p] + et_avg[p] for p, _ in preds[t]], default=0.0)
    cpl = cpl_u + cpl_d
    cf = np.isclose(cpl, cpl.max(), rtol=1e-09, atol=1e-12)
    entries = [t for t in range(n) if not preds[t]]
    mr_e = float(max((mr[t] for t in entries)))
    ine = np.array([len(preds[t]) for t in range(n)], float)
    sum_ie = max(float(ine.sum()), 1.0)
    std = float(ine.std())
    daf = float(ine.max()) / max(std, 0.001)
    lft_off = np.zeros(n)
    for t in reversed(topo):
        if succs[t]:
            lft_off[t] = max((lft_off[s] + et_f[s] + tt[t, s] for s, _ in succs[t]))
    cp = sorted(np.flatnonzero(cf), key=lambda t: (cpl_d[t], t))
    cum = {}
    acc = 0.0
    for a, b in zip([None] + cp[:-1], cp):
        if a is not None and (a, b) in tt:
            acc += tt[a, b]
        cum[b] = acc
    dit = np.array([cum.get(t, 0.0) / mr_e for t in range(n)])
    out = dict(mr=mr, mr_e=mr_e, cf=cf, ine=ine, sum_ie=sum_ie, daf=daf, lft_off=lft_off, dit=dit, et_f=et_f)
    _STATIC[key] = out
    return out
class PACM:

    def __init__(self, cap=True):
        self.cap = cap
        self.subd = {}
        self.cf = {}

    def _arrive(self, sim, i):
        wf = sim.spec.workflows[i]
        st = _static(wf, sim.pf)
        D = float(sim.alpha[i] * sim.info[i]['lb'][0])
        arr = float(sim.spec.arrivals[i])
        mr, mr_e = (st['mr'], st['mr_e'])
        sub_nc = (mr_e - mr + st['et_f'] + st['daf'] * st['ine'] / st['sum_ie']) / mr_e * D
        lft = D - st['lft_off']
        sub_cp = lft - st['dit'] * (mr_e - mr)
        if self.cap:
            sub_nc, sub_cp = (np.minimum(sub_nc, lft), np.minimum(sub_cp, lft))
        self.subd[i] = arr + np.where(st['cf'], sub_cp, sub_nc)
        self.cf[i] = st['cf']

    def __call__(self, sim):
        i, t = sim.cur
        if i not in self.subd:
            self._arrive(sim, i)
        c = sim.candidates()
        fin, dE = (c[:, 1], c[:, 3])
        idx = np.arange(len(fin))
        eft = int(np.lexsort((idx, fin))[0])
        if self.cf[i][t]:
            return eft
        ok = fin <= self.subd[i][t] + 1e-09
        if not ok.any():
            return eft
        cand = np.flatnonzero(ok)
        return int(cand[np.lexsort((cand, fin[cand], dE[cand]))[0]])
