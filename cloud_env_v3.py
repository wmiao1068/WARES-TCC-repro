"""Support module of the WARES simulator."""
from __future__ import annotations
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
NS = {'d': 'http://pegasus.isi.edu/schema/DAX'}
EDGE, CLOUD = (0, 1)
from env_nodeonly import TASK_RANK_TIE_ABS_TOLERANCE as TIE_TOL
@dataclass
class Workflow:
    name: str
    family: str
    work: np.ndarray
    edges: list
    ext_bytes: np.ndarray

    @property
    def n(self):
        return len(self.work)
def load_dax(path, family='', name=None) -> Workflow:
    root = ET.parse(path).getroot()
    jobs = root.findall('d:job', NS)
    idx = {j.get('id'): i for i, j in enumerate(jobs)}
    outs, ins = ([], [])
    for j in jobs:
        o, i_ = ({}, {})
        for u in j.findall('d:uses', NS):
            size = float(u.get('size') or 0.0)
            (o if u.get('link') == 'output' else i_ if u.get('link') == 'input' else {})[u.get('file')] = size
        outs.append(o)
        ins.append(i_)
    produced = set().union(*outs) if outs else set()
    edges = []
    for c in root.findall('d:child', NS):
        v = idx[c.get('ref')]
        for p in c.findall('d:parent', NS):
            u = idx[p.get('ref')]
            edges.append((u, v, float(sum((s for f, s in ins[v].items() if f in outs[u])))))
    ext = np.array([sum((s for f, s in ins[v].items() if f not in produced)) for v in range(len(jobs))])
    work = np.array([float(j.get('runtime')) for j in jobs])
    return Workflow(name or Path(path).stem, family, work, edges, ext)
@dataclass
class Platform:
    tier: np.ndarray
    speed: np.ndarray
    p_busy: np.ndarray
    p_idle: np.ndarray
    p_site: float
    latency: dict
    bandwidth: dict
    wan_shared: bool = True
    wan_energy_per_byte: float = 0.0
    lan_energy_per_byte: float = 0.0
    constant_comm: dict | None = None
    legacy_ext: tuple | None = None

    @property
    def m(self):
        return len(self.speed)

    def pair(self, a, b):
        ta, tb = (int(self.tier[a]), int(self.tier[b]))
        return (min(ta, tb), max(ta, tb))
BASE_SPEED = np.array([1.2, 1.0, 0.9, 0.8, 2.5, 2.2, 1.8, 1.5])
BASE_E = np.array([0.6, 0.5, 0.45, 0.4, 2.0, 1.8, 1.5, 1.2])
BASE_TIER = np.array([0, 0, 0, 0, 1, 1, 1, 1])
def base_platform(wf: Workflow, machines=8, ccr=1.0, p_site=1.0, idle_edge=0.4, idle_cloud=0.6, wan_latency_frac=0.05):
    reps = machines // 8
    if machines % 8:
        raise ValueError('machines must be a multiple of 8')
    tier = np.concatenate([np.repeat(BASE_TIER[:4], reps), np.repeat(BASE_TIER[4:], reps)])
    speed = np.concatenate([np.repeat(BASE_SPEED[:4], reps), np.repeat(BASE_SPEED[4:], reps)])
    e = np.concatenate([np.repeat(BASE_E[:4], reps), np.repeat(BASE_E[4:], reps)])
    p_busy = e * speed
    p_idle = p_busy * np.where(tier == EDGE, idle_edge, idle_cloud)
    mean_work = float(wf.work.mean())
    pos = [b for _, _, b in wf.edges if b > 0]
    mean_bytes = float(np.mean(pos)) if pos else 1.0
    bw_wan = mean_bytes / max(ccr * mean_work, 1e-12)
    lat_wan = wan_latency_frac * mean_work
    return Platform(tier=tier, speed=speed, p_busy=p_busy, p_idle=p_idle, p_site=float(p_site), latency={(0, 0): lat_wan / 10, (1, 1): lat_wan / 10, (0, 1): lat_wan}, bandwidth={(0, 0): 4 * bw_wan, (1, 1): 10 * bw_wan, (0, 1): bw_wan}, wan_shared=True, wan_energy_per_byte=0.05 * float(np.median(p_busy[tier == EDGE])) * mean_work / mean_bytes)
@dataclass
class State:
    finish: np.ndarray
    assigned: np.ndarray
    free: np.ndarray
    used: np.ndarray
    link_free: float = 0.0
    makespan: float = 0.0
    e_dyn: float = 0.0
    e_trans: float = 0.0
    step: int = 0

    def copy(self):
        return State(self.finish.copy(), self.assigned.copy(), self.free.copy(), self.used.copy(), self.link_free, self.makespan, self.e_dyn, self.e_trans, self.step)
class CloudEnvV3:

    def __init__(self, wf: Workflow, platform: Platform):
        self.wf, self.pf = (wf, platform)
        n = wf.n
        self.preds = [[] for _ in range(n)]
        self.succs = [[] for _ in range(n)]
        for u, v, b in wf.edges:
            self.preds[v].append((u, b))
            self.succs[u].append((v, b))
        self.upward_rank = self._upward_rank()
        self.order = self._order()
        self._check_order()
        self.reset()

    def transfer_time(self, b, pair):
        if self.pf.constant_comm is not None:
            return self.pf.constant_comm[pair]
        return self.pf.latency[pair] + b / self.pf.bandwidth[pair]

    def _avg_transfer(self, b):
        if self.pf.constant_comm is not None:
            return 1.5
        if not hasattr(self, '_avg_pairs'):
            self._avg_pairs = [self.pf.pair(a, c) for a in range(self.pf.m) for c in range(self.pf.m) if a != c]
        return float(np.mean([self.transfer_time(b, p) for p in self._avg_pairs]))

    def _upward_rank(self):
        n = self.wf.n
        avg_exec = self.wf.work * float(np.mean(1.0 / self.pf.speed))
        rank = np.zeros(n)
        topo = self._topo()
        for t in reversed(topo):
            rank[t] = avg_exec[t] + max([self._avg_transfer(b) + rank[s] for s, b in self.succs[t]], default=0.0)
        return rank

    def _order(self):
        raw = self.upward_rank
        exact = sorted(range(self.wf.n), key=lambda t: (-raw[t], t))
        order, start = ([], 0)
        while start < len(exact):
            anchor, stop = (float(raw[exact[start]]), start + 1)
            while stop < len(exact) and anchor - float(raw[exact[stop]]) < TIE_TOL:
                stop += 1
            order.extend(sorted(exact[start:stop]))
            start = stop
        return order

    def _topo(self):
        indeg = np.zeros(self.wf.n, dtype=int)
        for _, v, _ in self.wf.edges:
            indeg[v] += 1
        stack = [t for t in range(self.wf.n) if indeg[t] == 0][::-1]
        out = []
        while stack:
            t = stack.pop()
            out.append(t)
            for s, _ in self.succs[t]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    stack.append(s)
        if len(out) != self.wf.n:
            raise ValueError('workflow is not acyclic')
        return out

    def _check_order(self):
        pos = {t: i for i, t in enumerate(self.order)}
        for u, v, _ in self.wf.edges:
            if pos[u] >= pos[v]:
                raise ValueError('task order is not topological')

    def reset(self):
        n, m = (self.wf.n, self.pf.m)
        self.state = State(np.zeros(n), -np.ones(n, dtype=int), np.zeros(m), np.zeros(m, dtype=bool))
        return self.state

    @property
    def current_task(self):
        return self.order[self.state.step] if self.state.step < self.wf.n else None

    @property
    def done(self):
        return self.state.step >= self.wf.n

    def simulate(self, task, node, st: State | None=None):
        st = self.state if st is None else st
        pf = self.pf
        L = st.link_free
        arrival = 0.0
        wan_bytes = lan_bytes = 0.0
        for j, b in sorted(self.preds[task], key=lambda x: (st.finish[x[0]], x[0])):
            src = st.assigned[j]
            if src == node:
                a = st.finish[j]
            else:
                pair = pf.pair(src, node)
                if pair == (0, 1) and pf.wan_shared:
                    s = max(st.finish[j], L)
                    L = s + b / pf.bandwidth[pair]
                    a = L + pf.latency[pair]
                else:
                    a = st.finish[j] + self.transfer_time(b, pair)
                if pair == (0, 1):
                    wan_bytes += b
                else:
                    lan_bytes += b
            arrival = max(arrival, a)
        x = self.wf.ext_bytes[task]
        ext_delay = 0.0
        if pf.tier[node] == CLOUD and x > 0:
            if pf.legacy_ext is not None:
                ext_delay = x * pf.legacy_ext[0]
            elif pf.wan_shared:
                s = max(0.0, L)
                L = s + x / pf.bandwidth[0, 1]
                arrival = max(arrival, L + pf.latency[0, 1])
            else:
                arrival = max(arrival, self.transfer_time(x, (0, 1)))
            wan_bytes += x
        start = max(st.free[node], arrival)
        finish = start + self.wf.work[task] / pf.speed[node] + ext_delay
        return (start, finish, L, wan_bytes, lan_bytes)

    def energy(self, st: State | None=None):
        st = self.state if st is None else st
        return (self.pf.p_site + float(self.pf.p_idle[st.used].sum())) * st.makespan + st.e_dyn + st.e_trans

    def apply(self, task, node, st: State):
        pf = self.pf
        e0, t0 = (self.energy(st), st.makespan)
        start, finish, L, wan_b, lan_b = self.simulate(task, node, st)
        st.finish[task] = finish
        st.assigned[task] = node
        st.free[node] = finish
        st.used[node] = True
        st.link_free = L
        st.makespan = max(st.makespan, finish)
        dur = self.wf.work[task] / pf.speed[node]
        st.e_dyn += (pf.p_busy[node] - pf.p_idle[node]) * dur
        if pf.legacy_ext is not None and pf.tier[node] == CLOUD:
            st.e_trans += self.wf.ext_bytes[task] * pf.legacy_ext[1]
        else:
            st.e_trans += wan_b * pf.wan_energy_per_byte + lan_b * pf.lan_energy_per_byte
        st.step += 1
        return (st.makespan - t0, self.energy(st) - e0)

    def step(self, node):
        task = self.current_task
        d_t, d_e = self.apply(task, int(node), self.state)
        return (np.array([d_t, d_e]), self.done)

    def objectives(self, st: State | None=None):
        st = self.state if st is None else st
        return np.array([st.makespan, self.energy(st)])

    def candidates(self, st: State | None=None):
        st = self.state if st is None else st
        pf = self.pf
        if pf.constant_comm is not None or pf.legacy_ext is not None:
            return self.candidates_ref(st)
        task = self.order[st.step]
        m = pf.m
        if not hasattr(self, '_vec'):
            tier = pf.tier.astype(int)
            self._vec = dict(idx=np.arange(m), tier=tier, lat_same=np.array([pf.latency[t, t] for t in tier]), bw_same=np.array([pf.bandwidth[t, t] for t in tier]), lat_x=pf.latency[0, 1], bw_x=pf.bandwidth[0, 1], cloud=tier == CLOUD)
        V = self._vec
        L = np.full(m, st.link_free)
        arrival = np.zeros(m)
        wan_b = np.zeros(m)
        lan_b = np.zeros(m)
        for j, b in sorted(self.preds[task], key=lambda x: (st.finish[x[0]], x[0])):
            src = int(st.assigned[j])
            fj = st.finish[j]
            same = V['idx'] == src
            cross = V['tier'] != V['tier'][src]
            if pf.wan_shared:
                Lc = np.maximum(fj, L) + b / V['bw_x']
                a_cross = Lc + V['lat_x']
                L = np.where(cross, Lc, L)
            else:
                a_cross = fj + (V['lat_x'] + b / V['bw_x'])
            a_lan = fj + (V['lat_same'] + b / V['bw_same'])
            a = np.where(same, fj, np.where(cross, a_cross, a_lan))
            arrival = np.maximum(arrival, a)
            wan_b = wan_b + np.where(cross, b, 0.0)
            lan_b = lan_b + np.where(~same & ~cross, b, 0.0)
        x = self.wf.ext_bytes[task]
        if x > 0:
            cl = V['cloud']
            if pf.wan_shared:
                Lx = np.maximum(0.0, L) + x / V['bw_x']
                arrival = np.where(cl, np.maximum(arrival, Lx + V['lat_x']), arrival)
            else:
                arrival = np.where(cl, np.maximum(arrival, self.transfer_time(x, (0, 1))), arrival)
            wan_b = wan_b + np.where(cl, x, 0.0)
        start = np.maximum(st.free, arrival)
        dur = self.wf.work[task] / pf.speed
        finish = start + dur
        new_ms = np.maximum(st.makespan, finish)
        idle_used = float(pf.p_idle[st.used].sum())
        e0 = (pf.p_site + idle_used) * st.makespan + st.e_dyn + st.e_trans
        on_idle = np.where(st.used, 0.0, pf.p_idle)
        e_dyn = st.e_dyn + (pf.p_busy - pf.p_idle) * dur
        e_trans = st.e_trans + (wan_b * pf.wan_energy_per_byte + lan_b * pf.lan_energy_per_byte)
        e1 = (pf.p_site + idle_used + on_idle) * new_ms + e_dyn + e_trans
        return np.stack([start, finish, new_ms - st.makespan, e1 - e0, on_idle * new_ms], axis=1)

    def candidates_ref(self, st: State | None=None):
        st = self.state if st is None else st
        task = self.order[st.step]
        out = np.zeros((self.pf.m, 5))
        for m in range(self.pf.m):
            s2 = st.copy()
            start, finish, *_ = self.simulate(task, m, st)
            d_t, d_e = self.apply(task, m, s2)
            on = 0.0 if st.used[m] else float(self.pf.p_idle[m]) * s2.makespan
            out[m] = (start, finish, d_t, d_e, on)
        return out

    def delay_lower_bound(self):
        p = self.wf.work / self.pf.speed.max()
        longest = np.zeros(self.wf.n)
        for t in self.order:
            longest[t] = p[t] + max([longest[j] for j, _ in self.preds[t]], default=0.0)
        return max(float(self.wf.work.sum() / self.pf.speed.sum()), float(longest.max()))

    def energy_lower_bound(self):
        pf = self.pf
        return float(self.wf.work.sum() * np.min(pf.p_busy / pf.speed)) + pf.p_site * self.delay_lower_bound()

    def upper_bounds(self):
        pf = self.pf
        worst_pair = max(pf.constant_comm or pf.bandwidth, key=lambda p: pf.constant_comm[p] if pf.constant_comm else 1.0 / pf.bandwidth[p])
        trans = sum((self.transfer_time(b, worst_pair) for _, _, b in self.wf.edges))
        if pf.legacy_ext is not None:
            ext = float(self.wf.ext_bytes.sum() * pf.legacy_ext[0])
        else:
            ext = sum((self.transfer_time(x, (0, 1)) for x in self.wf.ext_bytes if x > 0))
        u1 = float(self.wf.work.sum() / pf.speed.min()) + trans + ext
        e_work = float(np.max(pf.p_busy / pf.speed)) * float(self.wf.work.sum())
        wb = float(sum((b for *_, b in self.wf.edges)) + self.wf.ext_bytes.sum())
        e_bytes = wb * max(pf.wan_energy_per_byte, pf.lan_energy_per_byte)
        if pf.legacy_ext is not None:
            e_bytes = float(self.wf.ext_bytes.sum() * pf.legacy_ext[1])
        u2 = (pf.p_site + float(pf.p_idle.sum())) * u1 + e_work + e_bytes
        return np.array([u1, u2])
def rollout(env: CloudEnvV3, chooser):
    env.reset()
    while not env.done:
        env.step(chooser(env))
    return env.objectives()
def heft_choice(env):
    c = env.candidates()
    return int(min(range(env.pf.m), key=lambda m: (c[m, 1], m)))
def green_choice(env):
    c = env.candidates()
    return int(min(range(env.pf.m), key=lambda m: (c[m, 3], c[m, 1], m)))
def preference_greedy_choice(w1, rho=0.01):

    def choose(env):
        c = env.candidates()

        def nz(x, r=None):
            r = x.max() - x.min() if r is None else r
            return (x - x.min()) / r if r > 1e-12 else np.zeros_like(x)
        marg = c[:, 3] - c[:, 4]
        r_e = marg.max() - marg.min()
        dT, dE = (nz(c[:, 1]), nz(c[:, 3], r_e if r_e > 1e-12 else None))
        s = np.maximum(w1 * dT, (1 - w1) * dE) + rho * (dT + dE)
        return int(min(range(env.pf.m), key=lambda m: (s[m], c[m, 1], m)))
    return choose
GRID = np.round(np.linspace(0.0, 1.0, 11), 10)
def reference_anchors(env):
    pts = [rollout(env, heft_choice), rollout(env, green_choice)]
    pts += [rollout(env, preference_greedy_choice(w)) for w in GRID]
    env.reset()
    pts = np.array(pts)
    nd = np.array([p for p in pts if not np.any(np.all(pts <= p, axis=1) & np.any(pts < p, axis=1))])
    return (pts.min(axis=0), nd.max(axis=0), pts)
