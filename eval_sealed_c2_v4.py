"""Support module of the WARES simulator."""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr
from probe_dynamic_v4 import sla_cost, SlaMoheft
CKPT = {f'ppo_s{s}': f'ppo_seed{s}_proj2_final.pt' for s in range(5)}
CKPT.update(abl_noproj='ppo_seed0_abl_noproj_final.pt', abl_cq1='ppo_seed0_abl_cq1_final.pt', abl_noattn='ppo_seed0_abl_noattn_final.pt')
CKPT.update({f'{a}_s{s}': f'ppo_seed{s}_{a}_final.pt' for a in ('abl_noproj', 'abl_cq1', 'abl_noattn') for s in (1, 2)})
CKPT.update({f'pfx_s{s}': f'ppo_seed{s}_proj2fix_final.pt' for s in range(5)})
CKPT.update({f'abl_{a}fix_s{s}': f'ppo_seed{s}_abl_{a}_fix_final.pt' for a in ('cq1', 'noattn') for s in range(3)})
CKPT.update({f'ddqn_s{s}': f'ddqn_seed{s}_ddqn_final.pt' for s in range(3)})
def metrics(sim, obj):
    lb = sim.lower_bounds()
    sp = sim.spec
    S = sp.scored
    w = sp.w1
    c = np.array([sla_cost(obj[k, 0], obj[k, 1], lb[k], w[k], sim.alpha[k]) for k in range(len(obj))])
    groups = {'energy': S & (w <= 0.3 + 1e-09), 'balanced': S & (w >= 0.4 - 1e-09) & (w <= 0.6 + 1e-09), 'delay': S & (w >= 0.7 - 1e-09)}
    gm = {g: float(c[mk].mean()) for g, mk in groups.items() if mk.any()}
    viol = obj[:, 0] > sim.alpha * lb[:, 0] + 1e-09
    return dict(primary=float(c[S].mean()), viol=float(viol[S].mean()), E_rel=float(np.mean(obj[S, 1] / lb[S, 1])), fairness=float(max(gm.values())), group_means=gm, spearman=float(spearmanr(w[S], obj[S, 0] / lb[S, 0]).correlation), n_scored=int(S.sum()), cost=c[S].tolist())
