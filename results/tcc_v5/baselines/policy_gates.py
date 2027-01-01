"""GATES-adapted policy: an attention-based scheduling policy trained by evolution strategies, the
Attention + ES paradigm of GATES (IJCAI 2025), placed natively on ReservePoolSim with exactly A1's decision problem:
the same candidate set (top-8 urgent + up to 8 warm-cache tasks x candidate machines idle U busy-unreserved) and the
same 22 pairwise features (policy_abl.pairs, cache features on). The difference to A1 is the scorer: instead of an
independent per-pair MLP, every candidate pair attends to all other candidate pairs of the same decision through one
multi-head self-attention layer, so a pair's score can depend on the competing tasks / machines (set context):
    h0 = tanh(X We + be)                                    (n x 32)
    h1 = h0 + concat_h softmax(Q_h K_h^T / sqrt(8)) V_h Wo   (4 heads x 8, Q/K/V = h0 Wq/Wk/Wv)
    h2 = tanh(h1 W2 + b2);  logit = h2 w3 + b3             greedy argmax (no -10 J prior, as A1)
Permutation-equivariant over pairs (checked in preflight_gates.py). 5,921 parameters (A1: 3,505).
Float64 numpy, BLAS threads 1 in the workers (as A1)."""
from __future__ import annotations

import numpy as np

import policy_abl as PA
import reserve_pool_sim as RS

PA.configure("noprior")                    # pairs() of noprior == pairs() of rpes (cache features on)
NF, D, NHEAD = PA.NF, 32, 4
DH = D // NHEAD
SHAPES = [("We", (NF, D)), ("be", (D,)), ("Wq", (D, D)), ("Wk", (D, D)), ("Wv", (D, D)), ("Wo", (D, D)),
          ("W2", (D, D)), ("b2", (D,)), ("w3", (D,)), ("b3", ())]
NPAR = int(sum(np.prod(s) for _, s in SHAPES))


def unpack(theta):
    out = {}; o = 0
    for k, s in SHAPES:
        n = int(np.prod(s)); out[k] = theta[o:o + n].reshape(s); o += n
    return out


def init_theta(seed=0):
    r = np.random.default_rng(seed); P = {}
    P["We"] = r.normal(0, 1 / np.sqrt(NF), (NF, D)); P["be"] = np.zeros(D)
    for k in ("Wq", "Wk", "Wv"): P[k] = r.normal(0, 1 / np.sqrt(D), (D, D))
    P["Wo"] = r.normal(0, 0.5 / np.sqrt(D), (D, D))
    P["W2"] = r.normal(0, 1 / np.sqrt(D), (D, D)); P["b2"] = np.zeros(D)
    P["w3"] = r.normal(0, 0.1 / np.sqrt(D), D); P["b3"] = np.zeros(())
    return np.concatenate([np.asarray(P[k], float).ravel() for k, _ in SHAPES])


def scores(P, X):
    h0 = np.tanh(X @ P["We"] + P["be"]); n = len(h0)
    Q = (h0 @ P["Wq"]).reshape(n, NHEAD, DH).transpose(1, 0, 2); K = (h0 @ P["Wk"]).reshape(n, NHEAD, DH).transpose(1, 0, 2)
    V = (h0 @ P["Wv"]).reshape(n, NHEAD, DH).transpose(1, 0, 2)
    A = Q @ K.transpose(0, 2, 1) / np.sqrt(DH); A -= A.max(-1, keepdims=True); A = np.exp(A); A /= A.sum(-1, keepdims=True)
    h1 = h0 + (A @ V).transpose(1, 0, 2).reshape(n, D) @ P["Wo"]
    return np.tanh(h1 @ P["W2"] + P["b2"]) @ P["w3"] + P["b3"]


def decision(sim, P):
    X, _, meta = PA.pairs(sim); return ("go", *meta[int(np.argmax(scores(P, X)))])


def run_policy(sim, theta, return_stats=False):
    P = unpack(theta) if not isinstance(theta, dict) else theta; sim.reset(); dec = 0
    while not sim.done:
        a = decision(sim, P); dec += 1; RS.apply(sim, a)
    return (dec, sim.n_rsv) if return_stats else None
