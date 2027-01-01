# WARES

Source code, workflow instances, model checkpoints, and evaluation records for *WARES: Warm-Pool-Aware Reservation via Evolution Strategies for Dynamic Multi-Workflow Scheduling in Cloud-Edge Computing*.

The directory layout matches the original workspace paths referenced in `results/tcc_v5/manifest_test_v5.json` so that SHA-256 verification runs directly out of the box. `SHA256SUMS` covers all distributed files except itself. The separate test manifest locks the test inputs and eight source files.

## Setup

Tested with Python 3.13, NumPy 2.4.4, and SciPy 1.18.0 on CPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

The two verification scripts below need only NumPy and SciPy. Training, latency benchmarks and the development diagnostic also need PyTorch (`pip install torch`). Even the NumPy ES trainers import PyTorch through the shared workflow loader.

## Quick Verification

Before rerunning training or evaluation, verify the full release from the repository root; those runs can overwrite saved results.

```sh
# Linux
sha256sum -c SHA256SUMS
# macOS
shasum -a 256 -c SHA256SUMS
```

Then run the following checks from the repository root:

```sh
python verify_lock.py      # checks manifest lock, 60 test DAG hashes, 8 locked source hashes, and 84 stream fingerprints
python verify_results.py   # recomputes summary metrics and Holm-Bonferroni p-values from saved raw records
```

`verify_results.py` writes `outputs/recomputed_full_table.json`. Table III averages training seeds per stream. In each suite the relative reduction is 1 minus the ratio of the WARES mean cost to the comparison method’s mean cost. The arithmetic mean of the four reductions is 15.0% against RPJ and 11.6% against GOODRL-adapted. The 52 paired tests (13 comparisons across four suites) share one Holm correction.

The simulator identifies each warm instance by its image within a machine's pool. A full-pool miss evicts the least recently used warm instance. The default edge/cloud capacities are 1/3. The sensitivity study also uses 1/2 and 2/4.

## Directory Layout

- `results/tcc_v5_probe/pool_es_rsv/reserve_pool_sim.py` — depth-1 reservation and prefetch simulator (locked)
- `results/tcc_v5_probe/readypool/pool_cold_sim.py`, `results/tcc_v5_probe/route1/cloud_stream_v5.py` — asymmetric LRU warm pools and MMPP stream generator
- `results/tcc_v5_probe/pool_es_rsv/ablations/policy_abl.py`, `es_train_abl.py` — WARES policy (`noprior`) and ES training
- `results/tcc_v5_probe/pool_es_rsv/policy_rsv.py`, `rsv_baselines.py`, `es_train_rsv2.py` — WARES+Prior and heuristic baselines (RPJ, Pool-Joint, FIFO Evict)
- `results/tcc_v5_probe/pool_es/es_train.py` — WARES+Prior without reservation (Table IV). The 20-feature policy can wait or dispatch to an idle machine. Its seed-0 checkpoint is `results/tcc_v5_probe/pool_es/es/theta_seed0_final.npy` (`pool_es80` in `eval_sealed_b1.py`).
- `results/tcc_v5_probe/pool_es_rsv/ablations/ppo_abl.py` — PPO ablation
- `results/tcc_v5/baselines/` — GOODRL-adapted, WARES-Attn, HEFT, Reactive-MOHEFT-10, PACM-adapted, and table aggregation (`final_table_v5.py`)
- `results/tcc_v5/sealed_v5.py`, `manifest_test_v5.json(.sha256)`, `dags/` — sealed test manifest, checksum lock, and test DAGs
- `results/tcc_v5/eval_sealed_v5.py` — main sealed evaluation runner
- `results/tcc_v5/sensitivity_cache/cache_sens.py` — warm-pool capacity sensitivity (1/2, 1/3, 2/4)
- `results/tcc_v5/latency_a1.py`, `baselines/latency_b*.py`, `ablations/latency_rpes.py` — single-thread latency benchmarks
- `results/tcc_v5/paper_prep/mech_dev_probe.py` — validation-pool reservation/prefetch diagnostic
- `datasets/tcc_v3/` — training and validation DAGs
- `*.npy`, `results/**/*.json` — evaluated model checkpoints and raw evaluation outputs

Root-level Python files (`cloud_env_v3.py`, `cloud_stream_v4.py`, `parse_dax.py`, `utils_workflow.py`, etc.) provide DAG loading, platform definitions, SLA-energy metrics, and list-scheduling helpers.

## Training records and checkpoint selection

Paths below are relative to `results/tcc_v5_probe/pool_es_rsv/ablations/`.

- **Figure 7 (WARES).** Each file matching `es/es_noprior_seed{0..4}.log.json` contains a header (`gen = -1`) and 225 measurements (generations 0–224). At each generation, the current policy and the training RPJ rule (kappa 0.5, lambda 1) share a fresh training batch. Plot 100 times `centre_rel_pj` for percentage differences. The line is the unsmoothed five-seed mean and the band spans the minimum and maximum. All five series stay below zero from generation 35 onward. The deployed parameters follow update 225, one update after the last measured center.
- **Table IV (PPO).** Both checkpoints come from one seed-0 run of WARES+Prior. The log `ppo/ppo_seed0.log.json` includes initialization (`iter = -1`) and 120 updates. The run was evaluated every 10 updates on six fixed development streams (`dev_mix`, cells 0–5, stream 0). Select the minimum recorded mean development cost among trained checkpoints, excluding initialization. The selected update is 40 (`ppo/theta_ppo_seed0_it40.npy`, recorded in `logs/ppo_devbest.txt`). Update 120 is `ppo/theta_ppo_seed0_final.npy`. The log covers all 12 candidates. Only the two evaluated parameter files are included.

Run this read-only check from the repository root to reconstruct the Figure 7 series and the PPO selection from the logs:

```sh
python - <<'PY'
import json
from pathlib import Path
import numpy as np

base = Path("results/tcc_v5_probe/pool_es_rsv/ablations")
series = []
for seed in range(5):
    log = json.loads((base / f"es/es_noprior_seed{seed}.log.json").read_text())
    assert [r["gen"] for r in log] == list(range(-1, 225))
    series.append([r["centre_rel_pj"] for r in log[1:]])
y = 100 * np.array(series)
mean, low, high = y.mean(0), y.min(0), y.max(0)
assert high[34] >= 0 and (high[35:] < 0).all()
print("Figure 7 (generation, mean, min, max):", 224, mean[-1], low[-1], high[-1])

log = json.loads((base / "ppo/ppo_seed0.log.json").read_text())
costs = {r["iter"] + 1: r["val_cost"] for r in log if r["iter"] >= 0 and "val_cost" in r}
assert sorted(costs) == list(range(10, 121, 10))
best = min(costs, key=costs.get)
assert (base / "logs/ppo_devbest.txt").read_text().strip() == f"dev-best iteration {best}"
print("PPO (update, development cost):", best, costs[best], 120, costs[120])
PY
```

## Running Training and Evaluation

Run from a separate working copy on a system that supports Python's `fork` start method. Training and evaluation write to the same paths as the supplied records and checkpoints. The commands below cover the seeds used in the tables. For the 225-update ES checkpoints, 300 specifies the learning-rate schedule length. The commands stop at the checkpoints used for evaluation. The original WARES+Prior seed-0 run continued to 300 updates, with its 225-update checkpoint used in the reported evaluations.

```sh
export PYTHONPATH=results/tcc_v5_probe/pool_es_rsv RSV_RHO=ref
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rsv=results/tcc_v5_probe/pool_es_rsv

# WARES (Figure 7)
python "$rsv/ablations/es_train_abl.py" noprior 0 300 --stop 225 --workers 5
for seed in 1 2 3 4; do
    python "$rsv/ablations/es_train_abl.py" noprior "$seed" 300 --stop 225 --workers 10
done

# WARES+Prior (seed 0 resumed from generation 150), WARES-Attn and GOODRL-adapted
python "$rsv/es_train_rsv.py" 0
python "$rsv/es_train_rsv2.py" 0 300 --resume "$rsv/es/theta_seed0_gen150.npy" --tag _c --stop 225
for seed in 1 2; do
    python "$rsv/es_train_rsv2.py" "$seed" 300 --stop 225
done
for seed in 0 1 2; do
    python results/tcc_v5/baselines/es_train_gates.py "$seed" 300 --stop 225 --workers 10
    python results/tcc_v5/baselines/goodrl_adapted.py train "$seed" --iters 120 --workers 10
done

# Table IV: no reservation (80 generations), no warm-pool features, PPO
PYTHONPATH=results/tcc_v5_probe/pool_es python results/tcc_v5_probe/pool_es/es_train.py 0
python "$rsv/ablations/es_train_abl.py" nocache 0 300 --stop 225 --workers 5
python "$rsv/ablations/ppo_abl.py" train 0 120 0.25 --workers 4 --burn 4
```

The following commands use the supplied checkpoint names. For a new PPO run, check the development selection before evaluating. The released evaluation maps `a3_ppo_dev` to update 40.

```sh
export PYTHONPATH=results/tcc_v5_probe/pool_es_rsv RSV_RHO=ref
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# Sealed evaluation
python results/tcc_v5/eval_sealed_v5.py
python results/tcc_v5/baselines/eval_sealed_b1.py
python results/tcc_v5/baselines/eval_sealed_b2.py
python results/tcc_v5/sensitivity_cache/cache_sens.py run
python results/tcc_v5/sensitivity_cache/cache_sens.py summary

# Validation-pool mechanism diagnostic
python results/tcc_v5/paper_prep/mech_dev_probe.py
```

Minor numerical variations can occur across OS, BLAS builds, and CPU architectures.

## Datasets

Verification uses the supplied DAGs and arrival times. Regeneration is separate and can overwrite locked inputs. It requires the external Pegasus generator and a JDK for `results/tcc_v5/gen_test_dags_v5.py`, and the source trace and pandas for `results/tcc_v5/build_manifest_v5.py`.

- DAG instances were generated with the Pegasus WorkflowGenerator (`bharathi` generator, https://github.com/pegasus-isi/WorkflowGenerator); `tools/generate_heldout_dags.py` and `tools/workflowgenerator-seed.patch` reproduce them locally. The helper applies the seed patch to a temporary copy of the generator before compilation.
- The Trace suite uses arrival timestamps from the public Azure Functions 2021 invocation trace (Zhang et al., SOSP 2021), stored in `results/tcc_v5/manifest_test_v5.json`.

## License

Code is released under the MIT License; generated workflow instances and evaluation records are released under CC BY 4.0. See `LICENSE`.
