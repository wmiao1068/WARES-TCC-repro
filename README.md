# WARES

Source code, workflow instances, model checkpoints, and evaluation records for *WARES: Warm-Pool-Aware Reservation via Evolution Strategies for Dynamic Multi-Workflow Scheduling in Cloud-Edge Computing*.

The directory layout matches the original workspace paths referenced in `results/tcc_v5/manifest_test_v5.json` so that SHA-256 verification runs directly out of the box. Checksums for all files are recorded in `SHA256SUMS`.

## Setup

Tested with Python 3.13, NumPy 2.4.4, and SciPy 1.18.0 on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Training, the latency benchmarks, and the validation-pool diagnostic additionally require PyTorch (`pip install torch`); the two verification scripts below need only NumPy and SciPy.

## Quick Verification

Run from the repository root:

```sh
python verify_lock.py      # checks manifest lock, 60 test DAG hashes, 8 locked source hashes, and 84 stream fingerprints
python verify_results.py   # recomputes summary metrics and Holm-Bonferroni p-values from saved raw records
```

## Directory Layout

- `results/tcc_v5_probe/pool_es_rsv/reserve_pool_sim.py` — depth-1 reservation and prefetch simulator (locked)
- `results/tcc_v5_probe/readypool/pool_cold_sim.py`, `results/tcc_v5_probe/route1/cloud_stream_v5.py` — asymmetric LRU warm pools and MMPP stream generator
- `results/tcc_v5_probe/pool_es_rsv/ablations/policy_abl.py`, `es_train_abl.py` — WARES policy (`noprior`) and ES training
- `results/tcc_v5_probe/pool_es_rsv/policy_rsv.py`, `rsv_baselines.py`, `es_train_rsv2.py` — WARES+Prior and heuristic baselines (RPJ, Pool-Joint, FIFO Evict)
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

## Running Training and Evaluation

Set `PYTHONPATH=results/tcc_v5_probe/pool_es_rsv`, `RSV_RHO=ref`, and single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`). Copy the folder before rerunning if you want to keep the saved checkpoints and JSON records intact.

```sh
# Training
python results/tcc_v5_probe/pool_es_rsv/ablations/es_train_abl.py noprior SEED 300 --stop 225 --workers 10
python results/tcc_v5/baselines/es_train_gates.py SEED 300 --stop 225 --workers 10
python results/tcc_v5/baselines/goodrl_adapted.py train SEED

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

- DAG instances were generated with the Pegasus WorkflowGenerator (`bharathi` generator, https://github.com/pegasus-isi/WorkflowGenerator); `tools/generate_heldout_dags.py` and `tools/workflowgenerator-seed.patch` reproduce them locally.
- The Trace suite uses arrival timestamps from the public Azure Functions 2021 invocation trace (Zhang et al., SOSP 2021), stored in `results/tcc_v5/manifest_test_v5.json`.

## License

Code is released under the MIT License; generated workflow instances and evaluation records are released under CC BY 4.0. See `LICENSE`.
