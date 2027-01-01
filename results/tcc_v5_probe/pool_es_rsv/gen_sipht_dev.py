"""Fresh SIPHT development DAGs for the unseen-family probe. Same patched Pegasus WorkflowGenerator and
header normalization as generate_tcc_v3_datasets.py, but a NEW seed namespace (split index 7: 2026111800000 + 700000 +
1000 * 4 + 100 * size_idx + k), so these DAGs are disjoint by construction from train / val / test / scale (split
indices 1-4). 4 DAGs per size 50 / 100 / 200 -> sipht_dev/. The sealed test split is not read.
  python results/tcc_v5_probe/pool_es_rsv/gen_sipht_dev.py"""
import hashlib, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from tools.generate_heldout_dags import patched_generator_root, build_java_command, normalize_generator_header
from parse_dax import parse_pegasus_dax
OUT = Path(__file__).resolve().parent / "sipht_dev"; OUT.mkdir(exist_ok=True)
SRC = ROOT / "third_party/workflowgenerator_dl/WorkflowGenerator-master/bharathi"
SIZES = [50, 100, 200, 500, 1000]
recs = []
with patched_generator_root(SRC) as gen:
    for size in (50, 100, 200):
        for k in range(4):
            seed = 2026111800000 + 700000 + 1000 * 4 + 100 * SIZES.index(size) + k
            a = subprocess.run(build_java_command(gen, "SIPHT", size, seed), check=True, capture_output=True, text=True).stdout
            b = subprocess.run(build_java_command(gen, "SIPHT", size, seed), check=True, capture_output=True, text=True).stdout
            a, b = normalize_generator_header(a, seed), normalize_generator_header(b, seed)
            assert a == b, f"not reproducible {size} {seed}"
            rel = f"SIPHT/sipht{size}-{seed}.xml"; p = OUT / rel; p.parent.mkdir(exist_ok=True); p.write_text(a)
            w = parse_pegasus_dax(str(p))
            recs.append(dict(record_id=f"sipht{size}-{seed}", family="SIPHT", split="v5_dev_sipht", requested_size=size,
                             task_count=len(w[0]) if isinstance(w, tuple) else None, generator_seed=seed, dax_path=rel,
                             sha256=hashlib.sha256(a.encode()).hexdigest()))
            print(recs[-1], flush=True)
(OUT / "manifest_sipht_dev.json").write_text(json.dumps(dict(schema="tcc-v5-probe", split="v5_dev_sipht", records=recs), indent=1))
