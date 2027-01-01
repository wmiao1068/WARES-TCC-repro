"""v5 sealed test DAGs (2026-11-29). Same patched Pegasus WorkflowGenerator and header normalisation as
generate_tcc_v3_datasets.py, NEW split index 8 (seed 2026111800000 + 800000 + 1000 * family_idx + 100 * size_idx + k), so the
DAGs are disjoint by construction from train / val / test / scale (split indices 1-4) and the v5 SIPHT dev DAGs (index 7).
Every body is additionally checked against all existing XML bodies under datasets/ and tcc_v5_probe/ (no duplicate).
  known families (CyberShake, Montage, Epigenomics, Inspiral): 4 DAGs per size 50 / 100 / 200 -> 48 (test_m16, test_m32, test_trace)
  SIPHT: 4 DAGs per size 50 / 100 / 200 -> 12 (test_sipht)
  python results/tcc_v5/gen_test_dags_v5.py -> results/tcc_v5/dags/, results/tcc_v5/dags/manifest_dags_v5.json"""
import hashlib, json, re, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from tools.generate_heldout_dags import patched_generator_root, build_java_command, normalize_generator_header
from parse_dax import parse_pegasus_dax
OUT = Path(__file__).resolve().parent / "dags"; OUT.mkdir(exist_ok=True)
SRC = ROOT / "third_party/workflowgenerator_dl/WorkflowGenerator-master/bharathi"
FAM = {"CyberShake": "CYBERSHAKE", "Montage": "MONTAGE", "Epigenomics": "GENOME", "Inspiral": "LIGO", "SIPHT": "SIPHT"}
FIDX = {f: i for i, f in enumerate(FAM)}; SIZES = [50, 100, 200, 500, 1000]; SPLIT_IDX = 8
body = lambda t: hashlib.sha256(re.sub(r"(?m)^<!-- generated.*-->\r?\n", "", t).encode()).hexdigest()
old = {body(p.read_text(errors="ignore")) for d in (ROOT / "datasets", ROOT / "results/tcc_v5_probe") for p in d.rglob("*.xml")}
print("existing bodies", len(old), flush=True)
recs, seen = [], set()
with patched_generator_root(SRC) as gen:
    for fam in FAM:
        for size in (50, 100, 200):
            for k in range(4):
                seed = 2026111800000 + 100000 * SPLIT_IDX + 1000 * FIDX[fam] + 100 * SIZES.index(size) + k
                a = subprocess.run(build_java_command(gen, FAM[fam], size, seed), check=True, capture_output=True, text=True).stdout
                b = subprocess.run(build_java_command(gen, FAM[fam], size, seed), check=True, capture_output=True, text=True).stdout
                a, b = normalize_generator_header(a, seed), normalize_generator_header(b, seed)
                assert a == b, f"not reproducible {fam} {size} {seed}"
                h = body(a); assert h not in old and h not in seen, f"duplicate body {fam} {size} {seed}"; seen.add(h)
                rel = f"{fam}/{fam.lower()}{size}-{seed}.xml"; p = OUT / rel; p.parent.mkdir(exist_ok=True); p.write_text(a)
                w = parse_pegasus_dax(str(p)); tasks, edges = (w[0], w[1]) if isinstance(w, tuple) else (w, [])
                recs.append(dict(record_id=f"{fam.lower()}{size}-{seed}", family=fam, split="v5_test", requested_size=size,
                                 task_count=len(tasks), edge_count=len(edges), generator_seed=seed, dax_path=rel,
                                 sha256=hashlib.sha256(a.encode()).hexdigest(), body_sha256=h))
                print(recs[-1]["record_id"], recs[-1]["task_count"], flush=True)
(OUT / "manifest_dags_v5.json").write_text(json.dumps(dict(schema="tcc-v5", split="v5_test", split_index=SPLIT_IDX, records=recs), indent=1))
print("done", len(recs))
