"""Workflow (DAG) loading utilities of the WARES simulator."""
from __future__ import annotations
import json
from pathlib import Path
from cloud_env_v3 import load_dax
def load_split(manifest, families=None):
    m = json.loads(Path(manifest).read_text())
    root = Path(manifest).parent
    return [load_dax(root / r['dax_path'], r['family'], r['record_id']) for r in m['records'] if families is None or r['family'] in families]
