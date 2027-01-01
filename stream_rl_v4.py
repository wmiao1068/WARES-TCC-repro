"""Support module of the WARES simulator."""
from __future__ import annotations
from pathlib import Path
import torch
import utils_workflow as R
torch.set_num_threads(1)
def pools():
    tr = R.load_split('datasets/tcc_v3/manifest_train.json')
    va = R.load_split('datasets/tcc_v3/manifest_val.json')
    return (tr, va)
