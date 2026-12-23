import csv
import hashlib
import json
import resource
import time
import numpy as np
import torch
from pathlib import Path
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def load_verified(binding):
    for row in binding['model_files']:
        if sha(Path(binding['model_dir']).expanduser() / row['name']) != row['expected_sha256']:
            raise RuntimeError('Model digest mismatch: ' + row['name'])
    paths = [Path(binding[k]['path']).expanduser() for k in ('F0', 'spectrum')]
    for key, path in zip(('F0', 'spectrum'), paths):
        if sha(path) != binding[key]['expected_sha256']:
            raise RuntimeError('Input digest mismatch: ' + key)
    tokens = np.load(paths[0], allow_pickle=False)
    if hashlib.sha256(np.ascontiguousarray(tokens).tobytes()).hexdigest() != binding['F0']['expected_array_sha256']:
        raise RuntimeError('F0 array digest mismatch')
    with np.load(paths[1], allow_pickle=False) as spec:
        assert {'s', 'u', 'v'} <= set(spec.files)
        s, u, v = (torch.from_numpy(spec[k].copy()) for k in ('s', 'u', 'v'))
    return torch.from_numpy(tokens), s[0], u[:, 0], v[:, :, 0]
def budget(deadline):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if __import__('sys').platform != 'darwin':
        rss *= 1024
    if rss >= 64 * 2**30 or time.time() >= deadline:
        raise RuntimeError('RESOURCE_CAP')
    return rss


def load_model(binding, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        str(Path(binding['model_dir']).expanduser()), dtype=dtype, local_files_only=True,
        attn_implementation='eager', use_safetensors=True, trust_remote_code=False).eval()
    model.requires_grad_(False)
    assert (model.config.hidden_size, model.config.intermediate_size,
            model.config.num_hidden_layers) == (576, 1536, 30)
    assert {(p.dtype, p.device.type) for p in model.parameters()} == {(dtype, 'cpu')}
    assert {(p.dtype, p.device.type) for p in model.buffers()} == {(dtype, 'cpu')}
    return model


def setup():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
