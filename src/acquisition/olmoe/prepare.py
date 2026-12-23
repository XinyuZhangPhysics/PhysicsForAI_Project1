"""Bind model, source tokens and features before any numerical evaluation."""
import csv
import hashlib
import json
from pathlib import Path

from runtime_config import BANK, CACHE_ROOT, CONFIG, M, O, P, R, put, sha

ROOT = P.parents[2]
SELECTORS = ROOT / 'experiments/olmoe/prediction/data/document_selectors.tsv'


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()


def check_bank():
    with SELECTORS.open(newline='') as f:
        selections = list(csv.DictReader(f, delimiter='\t'))
    with BANK.open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == len(selections) == 448
    for row, claim in zip(rows, selections, strict=True):
        assert row['document_id'] == claim['document_id']
        assert row['domain'] == claim['domain']
        assert token_digest(row['token_ids']) == claim['token_array_sha256']
        assert token_digest(row['token_ids'][:96]) == claim['token96_sha256']
    with (R/'T0_BANK_SPLIT.tsv').open(newline='') as f:
        frozen=list(csv.DictReader(f,delimiter='\t'))
    assert sorted(int(row['record_index']) for row in frozen)==list(range(448))
    for row in frozen:
        claim=selections[int(row['record_index'])]
        assert (row['document_id'],row['domain'],row['S96_token_sha256'],row['full_token_sha256'])==(
            claim['document_id'],claim['domain'],claim['token96_sha256'],claim['token_array_sha256'])
    return sha(BANK)


def feature_paths():
    return {'suffix.pt', *(f'{role}/{n:03}.pt' for role in ('A', 'B') for n in range(56))}


def main():
    bank_digest = check_bank()
    weights = CONFIG['model']['expected_sha256']
    for name, h in weights.items():
        assert sha(M / name) == h
    paths = feature_paths()
    pinned = json.loads((R/'feature_cache.json').read_text())['files']
    assert set(pinned) == paths
    local = CACHE_ROOT / 'binding.json'
    exist = {str(p.relative_to(CACHE_ROOT)) for p in CACHE_ROOT.glob('**/*.pt')}
    require_build = not exist
    if require_build:
        import engine
        from deterministic_index import install
        import torch

        torch.set_num_threads(6)
        torch.use_deterministic_algorithms(True)
        install(engine)
        CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        engine.collect('A',technical=True)
        engine.collect('B',technical=False)
        built = {str(p.relative_to(CACHE_ROOT)) for p in CACHE_ROOT.glob('**/*.pt')}
        assert built == paths
        actual = {p:sha(CACHE_ROOT/p) for p in sorted(built)}
        put('binding.json', dict(origin='fresh_model_feature_capture',bank=bank_digest,weights=weights,files=actual))
        local.write_bytes((O/'binding.json').read_bytes())
    else:
        if exist != paths:
            raise ValueError('Incomplete OLMoE feature cache. Retain it for inspection and select an empty cache directory.')
        actual = {p:sha(CACHE_ROOT/p) for p in sorted(exist)}
        if local.is_file():
            known = json.loads(local.read_text())
            assert known['origin']=='fresh_model_feature_capture'
            assert known['bank']==bank_digest and known['weights']==weights and known['files']==actual
            put('binding.json',known)
        elif actual == pinned:
            put('binding.json',dict(origin='authenticated_existing_feature_cache',bank=bank_digest,weights=weights,files=actual))
        else:
            raise ValueError('The feature cache has no matching generation receipt')


if __name__ == '__main__':
    main()
