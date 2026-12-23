"""Check the exact inputs before executing the controlled updates."""
import json
import os
from pathlib import Path

from common import SOURCE, sha


def verify_inputs():
    binding = json.loads((SOURCE/'bindings.json').read_text())
    model = Path(os.environ['SMOL_MODEL'])
    tokens = Path(os.environ['SMOL_SOURCE_TOKENS'])
    spectrum = Path(os.environ['SMOL_SPECTRUM'])
    for row in binding['model_files']:
        assert sha(model/row['name']) == row['expected_sha256'], row['name']
    assert sha(tokens) == binding['F0']['expected_sha256']
    assert sha(spectrum) == binding['spectrum']['expected_sha256']
    assert sha(SOURCE/'frozen_cells.csv') == binding['frozen_cells_sha256']
    return tokens,spectrum,model


if __name__ == '__main__':
    verify_inputs()
    print('Controlled rate input hashes verified.')
