import json
import os
from pathlib import Path

from support import load_verified, sha

HERE = Path(__file__).resolve().parent


def input_binding():
    binding = json.loads((HERE/'bindings.json').read_text())
    binding['model_dir'] = os.environ['SMOL_MODEL']
    binding['F0']['path'] = os.environ['SMOL_SOURCE_TOKENS']
    binding['spectrum']['path'] = os.environ['SMOL_SPECTRUM']
    return binding


def prepare(binding):
    assert sha(Path(os.environ['PAPER1_DOUBLING_OPERATOR'])) == binding['operator_sha256']
    qa = Path(os.environ['PAPER1_DOUBLING_QA'])
    seal = Path(os.environ['PAPER1_DOUBLING_SEAL'])
    if os.environ.get('PAPER1_DOUBLING_FRESH_STATIC') != '1':
        assert sha(qa) == binding['static_qa_sha256']
        assert sha(seal) == binding['static_seal_sha256']
        return
    report, receipt = (json.loads(file.read_text()) for file in (qa,seal))
    assert report['status']=='COMPLETE' and report['implementation_gate_pass']
    assert report['completed_states']==receipt['ordered_state_count']==31
    assert report['execution_seal_sha256']==sha(seal)
    assert receipt['finite_amplitude_evaluations_before_seal']==0
    assert receipt['original_seal_sha256']==sha(HERE/'static/protocol.json')
    assert receipt['execution_origin_prediction']['status']=='PASS'
    assert all(sha(HERE/'static'/name)==h for name,h in receipt['script_hashes'].items())


if __name__ == '__main__':
    info = input_binding()
    prepare(info)
    load_verified(info)
    print('Frozen doubling inputs, operator and static numerical gate verified.')
