#!/usr/bin/env python3
"""Run the frozen experiment families with explicit input and evidence modes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACQ = ROOT / 'src' / 'acquisition'
FAMILIES = {p.parent.parent.name: p for p in ROOT.glob('experiments/*/*/src/run.py')}
OLMOE = {'retention', 'coupling', 'steps', 'prediction', 'rotation', 'transport'}
ANALYTICAL = {'geometry', 'crossover'}
ARCHIVED = {'retention', 'transport', 'rates', 'doubling', 'transfer'}
VARIANTS = sorted(FAMILIES)


class MissingEvidence(RuntimeError):
    """A required input or independent acquisition stage is unavailable."""


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(file):
    return json.loads(file.read_text())


def atomic_write(file, value):
    temp = file.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(file)


class Reproduction:
    def __init__(self, args):
        self.args = args
        self.output = args.output.resolve() / 'reproduction' / args.mode
        self.output.mkdir(parents=True, exist_ok=True)
        self.cache = (args.cache or (self.output / 'inputs')).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                                PYTHONNOUSERSITE='1', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
                                MPLBACKEND='Agg', MPLCONFIGDIR=str(self.cache / 'matplotlib'))
        for setting in ('PAPER1_MEASURED_HESSIAN','PAPER1_DOUBLING_TRAJECTORY',
                        'PAPER1_RATE_TRAJECTORY','PAPER1_DOUBLING_FRESH_STATIC',
                        'PAPER1_RATES_CELLS','PAPER1_OLMOE_BASIS_CACHE'):
            self.environment.pop(setting,None)
        self.input_receipts = {}
        self.input_files = {}
        self.olmoe_ready = False
        self.olmoe_origin = None

    def required(self, key):
        value = getattr(self.args, key)
        if value is None or not value.exists():
            raise MissingEvidence('Supply an existing path with --' + key.replace('_', '-'))
        return value.resolve()

    def bind(self, label, file, expected=None):
        observed = digest(file)
        if expected is not None and observed != expected:
            raise MissingEvidence(f'Input digest differs: {label}')
        self.input_receipts[label] = observed
        self.input_files[label] = str(file.resolve())
        return observed

    def run(self, family, log, script, *arguments, environment=None):
        python = (self.args.olmoe_python if family in OLMOE else
                  self.args.smollm2_python) if self.args.mode == 'model' else None
        python = python or sys.executable
        with log.open('a') as f:
            f.write(f'\n$ {script.relative_to(ROOT)}\n')
            f.flush()
            subprocess.run([python, '-E', '-s', '-B', str(script), *map(str, arguments)],
                           cwd=log.parent, env=environment or self.environment,
                           stdout=f, stderr=subprocess.STDOUT, check=True)

    def prepare_olmoe(self, family, log):
        home = ACQ / 'olmoe'
        if self.olmoe_ready:
            return home
        configs = read(home / 'common/config.json')
        model = self.required('olmoe_model')
        for name, sha in configs['model']['expected_sha256'].items():
            self.bind('olmoe_model/' + name, model / name, sha)
        if self.args.olmoe_bank:
            bank = self.required('olmoe_bank')
        else:
            shards = self.required('olmoe_shards')
            tokenizer = self.required('olmoe_tokenizer')
            bank = self.cache / 'olmoe_bank.jsonl'
            if not bank.exists():
                working = self.cache / 'olmoe_bank.pending.jsonl'
                if working.exists():
                    raise MissingEvidence(f'Previous input materialization is incomplete: {working}')
                self.run(family, log, FAMILIES['prediction'].with_name('materialize.py'),
                         '--shards', shards, '--tokenizer', tokenizer, '--output', working,
                         *(['--prefixes'] if self.args.olmoe_prefixes else []))
                working.replace(bank)
        self.bind('olmoe_bank', bank)
        feature = (self.args.feature_cache or (self.cache / 'olmoe_features')).resolve()
        self.environment.update(PROJECT1_OLMOE_MODEL=str(model), PROJECT1_NMIX_BANK_JSONL=str(bank),
                                PROJECT1_NMIX_CACHE_ROOT=str(feature),
                                PROJECT1_NMIX_OUTPUT=str(self.cache / 'olmoe_prepare'))
        self.run(family, log, home / 'prepare.py')
        binding = self.cache / 'olmoe_prepare' / 'binding.json'
        self.bind('olmoe_feature_receipt', binding)
        for name, h in read(binding)['files'].items():
            label = 'olmoe_feature/' + name
            self.input_receipts[label] = h
            self.input_files[label] = str((feature / name).resolve())
        self.olmoe_origin = read(binding)['origin']
        self.olmoe_ready = True
        return home

    def local_numeric(self, family, path, log):
        program = FAMILIES[family]
        args = ['--output', path / 'transfer.csv'] if family == 'transfer' else []
        self.run(family, log, program, *args)
        return 'analytic' if family in ANALYTICAL else self.args.mode

    def model(self, family, path, log):
        if family in ANALYTICAL:
            return self.local_numeric(family, path, log)
        if family in OLMOE:
            home = self.prepare_olmoe(family, log)
            env = dict(self.environment, PROJECT1_NMIX_OUTPUT=str(path))
            if family in {'rotation', 'transport'}:
                self.run(family, log, home / family / 'measure.py', 'measure', path / 'data', environment=env)
                self.run(family, log, home / family / 'audit.py', path / 'data', environment=env)
            elif family == 'retention':
                self.run(family, log, home / 'retention.py', '--model', env['PROJECT1_OLMOE_MODEL'],
                         '--bank', env['PROJECT1_NMIX_BANK_JSONL'], '--cache-root', env['PROJECT1_NMIX_CACHE_ROOT'],
                         '--output', path / 'data', environment=env)
            elif family == 'prediction':
                if self.args.prediction_part == 'calibration':
                    self.run(family,log,home/'calibrate_roundoff.py',environment=env)
                    return 'model_prediction_calibration'
                basis_env = dict(env, PROJECT1_NMIX_OUTPUT=str(path / 'bases'),
                                 PAPER1_OLMOE_BASIS_CACHE=str(self.cache / 'olmoe_basis_features'))
                doc_env = dict(env, PROJECT1_NMIX_OUTPUT=str(path / 'partitions'))
                fixed_env = dict(env, PROJECT1_NMIX_OUTPUT=str(path / 'fixed'))
                stages = {
                    'primary': [(home / 'native.py', (family,), env)],
                    'bases': [(home / 'basis_resampling.py', (), basis_env)],
                    'partitions': [(home / 'document_prefix.py', (), doc_env),
                                   (home / 'document_resampling.py', (), doc_env)],
                    'fixed': [(home / 'prediction_fixed.py', (), fixed_env)],
                }
                parts = stages if self.args.prediction_part == 'all' else (self.args.prediction_part,)
                evidence = {}
                for part in parts:
                    try:
                        for program, arguments, options in stages[part]:
                            if part=='primary':
                                try:
                                    self.run(family, log, program, *arguments, environment=options)
                                except subprocess.CalledProcessError as error:
                                    if not (path/'responses.npz').is_file():
                                        raise
                                    evidence['primary_archive_threshold']={'status':'failed','exit':error.returncode}
                                else:
                                    evidence['primary_archive_threshold']={'status':'passed'}
                                self.run(family,log,home/'model_numerics.py',family,path,environment=options)
                            else:
                                self.run(family, log, program, *arguments, environment=options)
                        evidence[part] = {'status': 'passed'}
                    except (subprocess.CalledProcessError, OSError, ValueError) as error:
                        evidence[part] = {'status': 'failed', 'error': str(error)}
                if all(evidence.get(k, {}).get('status') == 'passed' for k in ('bases','partitions')):
                    try:
                        self.run(family, log, home / 'resampling_audit.py', path)
                        evidence['resampling_audit'] = {'status': 'passed'}
                    except subprocess.CalledProcessError as error:
                        evidence['resampling_audit'] = {'status': 'failed', 'error': str(error)}
                atomic_write(path / 'model_stages.json', evidence)
                if any(status['status'] != 'passed' for key,status in evidence.items()
                       if key!='primary_archive_threshold'):
                    raise ValueError('One or more prediction stages failed; see model_stages.json and run.log.')
                return 'model_prediction_' + self.args.prediction_part
            else:
                self.run(family, log, home / 'native.py', family, environment=env)
                env.update(PAPER1_MEASURED_HESSIAN=str(path / 'hessian.tsv'))
                if family=='coupling':
                    try:
                        self.run(family,log,FAMILIES[family],environment=env)
                    except subprocess.CalledProcessError as error:
                        atomic_write(path/'reference_test_on_new_input.json',{'status':'failed','exit':error.returncode})
                    else:
                        atomic_write(path/'reference_test_on_new_input.json',{'status':'passed'})
                    self.run(family,log,home/'model_numerics.py',family,path,environment=env)
                else:
                    self.run(family,log,FAMILIES[family],environment=env)
            return ('model_with_regenerated_features' if self.olmoe_origin == 'fresh_model_feature_capture'
                    else 'model_with_verified_features')
        if family == 'transfer':
            model, shards = self.required('smollm2_model'), self.required('slimpajama')
            assets = read(ACQ / 'transfer/assets.json')
            for row in assets['model_files']:
                self.bind('smollm2_model/' + row['name'], model / row['name'], row['expected_sha256'])
            pattern = read(ACQ / 'transfer/protocol.json')['dataset_shard_glob']
            shard = sorted(shards.glob(pattern))
            if not shard:
                raise MissingEvidence('Pinned SlimPajama shard is missing')
            self.bind('slimpajama', shard[0], assets['shard_sha256'])
            self.run(family, log, ACQ / 'transfer/measure.py', '--output', path / 'data',
                     environment=dict(self.environment, PFAI_SMOLLM2_DIR=str(model), PFAI_SLIMPAJAMA_DIR=str(shards)))
            return 'model'
        if family in {'split', 'rates', 'doubling'}:
            model = self.required('smollm2_model')
            source = self.args.smollm2_source or (self.cache / 'smollm2_source.npy')
            if not source.is_file():
                shards = self.required('slimpajama')
                shard = sorted(shards.glob(read(ACQ / 'transfer/protocol.json')['dataset_shard_glob']))
                if not shard:
                    raise MissingEvidence('Pinned SlimPajama shard is missing')
                self.run(family, log, FAMILIES['transfer'].with_name('rebuild_banks.py'),
                         '--shard', shard[0], '--tokenizer', model / 'tokenizer.json',
                         '--source-tokens', source, '--output', self.cache / 'smollm2_selection.json')
            bindings = read(ACQ / 'split/bindings.json')
            for row in bindings['model_files']:
                self.bind('smollm2_model/' + row['name'], model / row['name'], row['expected_sha256'])
            self.bind('smollm2_source', source, bindings['F0']['expected_sha256'])
            generated = self.cache / 'smollm2_operator'
            need_operator = family == 'doubling' and not self.args.doubling_operator
            if (not self.args.smollm2_spectrum or need_operator) and not (generated / 'receipt.json').is_file():
                self.run(family, log, ACQ / 'split/regenerate.py', '--model', model,
                         '--source', source.resolve(), '--output', generated)
            spectrum = (self.args.smollm2_spectrum or (generated / 'leading_spectrum.npz')).resolve()
            self.bind('smollm2_spectrum', spectrum, bindings['spectrum']['expected_sha256'])
            env = dict(self.environment, SMOL_MODEL=str(model), SMOL_SOURCE_TOKENS=str(source.resolve()),
                       SMOL_SPECTRUM=str(spectrum))
            if family == 'split':
                if self.args.inputs_only:
                    return 'verified_input_binding'
                self.run(family, log, ACQ / 'split/measure.py', path / 'data', environment=env)
                self.run(family, log, ACQ / 'split/audit.py', path / 'data', environment=env)
                return 'model_with_pinned_operator'
            if family == 'doubling':
                home = ACQ / 'doubling'
                expected = read(home / 'bindings.json')
                operator = (self.args.doubling_operator or (generated / 'operator.npz')).resolve()
                self.bind('doubling_operator', operator, expected['operator_sha256'])
                env['PAPER1_DOUBLING_OPERATOR'] = str(operator)
                if self.args.doubling_qa and self.args.doubling_seal:
                    qa, seal = (self.required('doubling_' + k) for k in ('qa','seal'))
                    self.bind('doubling_qa', qa, expected['static_qa_sha256'])
                    self.bind('doubling_seal', seal, expected['static_seal_sha256'])
                else:
                    if self.args.doubling_qa or self.args.doubling_seal:
                        raise MissingEvidence('Supply both archived static files or omit both')
                    import time
                    static = path / 'static'
                    qa, seal = static / 'SCAN_QA.json', static / 'SEALED_PROTOCOL.json'
                    if self.args.inputs_only:
                        return 'verified_input_binding'
                    self.run(family, log, home / 'static/execute.py', static, static / 'sequences',
                             time.time() + self.args.wall_seconds, environment=env)
                    self.run(family, log, home / 'static/analyze.py', static, static / 'sequences',
                             environment=env)
                    self.bind('doubling_qa', qa)
                    self.bind('doubling_seal', seal)
                    env['PAPER1_DOUBLING_FRESH_STATIC'] = '1'
                env.update(PAPER1_DOUBLING_QA=str(qa),PAPER1_DOUBLING_SEAL=str(seal),
                           PAPER1_DOUBLING_OUTPUT=str(path))
                self.run(family, log, home / 'paths.py', environment=env)
                if self.args.inputs_only:
                    return 'verified_input_binding'
                import time
                deadline = time.time() + self.args.wall_seconds
                self.run(family, log, home / 'measure.py', path, deadline, environment=env)
                env['PAPER1_DOUBLING_TRAJECTORY'] = str(path / 'RATE_TRAJECTORIES.csv')
                self.run(family, log, FAMILIES[family], environment=env)
                return 'model_with_pinned_operator'
            rates = ACQ / 'rates'
            env['PAPER1_RATES_OUTPUT'] = str(path)
            self.run(family, log, rates / 'bindings.py', environment=env)
            if self.args.inputs_only:
                return 'verified_input_binding'
            if self.args.rate_workers>1:
                self.run(family, log, rates / 'run_cells.py', path, self.cache / 'rate_groups',
                         self.args.rate_workers, environment=env)
            else:
                self.run(family, log, rates / 'measure.py', environment=env)
            env['PAPER1_RATE_TRAJECTORY'] = str(path / 'P2J_TRAJECTORIES.parquet')
            self.run(family, log, FAMILIES[family], environment=env)
            return 'model_with_pinned_operator'

    def fingerprint(self, family):
        # The published source and config files are small. Numerical inputs are
        # checked by the selected collector in addition to this code fingerprint.
        files = sorted([ROOT / 'reproduce.py', *ACQ.rglob('*.py'), *ACQ.rglob('*.json'),
                        *ACQ.rglob('*.tsv'), *ACQ.rglob('*.csv'), *ACQ.rglob('*.npy'), *ACQ.rglob('*.npz'), *FAMILIES[family].parents[1].rglob('*')])
        files = [p for p in files if p.is_file() and '__pycache__' not in p.parts]
        python = self.args.olmoe_python if family in OLMOE else self.args.smollm2_python
        options = {k: str(v.resolve()) for k, v in vars(self.args).items()
                   if isinstance(v, Path) and k != 'output'}
        external = self.input_receipts if self.args.mode == 'model' else {}
        try:
            snippet = (
                'import importlib.metadata as m,json,sys; '
                'names=["numpy","torch","transformers","safetensors","matplotlib","pyarrow","pandas","zstandard"]; '
                'have={d.metadata["Name"].lower():d.version for d in m.distributions()}; '
                'print(json.dumps({"python":sys.version,"packages":{n:have.get(n) for n in names}},sort_keys=True))'
            )
            runtime = subprocess.check_output([python or sys.executable, '-E', '-s', '-B', '-c', snippet],
                                              text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            runtime = 'unavailable'
        record = {'code': {str(p.relative_to(ROOT)): digest(p) for p in files},
                  'mode': self.args.mode, 'olmoe_prefixes': self.args.olmoe_prefixes, 'rate_workers': self.args.rate_workers, 'prediction_part': self.args.prediction_part, 'inputs_only': self.args.inputs_only, 'wall_seconds': self.args.wall_seconds, 'configuration': options, 'input_digests': external,
                  'python': runtime}
        return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()

    def execute(self, family):
        base = self.output / family
        base.mkdir(exist_ok=True)
        state_path = base / 'state.json'
        previous = read(state_path) if state_path.is_file() else {}
        if self.args.resume and previous.get('status') == 'passed':
            attempt = base / previous['attempt']
            inputs = previous.get('input_digests', {})
            paths = previous.get('input_files', {})
            saved_receipts = self.input_receipts
            self.input_receipts = inputs
            same_code = previous['fingerprint'] == self.fingerprint(family)
            self.input_receipts = saved_receipts
            if (same_code and set(inputs) == set(paths)
                    and all(Path(paths[k]).is_file() and digest(Path(paths[k])) == h for k,h in inputs.items())
                    and all((attempt / p).is_file() and digest(attempt / p) == h
                            for p,h in previous['outputs'].items())):
                return dict(previous, resumed=True)
        n = 1
        while (base / f'attempt-{n:03}').exists():
            n += 1
        path = base / f'attempt-{n:03}'
        path.mkdir()
        log = path / 'run.log'
        try:
            if self.args.mode == 'operator' and family in ARCHIVED:
                raise MissingEvidence('Frozen result uses archive trajectories or response measurements; select --mode archive.')
            mode = (self.model if self.args.mode == 'model' else self.local_numeric)(family, path, log)
            status = ('inputs_verified' if mode == 'verified_input_binding' else 'passed')
            details = {}
        except (MissingEvidence, OSError, ValueError, subprocess.CalledProcessError) as error:
            status = 'blocked' if isinstance(error, MissingEvidence) else 'failed'
            mode, details = self.args.mode, {'error': str(error)}
        files = {str(p.relative_to(path)): digest(p) for p in path.rglob('*') if p.is_file()}
        state = dict(family=family, mode=mode, input_digests=dict(self.input_receipts), input_files=dict(self.input_files), status=status, attempt=path.name, outputs=files,
                     fingerprint=self.fingerprint(family), **details)
        atomic_write(state_path, state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['all', *VARIANTS], default='all')
    parser.add_argument('--mode', choices=['model', 'operator', 'archive'], default='model')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path, help='TOML file with an [assets] path table')
    parser.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--inputs-only', action='store_true', help='Validate split and rate assets without running updates')

    for name in ('cache', 'feature-cache', 'olmoe-model', 'olmoe-bank', 'olmoe-shards',
                 'olmoe-tokenizer', 'olmoe-python', 'smollm2-model', 'smollm2-python',
                 'slimpajama', 'smollm2-source', 'smollm2-spectrum', 'doubling-operator', 'doubling-qa', 'doubling-seal'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--olmoe-prefixes', action='store_true',
                        help='Verify each selected record from provided compressed shard prefixes')
    parser.add_argument('--prediction-part',choices=('all','primary','bases','partitions','fixed','calibration'),default='all',
                        help='Select an independent acquisition within the prediction family')
    parser.add_argument('--rate-workers',type=int,choices=range(1,16),default=1,
                        help='Run disjoint frozen rate cells in independent CPU processes')
    parser.add_argument('--wall-seconds', type=int, default=14400, help='Resource deadline for the doubling run')
    args = parser.parse_args()
    supplied = args.config or Path(os.environ.get('PAPER1_CONFIG', 'reproduction.toml'))
    if args.config or 'PAPER1_CONFIG' in os.environ or supplied.is_file():
        with supplied.open('rb') as f:
            config = tomllib.load(f)
        valid = {a.dest for a in parser._actions if a.type is Path and a.dest not in ('config','output')}
        for key,value in config.get('assets', {}).items():
            if key not in valid or not isinstance(value,str):
                parser.error(f'unknown or invalid asset path: {key}')
            if getattr(args,key) is None:
                setattr(args,key,(supplied.resolve().parent / value).resolve())
        args.config = supplied.resolve()
    if args.inputs_only and (args.mode != 'model' or args.experiment not in ('split','rates','doubling')):
        parser.error('--inputs-only requires model mode with split, rates or doubling')
    job = Reproduction(args)
    selected = VARIANTS if args.experiment == 'all' else [args.experiment]
    results = []
    for name in selected:
        status = job.execute(name)
        results.append(status)
        print(name, status['mode'], status['status'], status.get('error',''), flush=True)
    atomic_write(job.output / 'matrix.json', results)
    return 0 if all(row['status'] == ('inputs_verified' if args.inputs_only else 'passed') for row in results) else 1


if __name__ == '__main__':
    sys.exit(main())
