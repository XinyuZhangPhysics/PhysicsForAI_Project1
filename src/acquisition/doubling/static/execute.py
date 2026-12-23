"""E56 ordered static scan, with independent origin and immutable execution seal."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from chart import chart, direct, injected, routed
from precision import objective, setup64
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import input_binding
from support import AutoModelForCausalLM, F, budget, load_verified, sha, torch, write
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

HERE = Path(__file__).resolve().parent


def load_model(binding, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        str(Path(binding['model_dir']).expanduser()), dtype=dtype, local_files_only=True,
        attn_implementation='eager', use_safetensors=True, trust_remote_code=False).eval()
    model.requires_grad_(False)
    if dtype == torch.float64:
        setup64(model)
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


def capture(model, tokens, v, w):
    """Capture the exact frozen input, residual, output, and downstream context."""
    layer = model.model.layers[20]
    seen = {}
    def residual(mod, args):
        seen['residual'] = args[0]
    def dense(mod, args, y):
        h = args[0]
        phi = F.silu(mod.gate_proj(h)) * mod.up_proj(h)
        seen.update(y=y, p=F.linear(phi, v), b=(h @ w).unsqueeze(-1))
    def next_layer(mod, args, kwargs):
        seen['context'] = dict(kwargs)
        assert torch.equal(args[0], seen['residual'] + seen['y'])
    handles = [layer.post_attention_layernorm.register_forward_pre_hook(residual),
               layer.mlp.register_forward_hook(dense),
               model.model.layers[21].register_forward_pre_hook(next_layer, with_kwargs=True)]
    try:
        with torch.no_grad():
            loss, _ = objective(model, tokens, torch.float64)
    finally:
        for handle in handles:
            handle.remove()
    y = seen['y']
    residual = seen['residual']
    targets = tokens[:, 1:].reshape(-1)
    context = seen['context']
    assert context.get('past_key_values') is None and not context.get('use_cache', False)
    def from_output(y_out):
        h = residual + y_out
        for downstream in model.model.layers[21:]:
            h = downstream(h, **context)
        logits = model.lm_head(model.model.norm(h))
        assert logits.dtype == torch.float64
        value = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), targets)
        assert value.dtype == torch.float64
        return value
    assert all(seen[k].dtype == torch.float64 for k in ('p', 'b', 'y', 'residual'))
    return seen['p'], seen['b'], y, loss.item(), from_output


def accept_vector(reference, observed):
    error = (reference - observed).abs()
    return dict(max=error.max().item(), square=error.square().sum().item(),
                reference_max=reference.abs().max().item(),
                violations=int((error > (1e-15 + 1e-12 * reference.abs())).sum().item()))


def jvp_checks(p, b, x_value, u_value, analytic):
    x, u = p.new_tensor(x_value), p.new_tensor(u_value)
    jvp = torch.autograd.functional.jvp
    one = torch.ones_like(x)
    def first(u0):
        return jvp(lambda x0: routed(x0, u0, p, b), x, one, create_graph=True)[1]
    vectors = (routed(x, u, p, b), jvp(lambda x0: routed(x0, u, p, b), x, one)[1],
               jvp(lambda u0: routed(x, u0, p, b), u, one)[1], jvp(first, u, one)[1])
    return {key: accept_vector(a, b0) for key, a, b0 in
            zip(('d', 'Jx', 'Ju', 'mixed'), analytic, vectors)}


def scan_sequence(p, b, base, loss, x, u, joint=False, reverse_mixed=False):
    start = time.monotonic()
    analytic = chart(x, u, p, b)
    d, jx, ju, jet = analytic
    checks = jvp_checks(p, b, x, u, analytic)
    ld, hb = direct(lambda delta: loss(base + delta), p, b, x, u)
    t_direct = time.monotonic() - start
    leaf = (base + d).detach().requires_grad_()
    li = loss(leaf)
    g = torch.autograd.grad(li, leaf, create_graph=True)[0]
    directions = jx.detach(), ju.detach()
    def contraction(left, right, retain):
        hv = torch.autograd.grad(g, leaf, grad_outputs=right, retain_graph=retain)[0]
        return (left * hv).sum().item()
    pb = contraction(directions[1], directions[0], True)
    rev = contraction(directions[0], directions[1], False)
    jb = (g.detach() * jet).sum().item()
    t = p*b/4
    t_reverse = None
    if reverse_mixed:
        z = p.new_tensor(x, requires_grad=True)
        w = p.new_tensor(u, requires_grad=True)
        lr = loss(base + routed(z, w, p, b))
        du = torch.autograd.grad(lr, w, create_graph=True)[0]
        t_reverse = torch.autograd.grad(du, z)[0].item()
    vector = {key: val.square().sum().item() for key, val in
              zip(('d', 'Jx', 'Ju'), (d, jx, ju))}
    if joint:
        vector.update(Jx_over_a_minus_T=(jx/x-t).square().sum().item(),
                      Ju_over_a_minus_T=(ju/u-t).square().sum().item(),
                      Jx_minus_aT=(jx-x*t).square().sum().item(),
                      Ju_minus_aT=(ju-u*t).square().sum().item())
    return dict(loss_direct=ld.item(), loss_injected=li.item(), H_b=hb.item(),
                P_b=pb, P_b_reverse=rev, J_b=jb, reverse_mixed=t_reverse,
                max_abs_ub=(u*b).abs().max().item(), checks=checks,
                vector_squares=vector, coordinates=d.numel(),
                direct_plus_jvp_seconds=t_direct, seconds=time.monotonic()-start,
                dtypes=dict(analytic=str(d.dtype), injected_output=str(leaf.dtype),
                            output_gradient=str(g.dtype), CE=str(li.dtype), H_b=str(hb.dtype)))


def scalar_t(loss, base, t):
    z = t.new_zeros((), requires_grad=True)
    value = loss(base + z*t)
    first = torch.autograd.grad(value, z, create_graph=True)[0]
    return torch.autograd.grad(first, z)[0].item()


def origin_sequence(p, b, base, loss):
    t = p*b/4
    value, c0, c2, polar, sym, g, timings = injected(
        lambda delta: loss(base + delta), p, b, origin_coefficient=True)
    scal = scalar_t(loss, base, t)
    return dict(loss=value.item(), C0=c0.item(), C2=c2.item(), C2_scalar=scal,
                C2_polar=polar.item(), HVP_orientation=sym.item(),
                C2_scalar_minus_HVP=scal-c2.item(),
                D2_axis=(-(g*t*b.square()).sum()/4).item(), TT_hvp_seconds=timings[0])


class Trace(TorchDispatchMode):
    def __init__(self):
        self.tensor_dtypes = Counter()
        self.devices = Counter()
        self.lower_precision_ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(result):
            if isinstance(tensor, torch.Tensor):
                self.tensor_dtypes[str(tensor.dtype)] += 1
                self.devices[str(tensor.device)] += 1
                if tensor.is_floating_point() and tensor.dtype != torch.float64:
                    self.lower_precision_ops[str(func)] += 1
        return result


def mean(rows, key):
    return math.fsum(row[key] for row in rows) / len(rows)


def num_tol(a, b, absolute, relative):
    return absolute + relative*max(abs(a), abs(b))


def row_checks(row, t, axis=False):
    a, r = t['reconstruction_absolute'], t['reconstruction_relative']
    h, p, j, rev = (row[k] for k in ('H_b','P_b','J_b','P_b_reverse'))
    rec, ori = abs(h-(p+j)), abs(p-rev)
    recon_tol = a+r*max(abs(h),abs(p)+abs(j))
    orient_tol = num_tol(p,rev,a,r)
    return dict(reconstruction_error=rec, reconstruction_tolerance=recon_tol,
                orientation_error=ori, orientation_tolerance=orient_tol,
                reconstruction_pass=rec<=recon_tol, orientation_pass=ori<=orient_tol,
                loss_pass=abs(row['loss_direct']-row['loss_injected']) <=
                    num_tol(row['loss_direct'],row['loss_injected'],a,r),
                exact_axis_pass=(not axis or max(abs(p),abs(rev)) <= t['exact_axis_null_absolute']))


def aggregate(rows, state, tolerance):
    keys = ('loss_direct','loss_injected','H_b','P_b','P_b_reverse','J_b')
    entry = {k:mean(rows,k) for k in keys}
    entry.update(row_checks(entry,tolerance,state['exact_axis_null']))
    count = sum(row['coordinates'] for row in rows)
    for key in rows[0]['vector_squares']:
        entry[key+'_RMS'] = math.sqrt(math.fsum(row['vector_squares'][key] for row in rows)/count)
    for key in rows[0]['checks']:
        entry[key+'_JVP_max'] = max(row['checks'][key]['max'] for row in rows)
        entry[key+'_JVP_RMS'] = math.sqrt(math.fsum(row['checks'][key]['square'] for row in rows)/count)
        entry[key+'_JVP_violations'] = sum(row['checks'][key]['violations'] for row in rows)
    entry['max_abs_ub'] = max(row['max_abs_ub'] for row in rows)
    entry['sequence_count'] = len(rows)
    entry['seconds_summed'] = sum(row['seconds'] for row in rows)
    entry['dtypes'] = json.dumps(rows[0]['dtypes'],sort_keys=True)
    entry['JVP_pass'] = all(not entry[key+'_JVP_violations'] for key in rows[0]['checks'])
    entry['per_sequence_threshold_failures'] = sum(
        not all(v for k,v in row['checks_numeric'].items() if k.endswith('_pass'))
        for row in rows)
    entry['output_coordinates'] = count
    return entry


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)


def tests(path):
    from test_chart import run as e55_tests
    truth = e55_tests()
    results = []
    p = torch.tensor([[2., -1.], [1., 3.]], dtype=torch.float64)
    b = torch.tensor([[1.], [-2.]], dtype=torch.float64)
    t, y = p*b/4, torch.zeros_like(p)
    gate = dict(reconstruction_absolute=2.7755575615628914e-16,
                reconstruction_relative=4.106423817345849e-13,
                exact_axis_null_absolute=1.0516761073109393e-16)
    for name, diag in [('positive', [-1., 2., -3., 4.]),
                       ('negative',[1., -2., 3., -4.]), ('linear',[0.]*4)]:
        diagonal = p.new_tensor(diag)
        def loss(z):
            return (2*t*z).sum() + (diagonal*z.flatten().square()).sum()/2
        measured = origin_sequence(p,b,y,loss)
        expected = (diagonal*t.flatten().square()).sum().item()
        assert measured['C2'] == measured['C2_scalar'] == measured['C2_polar'] == expected
        assert measured['C2'] == truth['cases'][name]['C2']
        for x,u in [(0.,0.),(.19,.19),(-.19,-.19),(.19,0.),(0.,.19)]:
            r = scan_sequence(p,b,y,loss,x,u,x==u and x!=0)
            q = row_checks(r,gate,x==0 or u==0)
            assert all(val for key,val in q.items() if key.endswith('_pass'))
            assert all(not check['violations'] for check in r['checks'].values())
            if u == 0.:
                assert r['J_b'] == measured['C0']
            results.append(dict(case=name,x=x,u=u,observed=r,qa=q))
        for key in ('P_b','J_b','H_b','loss_injected'):
            assert abs(results[-4]['observed'][key]-results[-3]['observed'][key]) < 1e-13
    write(path,dict(status='PASS',scope='synthetic actual E56 functions',cases=results))


def scan(args):
    global ROOT, BINDING
    setup()
    ROOT=args.output
    ROOT.mkdir(parents=True,exist_ok=True)
    BINDING=ROOT/'inputs.json'
    candidate_path=HERE/'protocol.json'
    candidate=json.loads(candidate_path.read_text())
    binding=input_binding()
    write(BINDING, {k:(dict(v, path=Path(v['path']).name) if isinstance(v,dict) and 'path' in v
                      else Path(v).name if k=='model_dir' else v) for k,v in binding.items()})
    deadline = args.deadline
    private = args.private
    private.mkdir(exist_ok=True,mode=0o700)
    tolerance = candidate['proposed_numerical_tolerances']
    states = candidate['states']
    assert len({(s['x'],s['u']) for s in states}) == 31
    rows = [dict(state_id=i,**{k:s[k] for k in ('path','q','sign','x','u')}, status='NOT_RUN')
            for i,s in enumerate(states)]
    csv_write(ROOT/'SCAN_STATES.csv',rows)
    start = time.monotonic()
    qa = dict(status='STOP', completed_states=0, sealed=False)
    try:
        tests(ROOT/'TEST_RESULTS.json')
        ids,s1,u,v = load_verified(binding)
        pair_pins = {
            'u1_array_sha256': '9d50dcc90152a0a1e62478feff2f547e37375a2ce6c2ffe46485286e8d322d05',
            'v1_array_sha256': '1de6835b7ffe801d9ea7246374db3bdfbc0983316c85e8839f9a318910b6d9c4',
        }
        dig = lambda t: hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
        assert dig(u) == pair_pins['u1_array_sha256'] and dig(v) == pair_pins['v1_array_sha256']
        assert ids.shape == (32,256)
        vnorm, unorm = v.double().norm(), u.double().norm()
        v,w = v.double()/vnorm, -u.double()/unorm
        model = load_model(binding,torch.float64)
        trace = Trace()
        with trace:
            first = capture(model,ids[:1],v,w)
            sample_origin = origin_sequence(first[0],first[1],first[2],first[4])
            scan_sequence(first[0],first[1],first[2],first[4],0.,0.)
        assert not trace.lower_precision_ops and set(trace.devices)=={'cpu'}
        print('Captured dtype trace and origin sequence',flush=True)
        bank = [first]
        for i in range(1,32):
            bank.append(capture(model,ids[i:i+1],v,w))
            budget(deadline)
        origin_rows = []
        for i,(p,b,y,orig_loss,loss) in enumerate(bank):
            r = sample_origin if i == 0 else origin_sequence(p,b,y,loss)
            r.update(sequence=i, C2_abs_discrepancy=abs(r['C2_scalar_minus_HVP']),
                     full_model_origin_loss=orig_loss,
                     full_to_split_loss_error=abs(orig_loss-r['loss']),
                     max_abs_b=b.abs().max().item(), T_sq=(p*b/4).square().sum().item(),
                     output_coordinates=y.numel())
            origin_rows.append(r)
            budget(deadline)
        origin_file = private/'origin_sequences.json'
        write(origin_file,origin_rows)
        c0,c2,c2_scalar,c2_polar,d2 = [mean(origin_rows,k) for k in
                                      ('C0','C2','C2_scalar','C2_polar','D2_axis')]
        observed = candidate['scales']
        ctols = {k: 10*observed[k+'_abs_observed'] + 1e-12*abs(candidate[k])
                 for k in ('C0','C2')}
        origin_errors = dict(C0_vs_target=abs(c0-candidate['C0']),
                             C2_vs_target=abs(c2-candidate['C2']),
                             C2_scalar_vs_HVP=abs(c2_scalar-c2),
                             C2_polar_vs_HVP=abs(c2_polar-c2),
                             C2_orientation_bank=abs(mean(origin_rows,'HVP_orientation')))
        for r in origin_rows:
            r['C2_scalar_check_pass'] = abs(r['C2_scalar_minus_HVP']) <= (
                tolerance['reconstruction_absolute'] + tolerance['reconstruction_relative'] *
                max(abs(r['C2_scalar']),abs(r['C2'])))
        write(origin_file,origin_rows)
        origin_pass = (origin_errors['C0_vs_target'] <= ctols['C0'] and
                       max(v for k,v in origin_errors.items() if k.startswith('C2')) <= ctols['C2'] and
                       all(r['C2_scalar_check_pass'] for r in origin_rows) and
                       all(r['full_to_split_loss_error'] <= num_tol(r['full_model_origin_loss'],
                           r['loss'],tolerance['reconstruction_absolute'],
                           tolerance['reconstruction_relative']) for r in origin_rows))
        origin = dict(status='PASS' if origin_pass else 'STOP',
                      C0=c0,C2=c2,C2_scalar=c2_scalar,C2_polarization=c2_polar,
                      D2_axis=d2,D2_joint=d2+c2,origin_loss=mean(origin_rows,'loss'),
                      errors=origin_errors,tolerances=ctols, per_sequence=origin_rows,
                      private_origin_contractions_sha256=sha(origin_file),sequence_count=32,
                      targets_per_sequence=255, normalizer='mean over tokens per sequence, then one mean across 32 sequences',
                      archived_s1=s1.item(), archived_vector_norms=[vnorm.item(),unorm.item()],
                      normalized_vector_norms=[v.norm().item(),w.norm().item()],
                      archived_direction_hashes={k:pair_pins[k+'_array_sha256'] for k in ('u1','v1')},
                      fixed_direction_hashes={'V':dig(v),'W':dig(w)},
                      max_abs_b=max(r['max_abs_b'] for r in origin_rows),
                      T_RMS=math.sqrt(sum(r['T_sq'] for r in origin_rows)/sum(r['output_coordinates'] for r in origin_rows)),
                      dtype_trace=dict(tensor_dtypes=trace.tensor_dtypes,devices=trace.devices,
                                       lower_precision_ops=trace.lower_precision_ops),
                      source_binding_sha256=sha(BINDING), scan_script_sha256=sha(Path(__file__)),
                      origin_elapsed_seconds=time.monotonic()-start)
        write(ROOT/'ORIGIN_PREDICTION.json',origin)
        if not origin_pass:
            raise RuntimeError('INDEPENDENT_ORIGIN_GATE_FAILED')
        code = {p.name:sha(p) for p in sorted(HERE.glob('*.py'))}
        frozen = dict(original_seal=candidate, original_seal_sha256=sha(candidate_path),
                      actual_scan_seal=True, ordered_state_count=31,
                      execution_origin_prediction=origin, origin_prediction_sha256=sha(ROOT/'ORIGIN_PREDICTION.json'),
                      source_binding_sha256=sha(BINDING), script_hashes=code,
                      use_of_split='layer-20 frozen residual plus supplied MLP output; captured exact native kwargs for tail 21..29',
                      finite_amplitude_evaluations_before_seal=0, sealed_unix_time=time.time(),
                      jet_contrast_floor_rule='max of paired per-sequence numerical jet consistency and expert-axis origin repeat',
                      p_resolution_rule='measured and predicted |P_b| exceed 10 times max of origin floor and measured orientation discrepancy, and numerical checks pass')
        write(ROOT/'SEALED_PROTOCOL.json',frozen)
        qa.update(sealed=True,execution_seal_sha256=sha(ROOT/'SEALED_PROTOCOL.json'))
        assert sha(Path(__file__))==code[Path(__file__).name]
        print('Execution seal written; origin C0/C2/scalar/D2',c0,c2,c2_scalar,d2,flush=True)
        for i,state in enumerate(states):
            rrows=[]
            pre=time.monotonic()
            try:
                for j,(p,b,y,_,loss) in enumerate(bank):
                    budget(deadline)
                    r=scan_sequence(p,b,y,loss,state['x'],state['u'],state['path']=='joint')
                    r.update(sequence=j,checks_numeric=row_checks(r,tolerance,state['exact_axis_null']))
                    rrows.append(r)
                a=aggregate(rrows,state,tolerance)
                rows[i].update(a,status='COMPLETE',wall_seconds=time.monotonic()-pre,
                               peak_RSS_bytes=budget(deadline))
                qa['completed_states']+=1
            except BaseException as e:
                rows[i].update(status='FAILED',error=f'{type(e).__name__}: {e}',sequence_count=len(rrows))
                raise
            finally:
                file=private/f'static_{i:02}.json'
                write(file,rrows)
                rows[i]['per_sequence_sha256']=sha(file)
                csv_write(ROOT/'SCAN_STATES.csv',rows)
            print(f'[{i+1:02}/31] {state["path"]} q={state["q"]} sign={state["sign"]:+d} '
                  f'P={a["P_b"]:.9g} J={a["J_b"]:.9g} time={rows[i]["wall_seconds"]:.1f}s '
                  f'RSS={rows[i]["peak_RSS_bytes"]/2**30:.2f}GiB',flush=True)
        qa['status']='MEASUREMENTS_COMPLETE'
    except BaseException as e:
        qa['error']=f'{type(e).__name__}: {e}'
        traceback.print_exc()
        raise
    finally:
        qa.update(elapsed_seconds=time.monotonic()-start,
                  peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  finite_amplitude_states_completed=sum(r['status']=='COMPLETE' and r['q']!=0 for r in rows))
        write(ROOT/'SCAN_QA.json',qa)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('private',type=Path)
    parser.add_argument('deadline',type=float)
    scan(parser.parse_args())
