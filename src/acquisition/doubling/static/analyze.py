"""Evaluate the prescribed static numerical checks and prospective comparisons."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def write(path, result):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(private):
    qa=load(OUT/'SCAN_QA.json')
    if qa['status'] not in ('MEASUREMENTS_COMPLETE','COMPLETE','STOP_NUMERIC_QA'):
        return
    sealed=load(OUT/'SEALED_PROTOCOL.json')
    assert sha(OUT/'SEALED_PROTOCOL.json')==qa['execution_seal_sha256']
    assert sha(OUT/'ORIGIN_PREDICTION.json')==sealed['origin_prediction_sha256']
    for name,pin in sealed['script_hashes'].items():
        assert sha(HERE/name)==pin,name
    t=sealed['original_seal']['proposed_numerical_tolerances']
    o=sealed['execution_origin_prediction']
    absolute,relative=t['reconstruction_absolute'],t['reconstruction_relative']
    origin_floor=sealed['original_seal']['scales']['P_b_abs_candidate']
    floor_multiplier=t['coefficient_signal_floor_multiplier']
    with (OUT/'SCAN_STATES.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==31 and all(r['status']=='COMPLETE' for r in rows)
    numeric=['loss_direct','loss_injected','P_b','P_b_reverse','H_b','J_b',
             'orientation_error','reconstruction_error','d_JVP_max','d_RMS']
    for i,(r,state) in enumerate(zip(rows,sealed['original_seal']['states'])):
        assert int(r['state_id'])==i
        for key in ('q','x','u','sign'):
            assert float(r[key])==state[key]
        assert r['path']==state['path']
        for key in numeric:
            r[key]=float(r[key])
        r['q']=float(r['q'])
        r['sign']=int(r['sign'])
        seqfile=private/f'static_{i:02}.json'
        assert sha(seqfile)==r['per_sequence_sha256']
    document={int(r['state_id']):load(private/f"static_{int(r['state_id']):02}.json") for r in rows}
    for seq in document.values():
        assert [s['sequence'] for s in seq]==list(range(32))
    indexed={(r['path'],r['q'],r['sign']):r for r in rows}
    per_sequence_summary=[]
    failures=[]
    def numeric_ok(ref, result, scale):
        return abs(ref-result) <= absolute+relative*scale
    origin_by_sequence={p['sequence']:p['C0'] for p in o['per_sequence']}
    for r in rows:
        i=int(r['state_id'])
        bank_pass={k:r[k]=='True' for k in
                   ('reconstruction_pass','orientation_pass','loss_pass','exact_axis_pass','JVP_pass')}
        per_sequence_errors=[dict(sequence=s['sequence'],
                                  failed=[k for k,v in s['checks_numeric'].items()
                                          if k.endswith('_pass') and not v],
                                  vector_failures={k:v['violations'] for k,v in s['checks'].items() if v['violations']})
                             for s in document[i]]
        if r['path'] in ('origin','expert_only'):
            for sequence,problem in zip(document[i],per_sequence_errors):
                jet=sequence['J_b']
                ref=origin_by_sequence[sequence['sequence']]
                if not numeric_ok(jet,ref,max(abs(jet),abs(ref))):
                    problem['failed'].append('expert_origin_jet')
        exceptions=[a for a in per_sequence_errors if a['failed'] or a['vector_failures']]
        per_sequence_summary.append(dict(state_id=i,
            max_sequence_reconstruction=max(s['checks_numeric']['reconstruction_error'] for s in document[i]),
            max_sequence_HVP_orientation=max(s['checks_numeric']['orientation_error'] for s in document[i]),
            max_sequence_direct_loss_difference=max(abs(s['loss_direct']-s['loss_injected']) for s in document[i]),
            exceptions=exceptions,digest=r['per_sequence_sha256']))
        if r['path'] in ('origin','expert_only'):
            bank_pass['expert_origin_jet']=numeric_ok(r['J_b'],o['C0'],max(abs(r['J_b']),abs(o['C0'])))
        if not all(bank_pass.values()) or exceptions:
            failures.append(dict(state_id=i,failed=[k for k,v in bank_pass.items() if not v],sequence_failures=exceptions))
        r['implementation_pass']=all(bank_pass.values()) and not exceptions
    pairs=[]
    for (path,q,sign),n in indexed.items():
        if sign!=-1:
            continue
        p=indexed[path,q,1]
        hscale=max(abs(n['H_b']),abs(p['H_b']),abs(n['P_b'])+abs(n['J_b']),abs(p['P_b'])+abs(p['J_b']))
        pscale=max(abs(n['P_b']),abs(p['P_b']))
        checks={k:numeric_ok(n[k],p[k],hscale if k!='P_b' else pscale) for k in ('H_b','J_b','P_b')}
        # Tanh chart is exactly even under simultaneous reflection. The two
        # measured elementwise JVP errors bound explicit softmax output parity.
        pidx,nidx=int(p['state_id']),int(n['state_id'])
        vector_bound=max(a['checks']['d']['max']+b['checks']['d']['max']
                         for a,b in zip(document[pidx],document[nidx]))
        checks['explicit_displacement_parity_bound']=p['JVP_pass']=='True' and n['JVP_pass']=='True'
        sign_exceptions=[]
        for left,right in zip(document[nidx],document[pidx]):
            hs=max(abs(left['H_b']),abs(right['H_b']),abs(left['P_b'])+abs(left['J_b']),abs(right['P_b'])+abs(right['J_b']))
            ps=max(abs(left['P_b']),abs(right['P_b']))
            invalid=[key for key in ('H_b','J_b','P_b') if not numeric_ok(left[key],right[key],ps if key=='P_b' else hs)]
            if invalid:
                sign_exceptions.append(dict(sequence=left['sequence'],failed=invalid))
        if not all(checks.values()) or sign_exceptions:
            failures.append(dict(pair=[nidx,pidx],failed=[k for k,v in checks.items() if not v],
                                 per_sequence_parity_exceptions=sign_exceptions))
        pairs.append(dict(path=path,q=q,numeric_checks=checks,per_sequence_parity_exceptions=sign_exceptions,
                          H_delta=p['H_b']-n['H_b'],J_delta=p['J_b']-n['J_b'],P_delta=p['P_b']-n['P_b'],
                          displacement_RMS_delta=p['d_RMS']-n['d_RMS'],
                          explicit_output_elementwise_parity_error_upper_bound=vector_bound))
    origins = {r['sequence']:r['C0'] for r in o['per_sequence']}
    repeat=max(abs(s['J_b']-origins[s['sequence']]) for r in rows
               if r['path'] in ('origin','expert_only') for s in document[int(r['state_id'])])
    repeated_sign_jet=max(abs(a['J_b']-b['J_b']) for r in rows if r['sign']==-1
                          for a,b in zip(document[int(r['state_id'])],
                              document[int(indexed[r['path'],r['q'],1]['state_id'])]))
    jet_independent=max(abs(s['J_b']-(s['H_b']-s['P_b']))
                        for bank in document.values() for s in bank)
    jet_base_floor=max(repeat,repeated_sign_jet,jet_independent,math.ulp(o['C0']))
    contrast_floor=2*jet_base_floor
    joint=[]
    for r in rows:
        if r['path']!='joint':
            continue
        a=float(r['x'])
        a2=a*a
        pred=a2*o['C2']
        pb=r['P_b']
        router=indexed['router_only',r['q'],r['sign']]
        dj=r['J_b']-router['J_b']
        dh=r['H_b']-router['H_b']
        errfloor=max(origin_floor,r['orientation_error'], r['reconstruction_error'])
        flag=(r['implementation_pass'] and min(abs(pred),abs(pb))>floor_multiplier*errfloor)
        entry=dict(state_id=int(r['state_id']),q=r['q'],sign=r['sign'],a=a,
                   P_b=pb,P_b_predicted=pred,P_b_div_a2=pb/a2,P_b_residual=pb-pred,
                   relative_coefficient_error=(pb-pred)/pred,
                   orientation_error=r['orientation_error'],reconstruction_error=r['reconstruction_error'],
                   P_absolute_floor=errfloor, P_measured_signal_to_floor=abs(pb)/errfloor,
                   coefficient_resolved=flag, sign_matches_origin_prediction=math.copysign(1.,pb)==math.copysign(1.,pred) if pb!=0. else False, max_abs_ub=float(r['max_abs_ub']),
                   Jx_over_a_minus_T_RMS=float(r['Jx_over_a_minus_T_RMS']),
                   Ju_over_a_minus_T_RMS=float(r['Ju_over_a_minus_T_RMS']),
                   router_jet_change=router['J_b']-o['C0'],joint_jet_change=r['J_b']-o['C0'],
                   router_jet_change_div_a2=(router['J_b']-o['C0'])/a2,
                   joint_jet_change_div_a2=(r['J_b']-o['C0'])/a2,
                   router_jet_prediction_residual=router['J_b']-o['C0']-a2*o['D2_axis'],
                   joint_jet_prediction_residual=r['J_b']-o['C0']-a2*o['D2_joint'],
                   D_J=dj,D_H=dh,D_J_div_a2=dj/a2,D_H_div_a2=dh/a2,
                   D_J_minus_prediction=dj-a2*o['C2'],D_H_minus_prediction=dh-2*a2*o['C2'],
                   D_J_signal_to_floor=abs(dj)/contrast_floor,D_H_signal_to_floor=abs(dh)/contrast_floor,
                   D_J_exceeds_reported_floor=abs(dj)>contrast_floor,
                   D_H_exceeds_reported_floor=abs(dh)>contrast_floor)
        joint.append(entry)
    slopes=[]
    for sign in (-1,1):
        points=[r for r in joint if r['sign']==sign and r['coefficient_resolved']]
        slope=float(np.polyfit(np.log([abs(p['a']) for p in points]),
                               np.log([abs(p['P_b']) for p in points]),1)[0]) if len(points)>=3 else None
        slopes.append(dict(sign=sign,slope=slope,scope=('all five predesignated' if len(points)==5 else 'descriptive resolved subset'),
                           q=[p['q'] for p in points]))
    with (OUT/'SCAN_COMPARISONS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(joint[0]));w.writeheader();w.writerows(joint)
    qa.update(status='COMPLETE' if not failures else 'STOP_NUMERIC_QA',
              implementation_gate_pass=not failures,numeric_failures=failures,
              axis_and_sign_pairs=pairs,per_sequence_summary=per_sequence_summary,joint=joint,slopes=slopes,
              jet_cancellation_floor=dict(expert_origin_repeat_max=repeat,matched_sign_repeat_max=repeated_sign_jet,
                    independent_jet_consistency_max=jet_independent,single_state_floor=jet_base_floor,
                    difference_floor=contrast_floor,
                    method='Measured numerical diagnostics scaled to two operands. J always measured by independent g dot f_xu.'),
              finite_amplitude_resolution_is_empirical_QA_not_an_error_bound=True,
              science_acceptance='UNADJUDICATED',
              sequence_locator='static_00.json through static_30.json')
    write(OUT/'SCAN_QA.json',qa)
    print('STATIC_QA',qa['status'],len(failures),'resolved',sum(r['coefficient_resolved'] for r in joint))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('output',type=Path)
    a.add_argument('private',type=Path)
    args=a.parse_args()
    OUT=args.output
    analyze(args.private)
    if not load(OUT/'SCAN_QA.json')['implementation_gate_pass']:
        raise SystemExit(1)
