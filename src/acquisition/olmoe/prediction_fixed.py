"""Measure the frozen held-out finite perturbations with baseline top-k membership."""
import json
from pathlib import Path

import numpy as np
import torch

import engine
from deterministic_index import install
from fixed_membership import install as install_fixed
from runtime_config import O


def main():
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    install(engine)
    install_fixed(engine)
    engine.suffix=engine.suffix_fixed_membership
    engine.aux=engine.aux_fixed_membership
    head,norm=engine.load_suffix()

    def measure(chunks,z,hessian=False):
        return engine.measure(chunks,z,head,norm,hessian=hessian)

    zero=np.zeros(12)
    source=engine.load_chunks('A')
    first,repeat=[measure(source,zero,hessian=True)[2] for _ in range(2)]
    assert np.array_equal(first,repeat)
    h=(first+first.T)/2
    del source
    heldout=engine.load_chunks('B')
    _,g0,_,_=measure(heldout,zero)
    states=np.array([sign*a*d for a in (.01,.02,.04) for d in engine.D for sign in (-1,1)])
    gradients=[]
    for i,z in enumerate(states,1):
        gradients.append(measure(heldout,z)[1])
        if i%12==0:print('fixed-membership states',i,'/',len(states),flush=True)
    response=np.asarray(gradients)-g0
    O.mkdir(parents=True,exist_ok=True)
    np.savez(O/'fixed_responses.npz',hessian=h,hessian_raw=first,hessian_repeat=repeat,
             states=states,gradients=gradients,responses=response,baseline=g0)

    reference=Path(__file__).resolve().parents[3]/'experiments/olmoe/prediction/data/fixed.json'
    archived=json.loads(reference.read_text())
    full=np.array(archived['H_fixed'])
    ratios={}
    for a,(lo,hi) in zip((.01,.02,.04),((0,24),(24,48),(48,72)),strict=True):
        z,y=states[lo:hi],response[lo:hi]
        stats=archived['amplitudes'][str(a)]
        ratios[str(a)]=dict(relative_residual=float(np.linalg.norm(y-z@h.T)/np.linalg.norm(y)),
            max_ytz_delta=float(np.max(np.abs(y.T@z-stats['YTZ']))),
            yty_delta=float(np.sum(y*y)-stats['YTY']))
    result=dict(archive_hessian_relative_delta=float(np.linalg.norm(h-full)/np.linalg.norm(full)),
                amplitude_results=ratios)
    (O/'fixed_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
