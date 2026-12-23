"""Evaluate the frozen chart and primary held-out partition."""
import sys
import numpy as np
import torch

import engine
from deterministic_index import install
from runtime_config import O, put, R


def scalar_approximation(h):
    def sqrt(m):
        eigenvalues, eigenvectors = np.linalg.eigh(m)
        return (eigenvectors*np.sqrt(eigenvalues))@eigenvectors.T

    X, U = sqrt(h[:6,:6]), sqrt(h[6:,6:])
    k = np.linalg.solve(U,h[6:,:6])@np.linalg.inv(X)
    b = np.trace(k)/6 * U@X
    return np.block([[h[:6,:6],b.T],[b,h[6:,6:]]])


def main(family):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    install(engine)
    head,norm = engine.load_suffix()
    source = engine.load_chunks('A')
    _,_,H,_ = engine.measure(source,np.zeros(12),head,norm,hessian=True)
    h = (H+H.T)/2
    reference = np.loadtxt(R/'reference_hessian.tsv')
    np.testing.assert_allclose(h,reference,rtol=1e-5,atol=1e-7)
    np.savetxt(O/'hessian.tsv',h)
    if family in ('coupling','steps'):
        return
    heldout = engine.load_chunks('B')
    _,g0,_,_ = engine.measure(heldout,np.zeros(12),head,norm)
    states = np.array([sign*.02*d for d in engine.D for sign in (-1,1)])
    responses = np.array([engine.measure(heldout,z,head,norm)[1]-g0 for z in states])
    assert states.shape == responses.shape == (24,12)
    full,scalar = (float(np.linalg.norm(responses-states@matrix.T)/np.linalg.norm(responses))
                   for matrix in (h,scalar_approximation(h)))
    # Same reference assertion as the offline primary partition.
    np.savez(O/'responses.npz',states=states,responses=responses,gradient_at_origin=g0)
    put('primary_partition.json',dict(full=full,scalar=scalar,states=len(states)))
    np.testing.assert_allclose([full,scalar],[.10345120236,.10316930143],atol=2e-10,rtol=0)


if __name__ == '__main__':
    main(sys.argv[1])
