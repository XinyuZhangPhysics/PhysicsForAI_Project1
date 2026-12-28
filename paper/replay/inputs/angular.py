from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
raw = np.loadtxt(root/'angular_inputs.csv', delimiter=',', skiprows=1)
stationary = np.loadtxt(root/'stationary.csv', delimiter=',', skiprows=1)
h, _, q, _, _ = np.loadtxt(root/'contractions.csv', delimiter=',', skiprows=1).mean(axis=0)
steps = np.array([.04, .02, .01, .005, .001])
assert raw.shape == (960, 9) and np.isfinite(raw).all()
assert stationary.shape == (3, 5)
records = raw.reshape(3, 32, 2, 5, 9)
np.testing.assert_equal(records[..., 0], np.broadcast_to(stationary[:, 0, None, None, None], records.shape[:-1]))
np.testing.assert_equal(records[..., 1], np.broadcast_to(np.arange(32)[None,:,None,None], records.shape[:-1]))
np.testing.assert_equal(records[..., 2], np.broadcast_to(np.array([1, -1])[None,None,:,None], records.shape[:-1]))
np.testing.assert_equal(records[..., 3], np.broadcast_to(steps, records.shape[:-1]))
assert np.max(abs(raw[:,4]-raw[:,5])) <= 2e-11
assert np.max(abs(raw[:,7])) <= 1e-11 and np.max(abs(raw[:,6]-raw[:,8])) <= 1e-11
K = records[..., 4:6].sum(axis=-1).mean(axis=1) / steps**2
fourth = (4*K[:,:,1:4] - K[:,:,:3])/3
primary = fourth[:,:,1]
ref = records[:,:,:,0,6].mean(axis=1)
A = np.sqrt(h/2)*stationary[:,1]*stationary[:,2]
def recover(curvature):
    return (curvature[:,0] - curvature[:,1])/(6*A**3)
ang = recover(primary)
derivative = recover(ref)
checks = np.column_stack([recover(fourth[:,:,i]) for i in [0,2]])
small = recover(K[:,:,-1])
sensitivity = np.max(abs(checks/ang[:,None]-1),axis=1)
assert np.max(abs(ang/derivative-1)) < 2e-8
assert np.max(sensitivity) < 2e-7
np.testing.assert_allclose(ang, [8.84696176,8.78341484,8.65524477], atol=1e-8,rtol=0)
token = np.full(3, q/(8*h**1.5))
out = np.column_stack((stationary[:,0], A, primary, ang, derivative, token, 100*(ang/token-1), checks, sensitivity, small, small/derivative-1))
header = 'epsilon,A,Lpp_plus,Lpp_minus,R3_angle,R3_derivative,R3_token,percent_difference,R3_coarse_pair,R3_fine_pair,step_sensitivity,R3_at_0p001,small_step_relative_error'
np.savetxt(root/'angular.csv',out,header=header,comments='',delimiter=',',fmt='%.16g')
print(header)
print(out)
