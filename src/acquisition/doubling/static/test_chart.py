import json
import sys

import torch

from chart import chart, direct, injected, output_ad_errors


def run():
    dtype = torch.float64
    p = torch.tensor([[2., -1.], [1., 3.]], dtype=dtype)
    b = torch.tensor([[1.], [-2.]], dtype=dtype)
    t = p * b / 4
    v = torch.tensor([1., 0.], dtype=dtype)
    raw_u = torch.tensor([-1., 0.], dtype=dtype)
    archived_c = torch.diag(torch.tensor([-2., 1.], dtype=dtype))
    assert torch.equal(archived_c @ v, 2 * raw_u)
    assert torch.equal(archived_c.T @ raw_u, 2 * v)
    assert ((-raw_u) @ (-archived_c) @ v).item() == 2
    result = {'scope': 'SYNTHETIC_ONLY', 'dtype': str(dtype),
              'archived_C_sign_fixture': 'PASS', 'cases': {}}
    for name, diagonal in [('positive', [-1., 2., -3., 4.]),
                           ('negative', [1., -2., 3., -4.]),
                           ('linear', [0., 0., 0., 0.])]:
        diag = torch.tensor(diagonal, dtype=dtype)
        def loss(y):
            return (2 * t * y).sum() + 0.5 * (diag * y.flatten().square()).sum()
        _, c0, c2, c2_rev, symmetry, _, _ = injected(
            loss, p, b, origin_coefficient=True)
        assert c0 == (2 * t.square()).sum()
        assert c2 == (diag * t.flatten().square()).sum()
        assert (c2 > 0 if name == 'positive' else c2 < 0 if name == 'negative' else c2 == 0)
        assert c2 == c2_rev and symmetry == 0
        rows = []
        for x, u in [(0, 0), (.19, .19), (-.19, -.19), (.19, 0), (0, .19)]:
            _, hb = direct(loss, p, b, x, u)
            _, jet, pb, pb_rev = injected(loss, p, b, x, u)
            vector_errors = output_ad_errors(p, b, x, u)
            reconstruction = abs(float(hb - (jet + pb)))
            orientation = abs(float(pb - pb_rev))
            assert max(*vector_errors, reconstruction, orientation) < 1e-13
            if x == 0 or u == 0:
                assert pb == 0 and pb_rev == 0
            if u == 0:
                assert jet == c0
            rows.append(dict(x=x, u=u, H_b=hb.item(), P_b=pb.item(), J_b=jet.item(),
                             vector_errors=vector_errors, reconstruction=reconstruction,
                             reverse_hvp_error=orientation))
        for key in ('P_b', 'J_b', 'H_b'):
            assert abs(rows[1][key] - rows[2][key]) < 1e-13
        result['cases'][name] = dict(C0=c0.item(), C2=c2.item(), rows=rows)
    result['status'] = 'PASS'
    return result


if __name__ == '__main__':
    with open(sys.argv[1], 'w') as f:
        json.dump(run(), f, indent=2, allow_nan=False)
        f.write('\n')
    print('Synthetic float64 chart checks passed')
