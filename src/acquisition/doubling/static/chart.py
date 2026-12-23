"""E55 chart and independently differentiated loss paths."""
import torch


def chart(x, u, p, b):
    t = u * b
    psi = 0.5 * torch.tanh(t / 2)
    psi_prime = 0.25 / torch.cosh(t / 2).square()
    mixed = p * b * psi_prime
    return x * p * psi, p * psi, x * mixed, mixed


def routed(x, u, p, b):
    c = p.new_tensor([0.5, 0.5, -0.5, -0.5])
    return (torch.softmax(u * b * c, dim=-1) * c).sum(-1, keepdim=True) * (x * p)


def direct(loss, p, b, x_value=0, u_value=0):
    x = p.new_tensor(float(x_value), requires_grad=True)
    u = p.new_tensor(float(u_value), requires_grad=True)
    value = loss(routed(x, u, p, b))
    gx = torch.autograd.grad(value, x, create_graph=True)[0]
    return value.detach(), torch.autograd.grad(gx, u)[0].detach()


def injected(loss, p, b, x=0, u=0, origin_coefficient=False):
    d, jx, ju, mixed = chart(x, u, p, b)
    y = d.detach().requires_grad_()
    value = loss(y)
    g = torch.autograd.grad(value, y, create_graph=True)[0]
    elapsed = []
    from time import perf_counter
    if origin_coefficient:
        # Independent offset covectors recover the same T^T H T via
        # polarization against an auxiliary fixed output vector.
        t = p * b / 4
        auxiliary = torch.roll(t.flatten(), 1).reshape_as(t)
        jx, ju = t, t + auxiliary
    def contract(left, right, retain_graph):
        before = perf_counter()
        hv = torch.autograd.grad(g, y, grad_outputs=right.detach(),
                                 retain_graph=retain_graph)[0]
        result = (left.detach() * hv).sum().detach()
        elapsed.append(perf_counter() - before)
        return result
    if origin_coefficient:
        coefficient = contract(jx, jx, True)
        cross_a = contract(ju, jx, True)
        cross_b = contract(jx, ju, True)
        auxiliary_term = contract(jx, auxiliary, False)
        return (value.detach(), (g * mixed).sum().detach(), coefficient,
                cross_b - auxiliary_term, cross_a - cross_b,
                g.detach(), elapsed)
    pb = contract(ju, jx, True)
    reverse = contract(jx, ju, False)
    return value.detach(), (g * mixed).sum().detach(), pb, reverse


def output_ad_errors(p, b, x_value, u_value):
    x = p.new_tensor(float(x_value), requires_grad=True)
    u = p.new_tensor(float(u_value), requires_grad=True)
    d, jx, ju, mixed = chart(x, u, p, b)
    f = routed(x, u, p, b)
    def fun(x0, u0):
        return routed(x0, u0, p, b)
    jac_x, jac_u = torch.autograd.functional.jacobian(fun, (x, u))
    jet = torch.autograd.functional.jacobian(
        lambda u0: torch.autograd.functional.jacobian(
            lambda x0: fun(x0, u0), x, create_graph=True), u)
    return [(a - z).abs().max().item()
            for a, z in zip((d, jx, ju, mixed), (f, jac_x, jac_u, jet))]
