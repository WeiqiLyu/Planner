import torch
from torch.autograd import Function, Variable

import operator


def generate_rand(a,b, size):
    return torch.rand(size,dtype=torch.float64) * (b - a) + a

def bdiag(d):
    assert d.ndimension() == 2
    nBatch, sz = d.size()
    dtype = d.type() if not isinstance(d, Variable) else d.data.type()
    D = torch.zeros(nBatch, sz, sz).type(dtype)
    I = torch.eye(sz).repeat(nBatch, 1, 1).type(dtype).byte()
    D[I] = d.view(-1)
    return D


def bger(x, y):
    return x.unsqueeze(2).bmm(y.unsqueeze(1))


def bmv(X, y):
    return X.bmm(y.unsqueeze(2)).squeeze(2)


def bquad(x, Q):
    return x.unsqueeze(1).bmm(Q).bmm(x.unsqueeze(2)).squeeze(1).squeeze(1)


def bdot(x, y):
    return torch.bmm(x.unsqueeze(1), y.unsqueeze(2)).squeeze(1).squeeze(1)


def eclamp(x, lower, upper):
    # In-place!!
    if type(lower) == type(x):
        assert x.size() == lower.size()

    if type(upper) == type(x):
        assert x.size() == upper.size()

    I = x < lower
    x[I] = lower[I] if not isinstance(lower, float) else lower

    I = x > upper
    x[I] = upper[I] if not isinstance(upper, float) else upper

    return x


def get_data_maybe(x):
    return x if not isinstance(x, Variable) else x.data


_seen_tables = []
def table_log(tag, d):
    # TODO: There's probably a better way to handle formatting here,
    # or a better way altogether to replace this quick hack.
    global _seen_tables

    def print_row(r):
        print('| ' + ' | '.join(r) + ' |')

    if tag not in _seen_tables:
        print_row(map(operator.itemgetter(0), d))
        _seen_tables.append(tag)

    s = []
    for di in d:
        assert len(di) in [2,3]
        if len(di) == 3:
            e, fmt = di[1:]
            s.append(fmt.format(e))
        else:
            e = di[1]
            s.append(str(e))
    print_row(s)

def get_bound(side, t, u_lower, u_upper):
    if side == 'lower':
        v = u_lower
    if side == 'upper':
        v = u_upper
    if isinstance(v, float):
        return v
    elif v.ndim == 1:
        return v
    else:
        return v[t]

def get_traj(T, u, x_init, dynamics):
    from diff_mpc_solver.differentiable_mpc import QuadCost, LinDx # TODO: This is messy.

    if isinstance(dynamics, LinDx):
        F = get_data_maybe(dynamics.F)
        f = get_data_maybe(dynamics.f)
        if f is not None:
            assert f.shape == F.shape[:3]

    x = [get_data_maybe(x_init)]
    for t in range(T):
        xt = x[t]
        ut = get_data_maybe(u[t])
        if t < T-1:
            if isinstance(dynamics, LinDx):
                xut = torch.cat((xt, ut), 1)
                new_x = bmv(F[t], xut)
                if f is not None:
                    new_x += f[t]
            else:
                new_x = dynamics(Variable(xt), Variable(ut)).data
            x.append(new_x)
    x = torch.stack(x, dim=0)
    return x


def get_cost_cbf(T, u, cost, dynamics=None, x_init=None, x=None, planned_x=None, planned_u=None):
    from diff_mpc_solver.differentiable_mpc import QuadCost, LinDx # TODO: This is messy.

    assert x_init is not None or x is not None

    if isinstance(cost, QuadCost):
        C = get_data_maybe(cost.C)
        c = get_data_maybe(cost.c)

    if x is None:
        x = get_traj(T, u, x_init, dynamics)

    objs = []
    if isinstance(cost, QuadCost):
        for t in range(T):
            xt = x[t]
            ut = u[t]
            xut = torch.cat((xt, ut), 1)
            obj = 0.5*bquad(xut, C[t]) + bdot(xut, c[t])
            objs.append(obj)
        objs = torch.stack(objs, dim=0)
    else:
        xu = torch.cat((x, u), -1)                              # xu:   [N+1, n_batch, n_state+n_ctrl]
        objs = cost(xu, planned_x, planned_u)                   # objs: [N+1, n_batch]
    
    total_obj = torch.sum(objs, dim=0)                          # total_obj: [n_batch]
    return total_obj



def get_cost(T, u, cost, dynamics=None, x_init=None, x=None, centerline=None):
    from diff_mpc_solver.differentiable_mpc import QuadCost, LinDx # TODO: This is messy.

    assert x_init is not None or x is not None

    if isinstance(cost, QuadCost):
        C = get_data_maybe(cost.C)
        c = get_data_maybe(cost.c)

    if x is None:
        x = get_traj(T, u, x_init, dynamics)

    objs = []
    if isinstance(cost, QuadCost):
        for t in range(T):
            xt = x[t]
            ut = u[t]
            xut = torch.cat((xt, ut), 1)
            obj = 0.5*bquad(xut, C[t]) + bdot(xut, c[t])
            objs.append(obj)
        objs = torch.stack(objs, dim=0)
    else:
        xu = torch.cat((x, u), -1)                              # xu:   [N+1, n_batch, n_state+n_ctrl]
        objs = cost(xu, centerline)                             # objs: [N+1, n_batch]
    
    total_obj = torch.sum(objs, dim=0)
    return total_obj


def detach_maybe(x):
    if x is None:
        return None
    return x if not x.requires_grad else x.detach()


def data_maybe(x):
    if x is None:
        return None
    return x.data
