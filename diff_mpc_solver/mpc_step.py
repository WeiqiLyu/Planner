import torch
from torch.autograd import Function, Variable
from collections import namedtuple

import sys
import os
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)


from diff_mpc_solver import differentiable_mpc
from diff_mpc_solver.pnqp import pnqp
from utils import util


LqrBackOut = namedtuple('lqrBackOut', 'n_total_qp_iter')
LqrForOut = namedtuple(
    'lqrForOut',
    'objs full_du_norm alpha_du_norm mean_alphas costs'
)


import warnings
warnings.filterwarnings("default", category=UserWarning)


class MPCStepClass(torch.nn.Module):
    def __init__(self, 
            n_state,
            n_ctrl,
            T,
            u_lower=None,
            u_upper=None,
            u_zero_I=None,
            delta_u=None,
            linesearch_decay=0.2,
            max_linesearch_iter=10,
            delta_space=True,
            verbose=0,
            back_eps=1e-3):
        """
            A single step of the box-constrained MPC solver.

            This provides a differentiable solver for the following box-constrained
            control problem with a quadratic cost (defined by C and c) and
            linear dynamics (defined by F and f):

                min_{tau={x,u}} sum_t 0.5 tau_t^T C_t tau_t + c_t^T tau_t
                                s.t. x_{t+1} = F * tau + f
                                    x_0 = x_init
                                    u_lower <= u <= u_upper

            This implements the Control-Limited Differential Dynamic Programming
            paper with a first-order approximation to the non-linear dynamics:
            https://homes.cs.washington.edu/~todorov/papers/TassaICRA14.pdf

            Some of the notation here is from Sergey Levine's notes:
            http://rll.berkeley.edu/deeprlcourse/f17docs/lecture_8_model_based_planning.pdf

            Required Args:
                n_state, n_ctrl, T
                x_init: The initial state [n_batch, n_state]

            Optional Args:
                u_lower, u_upper: The lower- and upper-bounds on the controls.
                    These can either be floats or shaped as [T, n_batch, n_ctrl]
                    TODO: Better support automatic expansion of these.
                TODO
        """
        super().__init__()

        self.n_state = n_state
        self.n_ctrl = n_ctrl
        self.T = T
        self.u_lower = u_lower
        self.u_upper = u_upper
        self.u_zero_I = u_zero_I
        self.delta_u = delta_u
        self.linesearch_decay = linesearch_decay
        self.max_linesearch_iter = max_linesearch_iter
        self.delta_space = delta_space
        self.verbose = verbose
        self.back_eps = back_eps

    def forward(ctx, x, u, true_cost, true_dynamics, no_op_forward, x_init, C, c, F, f=None, centerline=None):
        params = (ctx.n_state, ctx.n_ctrl, ctx.T, ctx.u_lower, ctx.u_upper, ctx.u_zero_I, ctx.delta_u, ctx.linesearch_decay, ctx.max_linesearch_iter, ctx.delta_space, ctx.verbose, ctx.back_eps)
        return LQRStepFunction.apply(x, u, true_cost, true_dynamics, params, no_op_forward, x_init, C, c, F, f, centerline)


def lqr_backward(C, c, F, f, u, params):
    n_state, n_ctrl, T, u_lower, u_upper, u_zero_I, delta_u, linesearch_decay, max_linesearch_iter, delta_space, verbose, back_eps = params
    n_batch = C.size(1)                         # C: [T, n_batch, n_tau, n_tau]

    Ks = []
    ks = []
    prev_kt = None
    n_total_qp_iter = 0 
    Vtp1 = vtp1 = None
    for t in range(T-1, -1, -1):                # from T-1 to 0
        if t == T-1:
            Qt = C[t]                           # in delta space, C = hessian, c = grad
            qt = c[t]
        else:
            Ft = F[t]                           # Ft: n_batch, n_state, n_tau
            Ft_T = Ft.transpose(1,2)
            Qt = C[t] + Ft_T.bmm(Vtp1).bmm(Ft)  # Qt: n_batch, n_tau, n_tau
            if f is None or f.nelement() == 0:
                qt = c[t] + Ft_T.bmm(vtp1.unsqueeze(2)).squeeze(2)
            else:
                ft = f[t]
                qt = c[t] + Ft_T.bmm(Vtp1).bmm(ft.unsqueeze(2)).squeeze(2) + \
                    Ft_T.bmm(vtp1.unsqueeze(2)).squeeze(2)

        Qt_xx = Qt[:, :n_state, :n_state]
        Qt_xu = Qt[:, :n_state, n_state:]
        Qt_ux = Qt[:, n_state:, :n_state]
        Qt_uu = Qt[:, n_state:, n_state:]
        qt_x = qt[:, :n_state]
        qt_u = qt[:, n_state:]

        if u_lower is None:
            if n_ctrl == 1 and u_zero_I is None:
                Kt = -(1./Qt_uu)*Qt_ux
                kt = -(1./Qt_uu.squeeze(2))*qt_u
            else:
                if u_zero_I is None:
                    Qt_uu_inv = [
                        torch.pinverse(Qt_uu[i]) for i in range(Qt_uu.shape[0])
                    ]
                    Qt_uu_inv = torch.stack(Qt_uu_inv)
                    Kt = -Qt_uu_inv.bmm(Qt_ux)
                    kt = util.bmv(-Qt_uu_inv, qt_u)
                else:
                    # Solve with zero constraints on the active controls.
                    I = u_zero_I[t].float()
                    notI = 1-I

                    qt_u_ = qt_u.clone()
                    qt_u_[I.bool()] = 0

                    Qt_uu_ = Qt_uu.clone()

                    if I.is_cuda:
                        notI_ = notI.float()
                        Qt_uu_I = (1-util.bger(notI_, notI_)).type_as(I)
                    else:
                        Qt_uu_I = 1-util.bger(notI, notI)

                    Qt_uu_[Qt_uu_I.bool()] = 0.
                    Qt_uu_[util.bdiag(I).bool()] += 1e-8

                    Qt_ux_ = Qt_ux.clone()
                    Qt_ux_[I.unsqueeze(2).repeat(1,1,Qt_ux.size(2)).bool()] = 0.

                    if n_ctrl == 1:
                        Kt = -(1./Qt_uu_)*Qt_ux_
                        kt = -(1./Qt_uu.squeeze(2))*qt_u_
                    else:
                        I_uu = 1e-11*torch.eye(n_ctrl).type_as(Qt_uu_).expand_as(Qt_uu_)
                        Qt_uu_ += I_uu
                        Kt = torch.linalg.solve(Qt_uu_, -Qt_ux_)
                        kt = torch.linalg.solve(Qt_uu_, -qt_u_)
        else:
            assert delta_space
            lb = util.get_bound('lower', t, u_lower, u_upper) - u[t]    # lower: [3],     u[t]: [n_batch, 3]
            ub = util.get_bound('upper', t, u_lower, u_upper) - u[t]    # such that u_low - u_virtl < delta_u < u_upper - u_virtl
            
            if delta_u is not None:                       
                lb[lb < -delta_u] = -delta_u
                ub[ub > delta_u] = delta_u
            kt, Qt_uu_free, If, n_qp_iter = pnqp(
                Qt_uu, qt_u, lb, ub,
                x_init=prev_kt, n_iter=10)                              # default:20
          
            if verbose > 1:
                print('  + n_qp_iter: ', n_qp_iter+1)
            n_total_qp_iter += 1+n_qp_iter
            prev_kt = kt
            Qt_ux_ = Qt_ux.clone()
            Qt_ux_[(1-If).unsqueeze(2).repeat(1,1,Qt_ux.size(2)).bool()] = 0
            
            I_uu = 1e-11*torch.eye(n_ctrl).type_as(Qt_uu_free).expand_as(Qt_uu_free)
            Qt_uu_free += I_uu
            Kt = torch.linalg.solve(Qt_uu_free, -Qt_ux_)


        Kt_T = Kt.transpose(1,2)

        Ks.append(Kt)
        ks.append(kt)

        Vtp1 = Qt_xx + Qt_xu.bmm(Kt) + Kt_T.bmm(Qt_ux) + Kt_T.bmm(Qt_uu).bmm(Kt)
        vtp1 = qt_x + Qt_xu.bmm(kt.unsqueeze(2)).squeeze(2) + \
            Kt_T.bmm(qt_u.unsqueeze(2)).squeeze(2) + \
            Kt_T.bmm(Qt_uu).bmm(kt.unsqueeze(2)).squeeze(2)

    return Ks, ks, LqrBackOut(n_total_qp_iter=n_total_qp_iter)



def lqr_forward(x_init, C, c, F, f, Ks, ks, centerline, x, u, true_cost, true_dynamics, params):
    n_state, n_ctrl, T, u_lower, u_upper, u_zero_I, delta_u, linesearch_decay, max_linesearch_iter, delta_space, verbose, back_eps = params
    n_batch = C.size(1)

    old_cost = util.get_cost(T, u, true_cost, true_dynamics, x=x, centerline=centerline)   # old_cost: [n_batch]
    old_cost_sum = torch.sum(old_cost, dim=-1)
    current_cost = None
    current_cost_sum = None
    alphas = torch.ones(n_batch, dtype=C.dtype, device=C.device)
    full_du_norm = None

    # Not implemented, see comment below where to add logic
    assert not ((delta_u is not None) and (u_lower is None))

    i = 0
    while (current_cost_sum is None or \
        (old_cost_sum is not None and \
            torch.any((current_cost_sum > old_cost_sum)).cpu().item() == 1)) and \
        i < max_linesearch_iter:

        # We continue the linesearch logic for the full batch, but we will be only updating alpha where cost is not improving
        new_u = []
        new_x = [x_init]
        dx = [torch.zeros_like(x_init)]
        objs = []
        for t in range(T):
            t_rev = T-1-t
            Kt = Ks[t_rev]              # from T-1 to 0
            kt = ks[t_rev]
            new_xt = new_x[t]
            xt = x[t]
            ut = u[t]
            dxt = dx[t]
            new_ut = util.bmv(Kt, dxt) + ut + torch.diag(alphas).mm(kt)

            # This is where we should deal with delta_u and u_lower
            if u_zero_I is not None:
                new_ut[u_zero_I[t]] = 0.

            if u_lower is not None:
                lb = util.get_bound('lower', t, u_lower, u_upper)
                ub = util.get_bound('upper', t, u_lower, u_upper)

                if delta_u is not None:
                    lb_limit, ub_limit = lb, ub
                    lb = u[t] - delta_u
                    ub = u[t] + delta_u
                    I = lb < lb_limit
                    lb[I] = lb_limit if isinstance(lb_limit, float) else lb_limit[I]
                    I = ub > ub_limit
                    ub[I] = ub_limit if isinstance(lb_limit, float) else ub_limit[I]

                if isinstance(lb, float):
                    # TODO(pkarkus) added this hack
                    new_ut = util.eclamp(new_ut, lb, ub)
                elif lb.ndim == 1:
                    new_ut = util.eclamp(
                        new_ut, 
                        lb.type_as(new_ut).unsqueeze(0).expand_as(new_ut), 
                        ub.type_as(new_ut).unsqueeze(0).expand_as(new_ut))                    
                else:
                    new_ut = util.eclamp(
                        new_ut, lb.type_as(new_ut), ub.type_as(new_ut))
            new_u.append(new_ut)

            new_xut = torch.cat((new_xt, new_ut), dim=1)
            if t < T-1: 
                if isinstance(true_dynamics, differentiable_mpc.LinDx):
                    F, f = true_dynamics.F, true_dynamics.f
                    new_xtp1 = util.bmv(F[t], new_xut)
                    if f is not None and f.nelement() > 0:
                        new_xtp1 += f[t]
                else:                             
                    new_xtp1 = true_dynamics(
                        Variable(new_xt), Variable(new_ut)).data

                new_x.append(new_xtp1)
                dx.append(new_xtp1 - x[t+1])
            if isinstance(true_cost, differentiable_mpc.QuadCost):
                C, c = true_cost.C, true_cost.c
                obj = 0.5*util.bquad(new_xut, C[t]) + util.bdot(new_xut, c[t])
            else:
                obj = true_cost(new_xut, centerline)           # [T, n_batch]

            objs.append(obj)

        objs = torch.stack(objs)                               # [T, n_batch, n_tau]
        
        current_cost = torch.sum(objs, dim=0)
        #print('optimized cost:', current_cost)
        current_cost_sum = torch.sum(current_cost, dim=-1)     # [n_batch]

        new_u = torch.stack(new_u)                             # [T, n_batch, n_ctrl]
        new_x = torch.stack(new_x)                             # [T, n_batch, n_state]
        if full_du_norm is None:
            full_du_norm = torch.linalg.norm((u-new_u).transpose(0, 1).reshape(n_batch, -1), dim=-1)
            # not_improved_first = (current_cost > old_cost)
            # full_du_norm_original = (u-new_u).transpose(1,2).contiguous().view(
            #     n_batch, -1).norm(2, 1)

        alphas[current_cost_sum > old_cost_sum] *= linesearch_decay
        i += 1

    # # Debug
    # not_improved_last = (current_cost > old_cost)
    # if (torch.logical_not(not_improved_first) & not_improved_last).any():
    #     print (not_improved_first)
    #     print (not_improved_last)
    #     raise ValueError()

    # If the iteration limit is hit, some alphas
    # are one step too small.
    alphas[current_cost_sum > old_cost_sum] /= linesearch_decay
    alpha_du_norm = (u-new_u).transpose(0,1).reshape(n_batch, -1).norm(2, 1)
    # alpha_du_norm_original = (u-new_u).transpose(1,2).contiguous().view(
    #     n_batch, -1).norm(2, 1)

    return new_x, new_u, LqrForOut(
        objs, full_du_norm,
        alpha_du_norm,
        torch.mean(alphas),
        current_cost_sum
    )


class LQRStepFunction(Function):
    def forward(ctx, x, u, true_cost, true_dynamics, params, no_op_forward, x_init, C, c, F, f=None, centerline=None):
        n_state, n_ctrl, T, u_lower, u_upper, u_zero_I, delta_u, linesearch_decay, max_linesearch_iter, delta_space, verbose, back_eps = params

        # Save for backward
        ctx.n_state = n_state
        ctx.n_ctrl = n_ctrl
        ctx.T = T
        ctx.u_lower = u_lower
        ctx.u_upper = u_upper
        ctx.delta_space = delta_space
        ctx.back_eps = back_eps
        ctx.centerline = centerline

        assert all([not isinstance(var, torch.Tensor) and not isinstance(var, Variable) for var in [n_state, n_ctrl, T, delta_space, back_eps]])

        if no_op_forward:
            ctx.save_for_backward(x_init, C, c, F, f, x, u)

            return x, u, None, None

        if delta_space:       
            # Taylor-expand the objective to do the backward pass in
            # the delta space.
            assert x is not None
            assert u is not None
            c_back = []
            for t in range(T):
                xt = x[t]
                ut = u[t]
                xut = torch.cat((xt, ut), 1)
                c_back.append(util.bmv(C[t], xut) + c[t])
            c_back = torch.stack(c_back)
            f_back = None
        else:
            assert False

        Ks, ks, back_out = lqr_backward(C, c_back, F, f_back, u, params)
        # if Ks[-1].isnan().any():
        #     print ("nan")
        #     Ks, ks, back_out = lqr_backward(C, c_back, F, f_back, u, params)
    
        new_x, new_u, for_out = lqr_forward(
            x_init, C, c, F, f, Ks, ks, centerline, x, u, true_cost, true_dynamics, params)
        ctx.save_for_backward(x_init, C, c, F, f, new_x, new_u)

        return new_x, new_u, back_out, for_out

    def backward(ctx, dl_dx, dl_du, temp=None, temp2=None):
        n_state = ctx.n_state
        n_ctrl = ctx.n_ctrl
        T = ctx.T
        u_lower = ctx.u_lower     
        u_upper = ctx.u_upper     
        delta_space = ctx.delta_space     
        back_eps = ctx.back_eps  
        centerline = ctx.centerline   

        x_init, C, c, F, f, new_x, new_u = ctx.saved_tensors

        r = []
        for t in range(T):
            rt = torch.cat((dl_dx[t], dl_du[t]), 1)
            r.append(rt)
        r = torch.stack(r)

        if u_lower is None:
            I = None
        else:
            I = (torch.abs(new_u - u_lower) <= 1e-8) | \
                (torch.abs(new_u - u_upper) <= 1e-8)
        dx_init = Variable(torch.zeros_like(x_init))

        _mpc = differentiable_mpc.DiffMPC(
            n_state, n_ctrl, T,
            u_zero_I=I,
            u_init=None,
            lqr_iter=1,
            verbose=-1,
            n_batch=C.size(1),
            delta_u=None,
            # exit_unconverged=True, # It's really bad if this doesn't converge.
            exit_unconverged=False, # It's really bad if this doesn't converge.
            eps=back_eps,
        )

        # Suppress warnings about deprecated torch functions
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)        
            dx, du, _ = _mpc(dx_init, differentiable_mpc.QuadCost(C, -r), differentiable_mpc.LinDx(F, None), centerline)

        dx, du = dx.detach(), du.detach()
        dxu = torch.cat((dx, du), 2)
        xu = torch.cat((new_x, new_u), 2)

        dC = torch.zeros_like(C)
        for t in range(T):
            xut = torch.cat((new_x[t], new_u[t]), 1)
            dxut = dxu[t]
            dCt = -0.5*(util.bger(dxut, xut) + util.bger(xut, dxut))
            dC[t] = dCt

        dc = -dxu

        lams = []
        prev_lam = None
        for t in range(T-1, -1, -1):
            Ct_xx = C[t,:,:n_state,:n_state]
            Ct_xu = C[t,:,:n_state,n_state:]
            ct_x = c[t,:,:n_state]
            xt = new_x[t]
            ut = new_u[t]
            lamt = util.bmv(Ct_xx, xt) + util.bmv(Ct_xu, ut) + ct_x
            if prev_lam is not None:
                Fxt = F[t,:,:,:n_state].transpose(1, 2)
                lamt += util.bmv(Fxt, prev_lam)
            lams.append(lamt)
            prev_lam = lamt
        lams = list(reversed(lams))

        dlams = []
        prev_dlam = None
        for t in range(T-1, -1, -1):
            dCt_xx = C[t,:,:n_state,:n_state]
            dCt_xu = C[t,:,:n_state,n_state:]
            drt_x = -r[t,:,:n_state]
            dxt = dx[t]
            dut = du[t]
            dlamt = util.bmv(dCt_xx, dxt) + util.bmv(dCt_xu, dut) + drt_x
            if prev_dlam is not None:
                Fxt = F[t,:,:,:n_state].transpose(1, 2)
                dlamt += util.bmv(Fxt, prev_dlam)
            dlams.append(dlamt)
            prev_dlam = dlamt
        dlams = torch.stack(list(reversed(dlams)))

        dF = torch.zeros_like(F)
        for t in range(T-1):
            xut = xu[t]
            lamt = lams[t+1]

            dxut = dxu[t]
            dlamt = dlams[t+1]

            dF[t] = -(util.bger(dlamt, xut) + util.bger(lamt, dxut))

        if f.nelement() > 0:
            _dlams = dlams[1:]
            assert _dlams.shape == f.shape
            df = -_dlams
        else:
            df = torch.Tensor()

        dx_init = -dlams[0]

        return None, None, None, None, None, None, dx_init, dC, dc, dF, df, None

