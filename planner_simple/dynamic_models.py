
import torch
from torch.autograd import Variable



class SingleTrackDynamics(torch.nn.Module):
    """
    This class returns the discretized, linearized model about xbar_k,ubar_k
    """

    def __init__(self, dt, params = None):
        super().__init__()
        self.dt = dt
        self.lf = params['lf']
        self.lr = params['lr']

    def forward(self, xk, uk):
        squeeze = xk.ndimension() == 1
        if squeeze:
            xk = xk.unsqueeze(0)
            uk = uk.unsqueeze(0)

        assert xk.ndimension() == 2
        assert xk.shape[0] == uk.shape[0]
        assert uk.ndimension() == 2

        new_state = self.dyn_fn(xk, uk)

        if squeeze:
            new_state = new_state.squeeze(0)

        return new_state

    def dyn_fn(self, xk, uk):
        '''
        xk (torch.tensor (n_batch, n_state)): vehicle state vector of timestep k (x, y, phi, s)
            x: x position in global coordinates
            y: y position in global coordinates
            phi: yaw angle
            s: progress along the track centerline            

        uk (torch.tensor (n_batch, n_ctrl)): control input vector of timestep k (delta, v, v_s)
            delta: steering angle of front wheels
            v: velocity in x direction
            v_s: progress velocity along the track centerline  
        '''


        x, y, phi, s = torch.unbind(xk, dim=-1)

        delta, v, v_s = torch.unbind(uk, dim=-1)

        dt = self.dt 

        # wheelbase
        lwb = self.lf + self.lr

        next_states = torch.stack([x + v * torch.cos(phi) * dt,
                                   y + v * torch.sin(phi) * dt,
                                   phi + v/ lwb * torch.tan(delta) * dt,
                                   s + v_s * dt,
                                   ], dim = -1)
        
        return next_states

    
    def linearized(self, state, u, diff):
        x, y, phi, s = torch.unbind(state, dim=-1)
        delta, v, v_s = torch.unbind(u, dim=-1)

        dt = self.dt 

        # wheelbase
        lwb = self.lf + self.lr

        one = torch.ones_like(x)

        T = x.shape[0]
        n_batch = x.shape[1]

        g_state = torch.zeros((T, n_batch, 4, 4), dtype=torch.float64)
        g_state[:,:,0,0] = one
        g_state[:,:,0,2] = -v * torch.sin(phi) * dt
        g_state[:,:,1,1] = one
        g_state[:,:,1,2] = v * torch.cos(phi) * dt
        g_state[:,:,2,2] = one
        g_state[:,:,3,3] = one

        g_control = torch.zeros((T, n_batch, 4, 3), dtype=torch.float64)
        g_control[:,:,0,1] = torch.cos(phi) * dt
        g_control[:,:,1,1] = torch.sin(phi) * dt
        g_control[:,:,2,0] = v/(lwb * torch.cos(delta)**2) * dt
        g_control[:,:,2,1] = torch.tan(delta)/lwb * dt
        g_control[:,:,3,2] = one * dt
        
        F = torch.cat((g_state[:-1], g_control[:-1]), dim=-1)    # F: [T-1, n_batch, n_state, n_state+n_ctrl]
        if n_batch == 1:
            f = state[1:] - torch.bmm(g_state[:-1].squeeze(1), state[:-1].unsqueeze(-1).squeeze(1)).unsqueeze(1).squeeze(-1) - torch.bmm(g_control[:-1].squeeze(1), u[:-1].unsqueeze(-1).squeeze(1)).unsqueeze(1).squeeze(-1)
        else:
            f = state[1:] - torch.matmul(g_state[:-1], state[:-1].unsqueeze(-1)).squeeze(-1) - torch.matmul(g_control[:-1], u[:-1].unsqueeze(-1)).squeeze(-1)
                                                                 # f: [T-1, n_batch, n_state]
        if not diff:
            F = F.detach()
            f = f.detach()

        return F, f        
        
    def linearized_autodiff(self, x, u, diff):
        # This is a duplacate of mpc.lineare_dynamics

        dynamics = self.dyn_fn
        n_batch = x[0].size(0)
        n_state = x[0].size(1)
        T = u.shape[0]

        with torch.enable_grad():
            x_init = x[0]
            x = [x_init]
            F, f = [], []
            for t in range(T):
                if t < T-1:
                    xt = Variable(x[t], requires_grad=True)
                    ut = Variable(u[t], requires_grad=True)
                    xut = torch.cat((xt, ut), 1)
                    new_x = dynamics(xt, ut)
                    print('new_x:', new_x)

                    # Linear dynamics approximation.
                    Rt, St = [], []
                    
                    for j in range(new_x.shape[1]):         # n_state
                        Rj, Sj = torch.autograd.grad(
                            new_x[:,j].sum(), [xt, ut],
                            create_graph=True)
                        if not diff:
                            Rj, Sj = Rj.data, Sj.data
                        Rt.append(Rj)
                        St.append(Sj)
                    Rt = torch.stack(Rt, dim=1)
                    St = torch.stack(St, dim=1)

                    Ft = torch.cat((Rt, St), 2)
                    F.append(Ft)

                    if not diff:
                        xt, ut, new_x = xt.data, ut.data, new_x.data
                    ft = new_x - Rt.bmm(xt.unsqueeze(-1)).squeeze(-1) - St.bmm(ut.unsqueeze(-1)).squeeze(-1)
                    f.append(ft)

                if t < T-1:
                    x.append(new_x if not new_x.requires_grad else new_x.detach())

            F = torch.stack(F, 0)
            f = torch.stack(f, 0)
            if not diff:
                F, f = list(map(Variable, [F, f]))
            return F, f


def pid(speed, steer, current_speed, current_steer, max_sv, max_a, max_v, min_v):
    """
    Basic controller for speed/steer -> accl./steer vel.

        Args:
            speed (float): desired input speed
            steer (float): desired input steering angle

        Returns:
            accl (float): desired input acceleration
            sv (float): desired input steering velocity
    """
    # steering
    steer_diff = steer - current_steer

    steer_sign = torch.sign(steer_diff)
    sv = torch.where(torch.abs(steer_diff) > 1e-4, steer_sign * max_sv, 0.001*steer)


    # accl
    vel_diff = speed - current_speed


    accl = torch.where(current_speed > 0., 
                       torch.where(vel_diff > 0, 
                                   10.0 * max_a / max_v * vel_diff, 
                                   10.0 * max_a / (-min_v) * vel_diff),
                       torch.where(vel_diff > 0, 
                                   2.0 * max_a / max_v * vel_diff, 
                                   2.0 * max_a / (-min_v) * vel_diff))

    return accl, sv
