# Copyright 2020 Technical University of Munich, Professorship of Cyber-Physical Systems, Matthew O'Kelly, Aman Sinha, Hongrui Zheng

# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.



"""
Prototype of vehicle dynamics functions and classes for simulating 2D Single
Track dynamic model
Following the implementation of commanroad's Single Track Dynamics model
Original implementation: https://gitlab.lrz.de/tum-cps/commonroad-vehicle-models/
Author: Hongrui Zheng
"""

import torch
from torch.autograd import Variable

class SingleTrackDynamics(torch.nn.Module):
    """
    This class returns the discretized, linearized model about xbar_k,ubar_k
    """

    def __init__(self, dt, params = None):
        super().__init__()
        self.dt = torch.tensor(dt,dtype=torch.float64)
        self.mu = params['mu']
        self.C_Sf = params['C_Sf']
        self.C_Sr = params['C_Sr']
        self.lf = params['lf']
        self.lr = params['lr']
        self.h = params['h']
        self.m = params['m']
        self.Iz = params['I']
        self.delta_min = torch.tensor(params['steer_min'],dtype=torch.float64)
        self.delta_max = torch.tensor(params['steer_max'],dtype=torch.float64)
        self.delta_v_min = torch.tensor(params['steer_velocity_min'],dtype=torch.float64)
        self.delta_v_max = torch.tensor(params['steer_velocity_max'],dtype=torch.float64)
        self.v_switch = torch.tensor(params['speed_switch'],dtype=torch.float64)
        self.a_max = torch.tensor(params['acceleration_max'],dtype=torch.float64)
        self.v_min = torch.tensor(params['speed_min'],dtype=torch.float64)
        self.v_max = torch.tensor(params['speed_max'],dtype=torch.float64)
        self.width = params['width']
        self.length = params['length']



    def accl_constraints(self, vel, accl):
        # Positive acceleration limit
        pos_limit = torch.zeros_like(vel)
        mask_1 = vel > self.v_switch
        pos_limit = torch.where(mask_1, self.a_max * self.v_switch / (vel + 1e-6), self.a_max)

        # Check if acceleration limit is reached
        mask_2 = (vel <= self.v_min) & (accl <= 0)
        mask_3 = (vel >= self.v_max) & (accl >= 0)
        mask = mask_2 | mask_3
        accl = torch.where(mask, 0.001 * accl, accl)

        # Apply acceleration limits
        accl = torch.clamp(accl, -self.a_max, pos_limit)

        return accl


    def steering_constraint(self, steering_angle, steering_velocity):
        # Constraint steering velocity within specified bounds
        mask_1 = (steering_angle <= self.delta_min) & (steering_velocity <= 0)
        mask_2 = (steering_angle >= self.delta_max) & (steering_velocity >= 0)
        mask = mask_1 | mask_2

        # Apply constraints
        steering_velocity = torch.where(mask, 0.001*steering_velocity, steering_velocity) 
        steering_velocity= torch.clamp(steering_velocity, self.delta_v_min, self.delta_v_max)

        return steering_velocity

 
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
        xk (torch.tensor (n_batch, n_state)): vehicle state vector of timestep k (x, y, delta, v, phi, omega, beta, s)
            x: x position in global coordinates
            y: y position in global coordinates
            delta: steering angle of front wheels
            v: velocity in x direction
            phi: yaw angle
            omega: yaw rate
            beta: slip angle at vehicle center
            s: progress along the track centerline

        uk (torch.tensor (n_batch, n_ctrl)): control input vector of timestep k (vel_delta, acc, vel_s)
            vel_delta: steering angle velocity of front wheels
            acc: longitudinal acceleration      
            vel_s: progress velocity along the track centerline  
        '''

        x, y, delta, v, phi, omega, beta, s = torch.unbind(xk, dim=-1)

        vel_delta, acc, vel_s = torch.unbind(uk, dim=-1)

        dt = self.dt 

        # gravity constant m/s^2
        g = 9.81

        # wheelbase
        lwb = self.lf + self.lr

        # constraints

        vel_delta = self.steering_constraint(delta, vel_delta)
        acc = self.accl_constraints(v, acc)

        F_Sf = self.C_Sf * (g * self.lr - acc * self.h)
        F_Sr = self.C_Sr * (g * self.lf + acc * self.h)

        mask = torch.abs(v) < 0.5     # switch to kinematic model for small velocities
        
        n_batch = x.shape[0]

        # system dynamics for small velocities
        d1 = torch.zeros((n_batch, 8), dtype=torch.float64)
        d1[:,0] = x + v * torch.cos(phi+beta) * dt
        d1[:,1] = y + v * torch.sin(phi+beta) * dt
        d1[:,2] = delta + dt * vel_delta                                     
        d1[:,3] = v + acc * dt
        d1[:,4] = phi +  v/ lwb * torch.tan(delta) * torch.cos(beta) * dt  # phi + v/ lwb * torch.tan(delta) * dt
        d1[:,5] = omega + acc / lwb * torch.tan(delta)  * torch.cos(beta) * dt \
            + v / (lwb * torch.cos(delta)**2) * torch.cos(beta) * vel_delta * dt \
            - v * torch.tan(delta)* torch.sin(beta) * self.lr * vel_delta * dt / (torch.cos(delta)**2 * lwb**2 + torch.sin(delta)**2 * self.lr**2 )
        d1[:,6] = beta + self.lr * lwb * vel_delta * dt / (torch.cos(delta)**2 * lwb**2 + torch.sin(delta)**2 * self.lr**2 )   #beta
        d1[:,7] = s + vel_s * dt

        # system dynamics for larger velocities
        d2 = torch.zeros((n_batch, 8), dtype=torch.float64)
        d2[:,0] = x + v * torch.cos(phi+beta) * dt
        d2[:,1] = y + v * torch.sin(phi+beta) * dt
        d2[:,2] = delta + dt * vel_delta
        d2[:,3] = v + acc * dt
        d2[:,4] = phi +  v/ lwb * torch.tan(delta) * torch.cos(beta) * dt  # phi + omega * dt
        d2[:,5] = omega - self.mu * self.m/(v * self.Iz * lwb) * (self.lf**2 * F_Sf + self.lr**2 * F_Sr) * omega * dt \
                + self.mu * self.m/(self.Iz * lwb) * (self.lr * F_Sr - self.lf * F_Sf) * beta * dt \
                + self.mu * self.m/(self.Iz * lwb) * self.lf * F_Sf * delta * dt
        d2[:,6] = beta + self.mu/(v**2 * lwb) * (F_Sr * self.lr - F_Sf * self.lf) * omega * dt \
                - self.mu/(v * lwb) * (F_Sr + F_Sf) * beta * dt \
                + self.mu/(v * lwb) *F_Sf * delta * dt - omega * dt
        d2[:,7] = s + vel_s * dt


        next_states = torch.where(mask.unsqueeze(-1), d1, d2)    

        return next_states


    
    def linearized(self,state,u,diff):
        x, y, delta, v, phi, omega, beta, s = torch.unbind(state, dim=-1)
        vel_delta, acc, vel_s = torch.unbind(u, dim=-1)

    
        dt = self.dt 

        # wheelbase
        lwb = self.lf + self.lr

        # gravity constant m/s^2
        g = 9.81

        one = torch.ones_like(x)
        zero = torch.zeros_like(x)

        # constraints
        vel_delta = self.steering_constraint(delta, vel_delta)
        acc = self.accl_constraints(v, acc)

        F_Sf = self.C_Sf * (g * self.lr - acc * self.h)
        F_Sr = self.C_Sr * (g * self.lf + acc * self.h)

        dF_Sf_da = -self.C_Sf * self.h * one
        dF_Sr_da = self.C_Sr * self.h * one

        mask = torch.abs(v) < 0.5     # switch to kinematic model for small velocities

        T = x.shape[0]
        n_batch = x.shape[1]
        beta_base = torch.cos(delta)**2 * lwb**2 + torch.sin(delta)**2 * self.lr**2
        beta_dot = self.lr * lwb * vel_delta * dt / beta_base
        dbeta_dot_ddelta = beta_dot * (lwb**2-self.lr**2) * torch.sin(2*delta) / beta_base

        # derivatives wrt. state dimensions
        g_state1 = torch.zeros((T, n_batch, 8, 8), dtype=torch.float64)
        g_state1[:,:,0,0] = one
        g_state1[:,:,0,3] = torch.cos(phi+beta) * dt
        g_state1[:,:,0,4] = -v * torch.sin(phi+beta) * dt
        g_state1[:,:,0,6] = -v * torch.sin(phi+beta) * dt
        g_state1[:,:,1,1] = one
        g_state1[:,:,1,3] = torch.sin(phi+beta) * dt
        g_state1[:,:,1,4] = v * torch.cos(phi+beta) * dt
        g_state1[:,:,1,6] = v * torch.cos(phi+beta) * dt
        g_state1[:,:,2,2] = one
        g_state1[:,:,3,3] = one  
        g_state1[:,:,4,2] = v/(lwb * torch.cos(delta)**2) * torch.cos(beta) * dt    # v/(lwb * torch.cos(delta)**2) * dt
        g_state1[:,:,4,3] = torch.tan(delta) * torch.cos(beta)/lwb * dt             # torch.tan(delta)/lwb * dt              
        g_state1[:,:,4,4] = one
        g_state1[:,:,4,6] = -v*torch.tan(delta)*torch.sin(beta)/lwb * dt
        g_state1[:,:,5,2] = acc/(lwb * torch.cos(delta)**2) * torch.cos(beta) * dt \
                            + v / (lwb * torch.cos(delta)**3) *2* torch.sin(delta) * torch.cos(beta) * vel_delta * dt \
                            - v * torch.sin(beta) * beta_dot / (torch.cos(delta)**2 * lwb) - v * torch.tan(delta)* torch.sin(beta) * dbeta_dot_ddelta / lwb
        g_state1[:,:,5,3] = torch.cos(beta) * vel_delta * dt / (lwb * torch.cos(delta)**2) \
                            - torch.tan(delta)* torch.sin(beta) * beta_dot / lwb                 #vel_delta/(lwb * torch.cos(delta)**2) * dt
        g_state1[:,:,5,5] = one 
        g_state1[:,:,5,6] = - acc / lwb * torch.tan(delta)  * torch.sin(beta) * dt \
                            - v / (lwb * torch.cos(delta)**2) * torch.sin(beta) * vel_delta * dt \
                            - v * torch.tan(delta)* torch.cos(beta) * beta_dot / lwb
        g_state1[:,:,6,2] = dbeta_dot_ddelta
        g_state1[:,:,6,6] = one
        g_state1[:,:,7,7] = one         


        g_state2 = torch.zeros((T, n_batch, 8, 8), dtype=torch.float64)
        g_state2[:,:,0,0] = one
        g_state2[:,:,0,3] = torch.cos(phi+beta) * dt
        g_state2[:,:,0,4] = -v * torch.sin(phi+beta) * dt
        g_state2[:,:,0,6] = -v * torch.sin(phi+beta) * dt
        g_state2[:,:,1,1] = one
        g_state2[:,:,1,3] = torch.sin(phi+beta) * dt
        g_state2[:,:,1,4] = v * torch.cos(phi+beta) * dt
        g_state2[:,:,1,6] = v * torch.cos(phi+beta) * dt
        g_state2[:,:,2,2] = one
        g_state2[:,:,3,3] = one  
        g_state2[:,:,4,2] = v/(lwb * torch.cos(delta)**2) * torch.cos(beta) * dt
        g_state2[:,:,4,3] = torch.tan(delta) * torch.cos(beta)/lwb * dt              
        g_state2[:,:,4,4] = one
        g_state2[:,:,4,6] = -v*torch.tan(delta)*torch.sin(beta)/lwb * dt
        g_state2[:,:,5,2] = self.mu * self.m / (self.Iz * lwb) * self.lf * F_Sf * dt
        g_state2[:,:,5,3] = self.mu * self.m / (self.Iz * lwb * v**2) * (self.lf**2 * F_Sf + self.lr**2 * F_Sr) * omega * dt
        g_state2[:,:,5,5] = -self.mu * self.m / (self.Iz * lwb * v) * (self.lf**2 * F_Sf + self.lr**2 * F_Sr) * dt + one
        g_state2[:,:,5,6] = self.mu * self.m / (self.Iz * lwb) * (self.lr * F_Sr - self.lf * F_Sf) * dt
        g_state2[:,:,6,2] = self.mu / (lwb * v) * F_Sf * dt
        g_state2[:,:,6,3] = -self.mu / lwb * dt * ((F_Sf*delta - (F_Sr + F_Sf)*beta)/(v**2) + 2*(F_Sr*self.lr - F_Sf*self.lf)*omega/(v**3))
        g_state2[:,:,6,5] = self.mu / (lwb * v**2) * (F_Sr*self.lr - F_Sf*self.lf) * dt - one * dt
        g_state2[:,:,6,6] = -self.mu / (v*lwb) * (F_Sr + F_Sf) * dt + one
        g_state2[:,:,7,7] = one  


        g_control1 = torch.zeros((T, n_batch, 8, 3), dtype=torch.float64)
        g_control1[:,:,2,0] = one * dt
        g_control1[:,:,3,1] = one * dt
        g_control1[:,:,5,0] = v/(lwb * torch.cos(delta)**2) * torch.cos(beta) * dt  - v * torch.tan(delta)* torch.sin(beta) * self.lr * dt / beta_base
        g_control1[:,:,5,1] = torch.tan(delta)/lwb * torch.cos(beta)* dt
        g_control1[:,:,6,0] = self.lr * lwb * dt / beta_base
        g_control1[:,:,7,2] = one * dt

        
        g_control2 = torch.zeros((T, n_batch, 8, 3), dtype=torch.float64)
        g_control2[:,:,2,0] = one * dt
        g_control2[:,:,3,1] = one * dt
        g_control2[:,:,5,1] = self.mu * self.m * dt / (self.Iz * lwb) * (self.lf * dF_Sf_da * delta)     \
                            + self.mu * self.m * dt / (self.Iz * lwb) * (self.lr * dF_Sr_da - self.lf * dF_Sf_da) * beta     \
                            - self.mu * self.m * dt / (self.Iz * lwb) * (self.lf**2 * dF_Sf_da + self.lr**2 * dF_Sr_da) * omega / v
        g_control2[:,:,6,1] = self.mu / (v * lwb) * (dF_Sf_da * delta - (dF_Sr_da + dF_Sf_da) * beta) * dt   \
                            + self.mu / (v * lwb) * (dF_Sr_da * self.lr - dF_Sf_da * self.lf) * omega / v * dt
        g_control2[:,:,7,2] = one * dt

        
        g_state = torch.where(mask.unsqueeze(-1).unsqueeze(-1), g_state1, g_state2)
        g_control = torch.where(mask.unsqueeze(-1).unsqueeze(-1), g_control1, g_control2)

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
            # TODO: This is inefficient and confusing.
            x_init = x[0]
            x = [x_init]
            F, f = [], []
            for t in range(T):
                if t < T-1:
                    xt = Variable(x[t], requires_grad=True)
                    ut = Variable(u[t], requires_grad=True)
                    #xut = torch.cat((xt, ut), 1)
                    new_x = dynamics(xt, ut)
                    print('new_x:', new_x)

                    # Linear dynamics approximation.
                    Rt, St = [], []
                    
                    for j in range(new_x.shape[1]):  # n_state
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
            progress (float): desired input progress

        Returns:
            accl (float): desired input acceleration
            sv (float): desired input steering velocity
            pv (float): desired input progress velocity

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



