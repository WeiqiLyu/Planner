import torch
from torch.autograd import Variable

import os
import sys
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)

from Simulation import util


class MPCC_Cost(torch.nn.Module):
    """
    The cost is a linear combination of the following terms (in this order):
    - contouring error cost
    - lag_error cost
    - progress cost
    - steering cost
    """
    def __init__(self, 
            weights: torch.TensorType,
            dt):
        super().__init__()
        self.weights = weights
        self.dt = dt


    def forward(self,
                xu: torch.Tensor,                            
                centerline: torch.Tensor,                    
                keep_components: bool = True):
        
        """Compute cost ."""
        squeeze = xu.ndimension() == 2                                # xu: [N+1, n_state+n_ctrl]

        if squeeze:
            xu = xu.unsqueeze(1)                
        assert xu.ndimension() == 3                                   # xu: [N+1, n_batch, n_state]

        # weights
        weights_vec = self.weights.unsqueeze(1).unsqueeze(0)          # weights_vec: [1, weights_dim, 1] 
        
        # Cost terms
        cost_terms = self.compute_cost_terms(xu, centerline, self.dt)

        # weighted components or Weighted sum 
        if keep_components:
            cost = cost_terms * weights_vec.transpose(-1, -2)         # cost:[N+1, n_batch, 4]            
        else:
            cost = torch.matmul(cost_terms, weights_vec).squeeze(-1)  # cost:[N+1, n_batch]

        if squeeze:
            cost = cost.squeeze(1)
        
        return cost

    def approx_quadratic(self, state, control, centerline, diff=True):
        """
        Directly computes a quadratic approximation of the cost using the first and second order gradients of cost terms.
        We are looking for a cost in the form:
        cost = 1/2 * x^T*C*x + c^T*x         
        
        Here the gradients are analytically computed. 
        using autodiff that is more general but much less efficient. There have also been attempts to trace the autodiff function, i.e.
        create the computation graph for the gradient only once. This does speed up the autodiff variant but the analytic implementation
        is still faster.
        """
        xu = torch.cat((state, control), dim=-1)          # [N+1, n_batch, n_state+n_ctrl]

        x = state[..., 0]                                 # x:         [N+1, n_batch]
        y = state[..., 1]                                 # y:         [N+1, n_batch]
        delta = state[...,2]
        s = state[..., 7]                                 # s:         [N+1, n_batch]

        x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds = centerline.center_interpolant(s)
        assert x_virtl.shape == x.shape
        assert y_virtl.shape == y.shape

        cos_phi_virtl = torch.cos(phi_virtl)
        sin_phi_virtl = torch.sin(phi_virtl)
        ec = sin_phi_virtl * (x - x_virtl) - cos_phi_virtl * (y - y_virtl)
        el = -cos_phi_virtl * (x - x_virtl) - sin_phi_virtl * (y - y_virtl) 

        one = torch.ones_like(x)                         # [N+1, n_batch]
        zero = torch.zeros_like(x)                       # [N+1, n_batch]

        dec_dx = sin_phi_virtl
        ddec_dxds = cos_phi_virtl * dphi_virtl_ds

        dec_dy = -cos_phi_virtl
        ddec_dyds = sin_phi_virtl * dphi_virtl_ds

        dec_ds = cos_phi_virtl * dphi_virtl_ds * (x - x_virtl) - sin_phi_virtl * dx_virtl_ds \
                + sin_phi_virtl * dphi_virtl_ds * (y - y_virtl) + cos_phi_virtl * dy_virtl_ds
        
        ddec_dsdx = cos_phi_virtl * dphi_virtl_ds
        ddec_dsdy = sin_phi_virtl * dphi_virtl_ds
        ddec_dsds = (-sin_phi_virtl * dphi_virtl_ds**2 + cos_phi_virtl * ddphi_virtl_dds) * (x -x_virtl) \
                    - 2 * cos_phi_virtl * dphi_virtl_ds * dx_virtl_ds - sin_phi_virtl * ddx_virtl_dds \
                    +(cos_phi_virtl * dphi_virtl_ds**2 + sin_phi_virtl * ddphi_virtl_dds) * (y -y_virtl) \
                    - 2 * sin_phi_virtl * dphi_virtl_ds * dy_virtl_ds + cos_phi_virtl * ddy_virtl_dds 

        del_dx = -cos_phi_virtl
        ddel_dxds = sin_phi_virtl * dphi_virtl_ds

        del_dy = -sin_phi_virtl
        ddel_dyds = -cos_phi_virtl * dphi_virtl_ds

        del_ds = sin_phi_virtl * dphi_virtl_ds * (x - x_virtl) + cos_phi_virtl * dx_virtl_ds \
                - cos_phi_virtl * dphi_virtl_ds * (y - y_virtl) + sin_phi_virtl * dy_virtl_ds
        
        ddel_dsdx = sin_phi_virtl * dphi_virtl_ds
        ddel_dsdy = -cos_phi_virtl * dphi_virtl_ds
        ddel_dsds = (cos_phi_virtl * dphi_virtl_ds**2 + sin_phi_virtl * ddphi_virtl_dds) * (x -x_virtl) \
                    - 2 * sin_phi_virtl * dphi_virtl_ds * dx_virtl_ds + cos_phi_virtl * ddx_virtl_dds \
                    +(sin_phi_virtl * dphi_virtl_ds**2 - cos_phi_virtl * ddphi_virtl_dds) * (y -y_virtl) \
                    + 2 * cos_phi_virtl * dphi_virtl_ds * dy_virtl_ds + sin_phi_virtl * ddy_virtl_dds 
                                
        # --------------------------------------------- Gradient ----------------------------------------------
        # Gradient for contouring cost
        dC_contouring_dx = 2 * self.weights[0] * ec * dec_dx
        dC_contouring_dy = 2 * self.weights[0] * ec * dec_dy
        dC_contouring_ds = 2 * self.weights[0] * ec * dec_ds

        # Gradient for lag cost
        dC_lag_dx = 2 * self.weights[1] * el * del_dx
        dC_lag_dy = 2 * self.weights[1] * el * del_dy
        dC_lag_ds = 2 * self.weights[1] * el * del_ds 
        
        # Gradient for progress cost
        dC_progress_dvel_s = -one * self.weights[2] * self.dt
        
        # Gradient for steering cost
        dC_steering_ddelta = 2 * self.weights[3] * delta

        grad = torch.stack([dC_contouring_dx + dC_lag_dx,
                            dC_contouring_dy + dC_lag_dy,
                            zero,
                            zero,
                            zero,
                            zero,
                            zero,
                            dC_contouring_ds + dC_lag_ds,
                            dC_steering_ddelta,
                            zero,
                            dC_progress_dvel_s],axis=-1)    #[N+1, n_batch, 8+3]
        

        # ---------------------------------------------- Hessian ----------------------------------------------
        # Hessian for contouring cost
        ddC_contouring_dxdx = 2 * self.weights[0] * dec_dx**2
        ddC_contouring_dxdy = 2 * self.weights[0] * dec_dy * dec_dx
        ddC_contouring_dxds = 2 * self.weights[0] * (dec_ds * dec_dx + ec * ddec_dxds)
        ddC_contouring_dydx = 2 * self.weights[0] * dec_dx * dec_dy
        ddC_contouring_dydy = 2 * self.weights[0] * dec_dy**2        
        ddC_contouring_dyds = 2 * self.weights[0] * (dec_ds * dec_dy + ec * ddec_dyds)
        ddC_contouring_dsdx = 2 * self.weights[0] * (dec_dx * dec_ds + ec * ddec_dsdx)
        ddC_contouring_dsdy = 2 * self.weights[0] * (dec_dy * dec_ds + ec * ddec_dsdy)
        ddC_contouring_dsds = 2 * self.weights[0] * (dec_ds**2 + ec * ddec_dsds)

        ddC_lag_dxdx = 2 * self.weights[1] * del_dx**2
        ddC_lag_dxdy = 2 * self.weights[1] * del_dy * del_dx
        ddC_lag_dxds = 2 * self.weights[1] * (del_ds * del_dx + el * ddel_dxds)
        ddC_lag_dydx = 2 * self.weights[1] * del_dx * del_dy 
        ddC_lag_dydy = 2 * self.weights[1] * del_dy**2       
        ddC_lag_dyds = 2 * self.weights[1] * (del_ds * del_dy + el * ddel_dyds)
        ddC_lag_dsdx = 2 * self.weights[1] * (del_dx * del_ds + el * ddel_dsdx)
        ddC_lag_dsdy = 2 * self.weights[1] * (del_dy * del_ds + el * ddel_dsdy)        
        ddC_lag_dsds = 2 * self.weights[1] * (del_ds**2 + el * ddel_dsds)
        
        ddC_steering_dddelta = 2 * self.weights[3] * one
        
        N = x.shape[0]
        n_batch = x.shape[1]
        hessian = torch.zeros((N,n_batch,8+3, 8+3), dtype=torch.float64)
        hessian[:,:,0,0] = ddC_contouring_dxdx + ddC_lag_dxdx
        hessian[:,:,0,1] = ddC_contouring_dxdy + ddC_lag_dxdy
        hessian[:,:,0,7] = ddC_contouring_dxds + ddC_lag_dxds
        hessian[:,:,1,0] = ddC_contouring_dydx + ddC_lag_dydx
        hessian[:,:,1,1] = ddC_contouring_dydy + ddC_lag_dydy
        hessian[:,:,1,7] = ddC_contouring_dyds + ddC_lag_dyds
        hessian[:,:,2,2] = ddC_steering_dddelta
        hessian[:,:,7,0] = ddC_contouring_dsdx + ddC_lag_dsdx
        hessian[:,:,7,1] = ddC_contouring_dsdy + ddC_lag_dsdy
        hessian[:,:,7,7] = ddC_contouring_dsds + ddC_lag_dsds
            

        #------------------------------------------------- C, c -------------------------------------------
        # hessian matrix * tau vector. Using matmul to do this for last two dims, keeping N, batch
        # This comes from the Taylor approximation, expanding the quadratic term with Hessian will give a linear term.
        C = hessian
        if n_batch == 1:
            c = grad - torch.bmm(hessian.squeeze(1), xu.unsqueeze(-1).squeeze(1)).unsqueeze(1).squeeze(-1)
        else:
            c = grad - torch.matmul(hessian, xu.unsqueeze(-1)).squeeze(-1) 

        if not diff:
            C = C.detach()
            c = c.detach()

        return C, c

                                                     

    @staticmethod
    def compute_cost_terms(
            xu: torch.Tensor,                             # [N+1, n_batch, n_state+n_ctrl]
            centerline: torch.Tensor,                     # centerline: path, width, coeff_x, coeff_y, s_length_cum  
            dt
            ):                                           

        state, control = torch.split(xu, (8, 3), dim=-1)  # state: x, y, delta, v, phi, omega, beta, s,    
                                                          # control: vel_delta, acc, vel_s
        
        x = state[..., 0]                                 # x:         [N+1, n_batch]
        y = state[..., 1]                                 # y:         [N+1, n_batch]
        delta = state[..., 2]                             # delta:     [N+1, n_batch]
        s = state[..., 7]                                 # s:         [N+1, n_batch]
        vel_s = control[..., 2]                           # vel_s:     [N+1, n_batch]
   
        x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds = centerline.center_interpolant(s)

        assert x_virtl.shape == x.shape
        assert y_virtl.shape == y.shape

        cos_phi_virtl = torch.cos(phi_virtl)
        sin_phi_virtl = torch.sin(phi_virtl)
        
        # Cost terms
        ec = sin_phi_virtl * (x - x_virtl) - cos_phi_virtl * (y - y_virtl)
        el = -cos_phi_virtl * (x - x_virtl) - sin_phi_virtl * (y - y_virtl)
        C_contouring = torch.square(ec)                   # C_contouring: [N+1, n_batch]
        C_lag = torch.square(el)                          # C_lag:        [N+1, n_batch]
        C_progress = -vel_s * dt                          # C_progress :  [N+1, n_batch]
        C_steering = torch.square(delta)                  # C_steering :  [N+1, n_batch]
        
        cost_terms = [
            C_contouring, 
            C_lag,
            C_progress,
            C_steering]
        cost_terms = torch.stack(cost_terms, dim=-1)      #[N+1, n_batch, 4]    
    
        return cost_terms


def approx_quadratic_autodiff(T, x, u, Cf, centerline, diff=True):
    """ only for n_batch = 1"""
    with torch.enable_grad():
        tau = torch.cat((x, u), dim=-1).data
        tau = Variable(tau, requires_grad=True)
        costs = list()
        hessians = list()
        grads = list()

        for t in range(T):
            tau_t = tau[t]                                  # tau_t: [n_batch, n_tau]
            cost = Cf(tau_t.unsqueeze(0), centerline)       # cost:  [n_batch]
            #print('cost_t:', cost)
            grad = torch.autograd.grad(cost.sum(), tau_t,   # grad: [n_batch, n_tau]
                                        create_graph=True, retain_graph=True)[0]
            hessian = list()
            for v_i in range(tau.shape[2]):
                hessian.append(
                    torch.autograd.grad(grad[:, v_i].sum(), tau_t,
                                        retain_graph=True)[0]
                )
            hessian = torch.stack(hessian, dim=-1)          # hessian: [n_batch, n_tau, n_tau]
            costs.append(cost)
            grads.append(grad - util.bmv(hessian, tau_t))
            hessians.append(hessian)
            print('grad_autodiff:', grad)
        costs = torch.stack(costs, dim=0)
        grads = torch.stack(grads, dim=0)
        
        hessians = torch.stack(hessians, dim=0)
        if not diff:
            return hessians.data, grads.data, costs.data
        return hessians, grads, costs    