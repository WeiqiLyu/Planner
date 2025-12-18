import torch
import yaml
from argparse import Namespace
import matplotlib.pyplot as plt
import os
import sys
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
#print(parent_folder_path)
sys.path.append(parent_folder_path)

from Planner_simple.dynamic_models import SingleTrackDynamics
from Planner_simple.mpcc_cost_function import MPCC_Cost
#from Planner.dynamic_models import SingleTrackDynamics
#from Planner.mpcc_cost_function import MPCC_Cost
from Diff_MPC_Solver.differentiable_mpc import DiffMPC, GradMethods
from Simulation.track_interpolante import CentreLine, find_theta


def load_parameter_file_with_extras(file_name, extra_params):
    file_path = f"{parent_folder_path}/Params/{file_name}.yaml"
    with open(file_path, 'r') as file:
        params = yaml.load(file, Loader=yaml.FullLoader)
    for param in extra_params.keys():
        params[param] = extra_params[param]
    return Namespace(**params)

class MPCCPlanner:
    def __init__(self, map_name="big_track_new"):
        # Centerline
        self.centerline = CentreLine(map_name)
        
        # Parameters
        self.veh_params = load_parameter_file_with_extras("vehicle_dynamic_params", extra_params={})
        veh_params_dict = vars(self.veh_params)

        self.planner_params = load_parameter_file_with_extras("MPCC", extra_params={})
        planner_params_dict = vars(self.planner_params)    

        self.N = planner_params_dict['N']
        self.dt = planner_params_dict['dt']

        self.n_batch = 1
        self.n_state = 4   # 8
        self.n_ctrl = 3

        # Initialization   
        self.x_init = torch.zeros((self.n_batch,self.n_state), dtype=torch.float)      # x_init: [n_batch, n_state]
        current_position = self.x_init[:, :2].unsqueeze(0)                             # current_position: [N+1, n_batch, 2]
        theta_init, closest_idx = find_theta(current_position, self.centerline, last_closestIdx=0)
        self.x_init[:, -1] = theta_init

        self.u_init = torch.zeros((self.N+1,self.n_batch,self.n_ctrl), dtype=torch.float) # u_init: [N+1, n_batch, n_ctrl]       
        
        # Dynamics    
        self.dyn_obj = SingleTrackDynamics(dt=self.dt, params = veh_params_dict)

        # Weight for MPCC costs
        weight_contour = planner_params_dict['weight_contour']
        weight_lag = planner_params_dict['weight_lag']
        weight_progress = planner_params_dict['weight_progress']
        weight_steer = planner_params_dict['weight_steer']
        weights = torch.tensor([weight_contour, weight_lag, weight_progress, weight_steer])  # for 4 cost terms

        # Cost
        self.cost_obj = MPCC_Cost(weights=weights)
        
        # Control Limits
        self.u_upper = torch.tensor([planner_params_dict['steer_max'], planner_params_dict['speed_max'], planner_params_dict['local_path_speed_max']])
        self.u_lower = torch.tensor([planner_params_dict['steer_min'], planner_params_dict['speed_min'], planner_params_dict['local_path_speed_min']]) 

        # Planner
        self.mpc_obj = DiffMPC(
            self.n_state, self.n_ctrl, self.N+1,
            u_init=self.u_init,
            u_lower=self.u_lower, 
            u_upper=self.u_upper,
            lqr_iter=planner_params_dict['plan_lqr_max_iters'],                      
            verbose=1,                                                               # no output, 0 warnings
            exit_unconverged=False,
            detach_unconverged=False,                                                # Manually detach instead 
            linesearch_decay=0.2,
            max_linesearch_iter=planner_params_dict['plan_lqr_max_linesearch_iter'],
            grad_method=GradMethods.ANALYTIC,                                        # GradMethods.ANALYTIC, GradMethods.AUTO_DIFF
            eps=planner_params_dict['plan_lqr_eps'],
            n_batch=self.n_batch,                    
        )

    def plan(self,x_init_batch, u_init_batch, centerline):
        batch_size = x_init_batch.shape[0]
        self.mpc_obj.n_batch = batch_size
        self.mpc_obj.u_init = u_init_batch.detach()                
        planned_x, planned_u, planned_cost, is_converged, iters = self.mpc_obj(x_init_batch, 
                                                                               self.cost_obj, 
                                                                               self.dyn_obj, 
                                                                               centerline, 
                                                                               return_converged=True)
                                                                               #return_iters = True)
        print('planned_x:', planned_x)
        print('planned_u:', planned_u)

        center = centerline.path
        x_center = center[:, 0]
        y_center = center[:, 1]

        x = planned_x[:,:, 0].squeeze(-1).detach().numpy()
        y = planned_x[:,:, 1].squeeze(-1).detach().numpy()

        plt.plot(x_center, y_center, color = 'red', linestyle = 'dashed')
        plt.plot(x, y, marker = 'o')
        #plt.plot(x_virtl[:, 1].detach().numpy(), y_virtl[:,1].detach().numpy(), marker = '*')
        plt.grid()
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title("planned trajectory")
        plt.show()        

        planned_x = self.mpc_obj.detach_unconverged_tensor(planned_x, is_converged)
        planned_u = self.mpc_obj.detach_unconverged_tensor(planned_u, is_converged)

        self.mpc_obj.u_init = None
        iters['mpc_converged'] = torch.ones_like(is_converged)  # only to report for eval stats


def test_mpcc_planner_single_step(map_name):
    planner = MPCCPlanner(map_name)

    centerline = planner.centerline
    x_init = torch.tensor(([[1.1, -0.35, 0., 0.]]), dtype=torch.float)
    current_position = x_init[:, :2].unsqueeze(0)
    theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=0)
    x_init[:, -1] = theta_init
    x_init_batch = x_init

    u_init_batch = torch.zeros((5,1,3), dtype=torch.float)

    planner.plan(x_init_batch, u_init_batch, centerline)

if __name__=='__main__':
    test_mpcc_planner_single_step(map_name = 'big_track_new')
  