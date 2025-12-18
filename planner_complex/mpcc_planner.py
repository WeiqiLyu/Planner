import torch
import torch.nn as nn
import yaml
from argparse import Namespace
import matplotlib.pyplot as plt
# for gym environment
#from pyglet.gl import GL_POINTS        
import time
import os
import sys
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
#print(parent_folder_path)
sys.path.append(parent_folder_path)

from Planner.dynamic_models import SingleTrackDynamics
from Planner.mpcc_cost_function import MPCC_Cost
from Diff_MPC_Solver.differentiable_mpc import DiffMPC, GradMethods
from Simulation.track_interpolante import CentreLine, find_theta
from Simulation.util import generate_rand

def load_parameter_file_with_extras(file_name, extra_params):
    file_path = f"{parent_folder_path}/Params/{file_name}.yaml"
    with open(file_path, 'r') as file:
        params = yaml.load(file, Loader=yaml.FullLoader)
    for param in extra_params.keys():
        params[param] = extra_params[param]
    return Namespace(**params)


TRAIN = True

class MPCCPlanner(nn.Module):
    def __init__(self, centerline = None, map_name="big_track_new"):
        super(MPCCPlanner, self).__init__()
        self.is_trainable = True
        
        # Centerline
        self.centerline = centerline

        # for gym environment
        self.drawn_waypoints = []
       
        # Parameters
        self.veh_params = load_parameter_file_with_extras("vehicle_dynamic_params", extra_params={})
        self.veh_params_dict = vars(self.veh_params)

        self.planner_params = load_parameter_file_with_extras("MPCC", extra_params={})
        self.planner_params_dict = vars(self.planner_params)
        
        self.N = self.planner_params_dict['N']
        self.dt = self.planner_params_dict['dt']

        self.n_batch = 1
        self.n_state = 8
        self.n_ctrl = 3

        self.u_init = torch.zeros((self.N+1,self.n_batch,self.n_ctrl), dtype=torch.float64) # u_init: [N+1, n_batch, n_ctrl]       
        
        # Dynamics    
        self.dyn_obj = SingleTrackDynamics(dt=self.dt, params = self.veh_params_dict)

        # Weight for MPCC costs
        if TRAIN:
            self.weight_contour = generate_rand(100,300,(1))
            self.weight_lag = generate_rand(400,600,(1))
            self.weight_progress = generate_rand(100,1500,(1))
            self.weight_steer = generate_rand(1,40,(1))
        else:
            self.weight_contour = torch.tensor(self.planner_params_dict['weight_contour'],dtype=torch.float64)
            self.weight_lag = torch.tensor(self.planner_params_dict['weight_lag'],dtype=torch.float64)
            self.weight_progress = torch.tensor(self.planner_params_dict['weight_progress'],dtype=torch.float64)
            self.weight_steer = torch.tensor(self.planner_params_dict['weight_steer'],dtype=torch.float64)

        weights = torch.stack([self.weight_contour, self.weight_lag, self.weight_progress, self.weight_steer],dim=-1).squeeze(0)  # for 4 cost terms
        self.weights = nn.Parameter(weights)

        # Cost
        self.cost_obj = MPCC_Cost(weights=self.weights, dt=self.dt)
        
        # Control Limits
        self.sv_max = torch.tensor(self.planner_params_dict['steer_velocity_max'],dtype=torch.float64)
        self.sv_min = torch.tensor(self.planner_params_dict['steer_velocity_min'],dtype=torch.float64)
        self.a_max = torch.tensor(self.planner_params_dict['acceleration_max'],dtype=torch.float64)
        self.a_min = torch.tensor(self.planner_params_dict['acceleration_min'],dtype=torch.float64)        
        self.pv_max = torch.tensor(self.planner_params_dict['local_path_speed_max'],dtype=torch.float64)
        self.pv_min = torch.tensor(self.planner_params_dict['local_path_speed_min'],dtype=torch.float64)
        
        self.u_upper = torch.stack([self.sv_max, self.a_max, self.pv_max],dim=-1).squeeze(0) 
        self.u_lower = torch.stack([self.sv_min, self.a_min, self.pv_min],dim=-1).squeeze(0) 

        # Planner
        self.mpc_obj = DiffMPC(
            self.n_state, self.n_ctrl, self.N+1,
            u_init=self.u_init,
            u_lower=self.u_lower, 
            u_upper=self.u_upper,
            lqr_iter=self.planner_params_dict['plan_lqr_max_iters'],                       
            verbose=-1,                                                                    # -1 no output, 0 warnings
            exit_unconverged=False,
            detach_unconverged=False,                                                      # Manually detach instead 
            linesearch_decay=0.2,
            max_linesearch_iter=self.planner_params_dict['plan_lqr_max_linesearch_iter'],
            grad_method=GradMethods.ANALYTIC,                                              # GradMethods.ANALYTIC, GradMethods.AUTO_DIFF
            eps=self.planner_params_dict['plan_lqr_eps'],
            n_batch=self.n_batch,                            
        )
    
    def forward(self,x_init_batch, u_init_batch, centerline):
        batch_size = x_init_batch.shape[0]
        self.mpc_obj.n_batch = batch_size
        self.mpc_obj.u_init = u_init_batch.detach()                
        planned_x, planned_u, planned_cost, is_converged, iters = self.mpc_obj(x_init_batch, 
                                                                               self.cost_obj, 
                                                                               self.dyn_obj, 
                                                                               centerline, 
                                                                               return_converged=True)
                                                                               #return_iters = True)

        return planned_x, planned_u
    
    '''
    def render_waypoints(self, e):
        """
        update waypoints being drawn by EnvRenderer
        """

        #points = self.waypoints

        #points = np.vstack((self.centerline.path[:, 0].unsqueeze(-1).numpy(), self.centerline.path[:, 1].unsqueeze(-1).numpy())).T
        points = self.centerline.path.squeeze(-1).numpy()
        
        scaled_points = 50.*points

        for i in range(points.shape[0]):
            if len(self.drawn_waypoints) < points.shape[0]:
                b = e.batch.add(1, GL_POINTS, None, ('v3f/stream', [scaled_points[i, 0], scaled_points[i, 1], 0.]),
                                ('c3B/stream', [183, 193, 222]))
                self.drawn_waypoints.append(b)
            else:
                self.drawn_waypoints[i].vertices = [scaled_points[i, 0], scaled_points[i, 1], 0.]
    '''    

def test_mpcc_planner(map_name):
    """
    Open-loop test for mpcc planner with complex dynamics
    """
    centerline = CentreLine(map_name)
    planner = MPCCPlanner(centerline, map_name)
    N = planner.N
    n_batch = planner.n_batch
    n_state = planner.n_state

    x_init = torch.zeros((n_batch,n_state), dtype=torch.float64)
    pose = generate_rand(-0.2,0.2,(n_batch,3))
    current_position = pose[:, :2].unsqueeze(0)
    theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=0)
    x_init[:,:2]=pose[:, :2]
    x_init[:,4]=pose[:,2]
    x_init[:, -1] = theta_init
    x_init_batch = x_init

    u_init_batch = torch.zeros((N+1,1,3), dtype=torch.float64)

    trajectory_x = [x_init[0,0].numpy()]
    trajectory_y = [x_init[0,1].numpy()]
    trajectory_delta = [x_init[0,2].numpy()]
    trajectory_v = [x_init[0,3].numpy()]
    trajectory_s = [x_init[0,7].numpy()]
    optimal_u = [u_init_batch[0,:,:].squeeze(0).detach().numpy()]
    whole_time = 0
    step_time = []
    for i in range(100):
        start_time = time.time()

        planned_x, planned_u = planner(x_init_batch, u_init_batch, centerline)

        action = planned_u[0].clone()
        x_new =  planner.dyn_obj(x_init_batch, action)        
        current_position = x_new[:, :2].unsqueeze(0)
        theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=closest_idx[0,0].int())
        x_new[:, -1] = theta_init        
        x_init_batch = x_new
        u_init_batch = planned_u[0,:,:].repeat(planner.N + 1, 1, 1)

        end_time = time.time()
        execution_time = end_time - start_time
        step_time.append(execution_time)
        whole_time += execution_time

        trajectory_x.append(x_new[:,0].squeeze(0).detach().numpy())
        trajectory_y.append(x_new[:,1].squeeze(0).detach().numpy())
        trajectory_delta.append(x_new[:,2].squeeze(0).detach().numpy())
        trajectory_v.append(x_new[:,3].squeeze(0).detach().numpy())
        trajectory_s.append(x_new[:,7].squeeze(0).detach().numpy())
        optimal_u.append(planned_u[0,:,:].squeeze(0).detach().numpy())
    
    print('execution time for each step:', step_time)
    print('whole time for 100 steps:', whole_time)

    center = centerline.path
    x_center = center[:, 0]
    y_center = center[:, 1]

    widths = centerline.widths
    norm_vector = centerline.norm_vector
    width_right = widths[:, 0].unsqueeze(1)
    width_left = widths[:, 1].unsqueeze(1)
    bound_r = center + norm_vector * width_right
    bound_l = center - norm_vector * width_left

    plt.plot(x_center, y_center, color = 'red', linestyle = 'dashed')
    plt.plot(bound_r[:, 0], bound_r[:, 1], color = 'black')
    plt.plot(bound_l[:, 0], bound_l[:, 1], color = 'black')
    plt.plot(trajectory_x, trajectory_y, marker = 'o')
    plt.grid()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("planned trajectory")
    plt.show()     
    

    x = [arr.item() for arr in trajectory_x]
    y = [arr.item() for arr in trajectory_y]
    delta = [arr.item() for arr in trajectory_delta]
    v = [arr.item() for arr in trajectory_v]
    s = [arr.item() for arr in trajectory_s]

    print('trajectory:')
    for i in range(len(trajectory_x)):
        print([x[i], y[i], delta[i], v[i], s[i]])

    print('optimal control:')
    for i in range(len(optimal_u)):
        print(optimal_u[i])
    
        


if __name__=='__main__':
    test_mpcc_planner(map_name = 'big_track_new')
    