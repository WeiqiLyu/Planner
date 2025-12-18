import torch
import yaml
from argparse import Namespace

import os
import sys
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)

from utils.track_interpolante import CentreLine, find_progress
from utils.util import get_traj
from system_model import STD_commonroad_torch, STK_commonroad_torch
from cost.mpcc_cost import approx_quadratic_autodiff, create_mpcc_cost
from planner.mpcc_STD_cost_function import MPCC_Cost
        
def load_parameter_file_with_extras(file_name, extra_params):
    file_path = f"{parent_folder_path}/params/{file_name}.yaml"
    with open(file_path, 'r') as file:
        params = yaml.load(file, Loader=yaml.FullLoader)
    for param in extra_params.keys():
        params[param] = extra_params[param]
    return Namespace(**params)

def test_cost(map_name):
    # tuned parameter
    planner_params = load_parameter_file_with_extras("MPCC", extra_params={})
    planner_params_dict = vars(planner_params)
    for key, value in planner_params_dict.items():
        planner_params_dict[key] = torch.tensor(value, dtype=torch.float)

    # vehicle dynamics parameter
    veh_params = load_parameter_file_with_extras("vehicle_dynamic_params", extra_params={})
    veh_params_dict = vars(veh_params)
    for key, value in veh_params_dict.items():
        veh_params_dict[key] = torch.tensor(value, dtype=torch.float)

    T = 2
    n_batch = 1
    n_state = 8   #8
    n_ctrl = 3
    weight_contour = planner_params_dict['weight_contour']
    weight_lag = planner_params_dict['weight_lag']
    weight_progress = planner_params_dict['weight_progress']
    weight_steer = planner_params_dict['weight_steer']   
    weights = torch.tensor(([weight_contour, weight_lag, weight_progress, weight_steer]), dtype=torch.float64)
    
    #weights = torch.tensor(([0.1,0.2,0.3,0.4]), dtype=torch.float64)    # weights_dim = 4

    #x_init = 10 * torch.rand((n_batch,n_state), dtype=torch.float64)
    #u_init = 10 * torch.rand((T,n_batch,n_ctrl), dtype=torch.float64)
    centerline = CentreLine(map_name)
    #x_init = torch.tensor(([[1., 2., 3., 4., 5., 6., 7., 8.],[2., 3., 4., 5., 6., 7., 8., 9.]]), dtype=torch.float64)
    x_init = torch.tensor(([[1., 2., 3., 4., 5., 6., 7., 8.]]), dtype=torch.float64)
    #x_init = torch.tensor(([[1., 2., 0., 0.],[2., 3., 0., 0.]]), dtype=torch.float64)
    #x_init = torch.tensor(([[1., 2., 0., 0.]]), dtype=torch.float64)
    current_position = x_init[:, :2].unsqueeze(0)
    s_init, closest_idx = find_progress(current_position, centerline, last_closestIdx=0)
    print('closest index:', closest_idx)
    x_init[:, -1] = s_init

    #u_init = torch.tensor(([[[1., 2., 3.,],[2.,3.,4.]],[[2., 3.,4.],[3.,4.,5.]]]), dtype=torch.float)
    u_init = torch.ones(T, n_batch, n_ctrl).type_as(x_init.data)
    #u_init = torch.tensor(([1., 2., 3.,]), dtype=torch.float64)

    print(f'x_init: {x_init}')
    print(f'u_init: {u_init}')

    # x_init: [n_batch, n_state]
    assert x_init.ndimension() == 2 and x_init.size(0) == n_batch  
    
    # u_init: [T, n_batch, n_ctrl]
    assert u_init.ndimension() == 3 and u_init.size(0) == T

    # Dynamics and cost
    dyn_obj = STD_commonroad_torch.SingleTrackDynamics(dt=planner_params_dict['dt'], params = veh_params_dict)
    #dyn_obj = STK_commonroad_torch.SingleTrackDynamics(dt=planner_params_dict['dt'], params = veh_params_dict)

    x = get_traj(T, u_init, x_init, dyn_obj)
    print('x:', x)
    x_new = x[1]
    current_position_new = x_new[:, :2].unsqueeze(0)
    s_new, closest_idx_new = find_progress(current_position_new, centerline, last_closestIdx=closest_idx[0, 0].int())    
    print('s_new:', s_new)
    print('closest index_new:', closest_idx_new)

    s_virtl = x_new[:, -1]
    print('s_virtl:', s_virtl)

    diff_s = s_new - s_virtl
    print('diff_s:', diff_s)

    xu = torch.cat((x, u_init), -1)

    #cost = MPCC_Cost(weights=weights, dt = planner_params_dict['dt'])
    cost = create_mpcc_cost('dynamic', weights, planner_params_dict['dt'])
    weighted_sum_objs = cost(xu, centerline, keep_components=False)                          #[N+1, n_batch]
    total_obj = torch.sum(weighted_sum_objs, dim=0)                   #[n_batch]

    print(f'weighted sum of cost terms: {weighted_sum_objs} ')

    weighted_objs = cost(xu, centerline, keep_components=True)        #[N+1, n_batch, 4]
    print(f'weighted components of cost terms: {weighted_objs} ')

    print(f'sum of costs: {total_obj}')

def test_approximate_cost(map_name):
    # only for n_batch = 1
    # tuned parameter
    planner_params = load_parameter_file_with_extras("MPCC", extra_params={})
    planner_params_dict = vars(planner_params)
    for key, value in planner_params_dict.items():
        planner_params_dict[key] = torch.tensor(value, dtype=torch.float)

    # vehicle dynamics parameter
    veh_params = load_parameter_file_with_extras("vehicle_dynamic_params", extra_params={})
    veh_params_dict = vars(veh_params)
    for key, value in veh_params_dict.items():
        veh_params_dict[key] = torch.tensor(value, dtype=torch.float)

    T = 1
    n_batch = 1
    n_state = 4   #8
    n_ctrl = 3
    weight_contour = planner_params_dict['weight_contour']
    weight_lag = planner_params_dict['weight_lag']
    weight_progress = planner_params_dict['weight_progress']
    weight_steer = planner_params_dict['weight_steer']   
    #weights = torch.tensor([weight_contour, weight_lag, weight_progress, weight_steer])    
    weights = torch.tensor(([0.1,0.2,0.3,0.4]), dtype=torch.float64)    # weights_dim = 4

    centerline = CentreLine(map_name)

    x_init = torch.tensor(([[1.1, -0.35, 3., 4., 5., 6., 7., 8.]]), dtype=torch.float)
    #x_init = torch.tensor(([[0., 0., 0., 0.]]), dtype=torch.float)
    current_position = x_init[:, :2].unsqueeze(0)
    s_init, closest_idx = find_progress(current_position, centerline, last_closestIdx=0)
    print('closest index:', closest_idx)
    x_init[:, -1] = s_init

    #u_init = torch.tensor(([[[0.1, 2., 3.,]],[[0.2, 3.,4.]]]), dtype=torch.float)
    u_init = torch.tensor(([[[0.1, 2., 3.,]]]), dtype=torch.float)

    # x_init: [n_batch, n_state]
    assert x_init.ndimension() == 2 and x_init.size(0) == n_batch  
    
    # u_init: [T, n_batch, n_ctrl]
    assert u_init.ndimension() == 3 and u_init.size(0) == T

    # Dynamics and cost
    #dyn_obj = STD_commonroad_torch.SingleTrackDynamics(dt=planner_params_dict['dt'], params = veh_params_dict)
    dyn_obj = STD_commonroad_torch.SingleTrackDynamics(dt=planner_params_dict['dt'], params = veh_params_dict)
    x = get_traj(T, u_init, x_init, dyn_obj)
    print('x:', x)

    #______________________________________analytically computed cost________________________________________________
    #cost = MPCC_Cost(weights=weights, dt = planner_params_dict['dt'])
    cost = create_mpcc_cost('dynamic', weights, planner_params_dict['dt'])
    cost_T = cost(torch.cat((x,u_init), dim = -1), centerline)
    print('cost:', cost_T)

    C, c= cost.approx_quadratic(x, u_init, centerline, diff=True)
    print('C:', C)
    print('c:', c)

    tau = torch.cat((x,u_init), dim = -1)      # tau: T, n_batch, n_state+n_ctrl
    quad = 0.5* tau.bmm(C.squeeze(1)).bmm(tau.squeeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
    grad = tau.bmm(C.squeeze(1)) + c

    linear = tau.bmm(c.squeeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
    appro_cost = quad + linear - tau.bmm(grad.squeeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1) 
    print('approximated cost:', appro_cost)
    
    #__________________________________________auto_diff computed cost_______________________________________________
    C_auto, c_auto, cost_auto = approx_quadratic_autodiff(T, x, u_init, cost, centerline, diff=True)

    print('C_auto:', C_auto)
    print('c_auto:', c_auto)
    print('cost_auto:', cost_auto)

    quad_auto =  0.5 * tau.bmm(C_auto.squeeze(1)).bmm(tau.squeeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
    grad_auto = tau.bmm(C_auto.squeeze(1)) + c_auto
    linear_auto = tau.bmm(c_auto.squeeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
    appro_cost_auto = quad_auto + linear_auto- tau.bmm(grad_auto.squeeze(1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
    print('approximated cost_auto:', appro_cost_auto)


    C_diff = C - C_auto
    c_diff = c - c_auto

    print('C_diff:', C_diff)
    print('c_diff:', c_diff)

 

if __name__=='__main__':  
    #test_cost(map_name = 'CIIT_klein_gmapping_clean')

    test_approximate_cost(map_name = 'CIIT_klein_gmapping_clean')
