import torch
import numpy.testing as npt
import os
import sys
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
print(parent_folder_path)
sys.path.append(parent_folder_path)
import yaml
from argparse import Namespace

from utils import util
from system_model import STD_commonroad_torch, STK_commonroad_torch
from utils.track_interpolante import CentreLine, find_progress


def load_parameter_file_with_extras(file_name, extra_params):
    file_path = f"{parent_folder_path}/params/{file_name}.yaml"
    with open(file_path, 'r') as file:
        params = yaml.load(file, Loader=yaml.FullLoader)
    for param in extra_params.keys():
        params[param] = extra_params[param]
    return Namespace(**params)

def test_dynamics():
    torch.manual_seed(0)

    # tuned parameter
    hyperparams = load_parameter_file_with_extras("MPCC", extra_params={})
    hyperparams_dict = vars(hyperparams)

    # vehicle dynamics parameter
    params = load_parameter_file_with_extras("vehicle_dynamic_params", extra_params={})
    params_dict = vars(params)

    centerline = CentreLine("CIIT_klein_gmapping_clean")

    T = 2    
    n_batch = 1
    n_state = 8   
    n_ctrl = 3


    #x_init = torch.tensor(([[1., 2., 3., 4.]]), dtype=torch.float64)
    x_init = torch.tensor(([[1., 2., 0.3, 0.05, 5., 6., 7., 8.]]), dtype=torch.float64)

    u_init = torch.ones(T, n_batch, n_ctrl).type_as(x_init.data)
    #u_init = 1 * torch.rand((T,n_batch,n_ctrl), dtype=torch.float64)

    current_position = x_init[:, :2].unsqueeze(0)
    progress_init, closest_idx = find_progress(current_position, centerline, last_closestIdx=0)
    #print('closest index:', closest_idx)
    x_init[:, -1] = progress_init
    
    
    print(f'x_init: {x_init}')
    print(f'u_init: {u_init}')

    # x_init: [n_batch, n_state]
    assert x_init.ndimension() == 2 and x_init.size(0) == n_batch  
    
    # u_init: [T, n_batch, n_ctrl]
    if u_init is None:
        u = torch.zeros(T, n_batch, n_ctrl).type_as(x_init.data)
    else:
        u = u_init
        if u.ndimension() == 2:
            u = u.unsqueeze(1).expand(T, n_batch, -1).clone()
    u = u.type_as(x_init.data)

    # Dynamics and cost
    dyn_obj = STD_commonroad_torch.SingleTrackDynamics(dt=hyperparams_dict['dt'], params = params_dict)
    #dyn_obj = STK_commonroad_torch.SingleTrackDynamics(dt=hyperparams_dict['dt'], params = params_dict)

    # x: [T, n_batch, n_state]
    x = util.get_traj(T, u, x_init=x_init, dynamics=dyn_obj)
    #print(f'x: {x}')

    new_state = dyn_obj(x_init, u_init[0])
    print(f'new_state_analytical: {new_state}')

    F, f = dyn_obj.linearized(x, u, diff=True)      # len(F) == T-1
    print(f'F: {F}')
    print(f'f: {f}')
    xu = torch.cat((x,u), dim =-1)
    
    new_state_linearized = torch.matmul(F, xu[1:].unsqueeze(-1)).squeeze(-1) + f
    print(f'new_state_linearized: {new_state_linearized}')

    diff_new_state = new_state[1:] - new_state_linearized
    print(f'diff_new_state: {diff_new_state}')  

    F_auto, f_auto = dyn_obj.linearized_autodiff(x, u, diff=True)    
    print(f'F_auto: {F_auto}')
    print(f'f_auto: {f_auto}')

    diff_F = F - F_auto
    diff_f = f - f_auto
    print(f'diff_F: {diff_F}')
    print(f'diff_f: {diff_f}')
    
    npt.assert_allclose(F.data.numpy(), F_auto.data.numpy(), rtol=1e-4)
    npt.assert_allclose(f.data.numpy(), f_auto.data.numpy(), rtol=1e-4)
 

        
if __name__=='__main__':
    test_dynamics()

