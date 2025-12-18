
import torch
import torch.optim as optim
from torch.autograd import gradcheck
import sys
import os
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)


from Simulation.track_interpolante import CentreLine, find_theta
from Simulation import laser_torch
from Simulation.util import generate_rand
from Planner.mpcc_planner import MPCCPlanner
#from Planner_simple.mpcc_planner import MPCCPlanner
from Controller.cbf_controller import CBFController



def get_index(track_x,track_y, pos_x, pos_y):
    distanceX = track_x - pos_x                                         # (n_point, N+1, n_batch)
    distanceY = track_y - pos_y 
    squared_distance_array = distanceX**2 + distanceY**2
    # find closest point
    e = torch.min(squared_distance_array, dim = 0)
    return e 


def check_vehicle_collision(pose, veh_params, orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt):
    length = torch.tensor([veh_params['length']],dtype=torch.float64)
    width = torch.tensor([veh_params['width']],dtype=torch.float64)
    rotation_mtx = torch.stack([
        torch.stack([torch.cos(pose[:,2]), -torch.sin(pose[:,2])],axis=-1), 
        torch.stack([torch.sin(pose[:,2]), torch.cos(pose[:,2])],axis=-1)
        ],dim=-1)

    pts = torch.stack([
        torch.stack([length/2, width/2],axis=1), 
        torch.stack([length/2, -width/2],axis=1), 
        torch.stack([-length/2, width/2],axis=1), 
        torch.stack([-length/2, -width/2],axis=1)
        ],axis=1)

    pts = torch.bmm(pts, rotation_mtx) + pose[:,0:2].unsqueeze(1)
    
    pts = pts.squeeze(0)

    for i in range(4):
        if laser_torch.check_location(pts[i, :],orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt):
            print("Collision!")
            return True
    return False

def compute_loss_complex(planner, map_name):            
    """
    Loss for complex dynamics and corresponding complex planner (8 states, 3 control inputs)
    Loss: progress after 40 steps
    """
    N = planner.N                                                       
    n_batch = planner.n_batch
    n_state = planner.n_state              # n_state = 8
    n_ctrl = planner.n_ctrl                # n_ctrl = 3
    centerline = planner.centerline
    veh_params = planner.veh_params_dict


    x_init = torch.zeros((n_batch,n_state), dtype=torch.float64)
    pose = generate_rand(-0.2,0.2,(n_batch,3))
    current_position = pose[:, :2].unsqueeze(0)
    theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=0)
    x_init[:,:2]= pose[:, :2]
    x_init[:,4] = pose[:, -1]
    x_init[:, -1] = theta_init
    print("Initial Position:",x_init)

    s_init = theta_init.clone().detach()
    if s_init > 16.0:
        s_init = s_init - centerline.s_length_cum[-1].detach()
        
    x_init_batch = x_init
    u_init_batch = torch.zeros((N+1,n_batch,n_ctrl), dtype=torch.float64)

    x_init_batch.requires_grad_()
    u_init_batch.requires_grad_()
    orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt = laser_torch.set_map(map_name)

    done = check_vehicle_collision(pose, veh_params, orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt)
    i=0
    while not done and i<40:
        planned_x, planned_u = planner(x_init_batch, u_init_batch, centerline)   
        x_new =  planner.dyn_obj(x_init_batch, planned_u[0])
        current_position = x_new[:, :2].unsqueeze(0)
        theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=closest_idx[0,0].int())
        x_new[:, -1] = theta_init   

        x_init_batch = x_new
        u_init_batch =  planned_u[0,:,:].repeat(planner.N + 1, 1, 1)

        pose = torch.stack([x_init_batch[:, 0], x_init_batch[:, 1], x_init_batch[:, 4]],dim=-1)
        done = check_vehicle_collision(pose, veh_params, orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt)

        i+=1
    
    loss = -x_init_batch[0,-1]+s_init

    return loss    

def compute_loss_simple(planner, map_name):                                 
    """
    Loss for simple dynamics and corresponding simple planner (4 states, 3 control inputs)
    Loss: progress after 40 steps
    """    
    N = planner.N                                                      
    n_batch = planner.n_batch
    n_state = planner.n_state              # n_state = 4
    n_ctrl = planner.n_ctrl                # n_ctrl = 3
    centerline = planner.centerline
    veh_params = planner.veh_params_dict

    x_init = torch.zeros((n_batch,n_state), dtype=torch.float64)
    pose = generate_rand(-0.2,0.2,(n_batch,3))
    current_position = pose[:, :2].unsqueeze(0)
    theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=0)
    x_init[:,:3]=pose
    x_init[:, -1] = theta_init
    print("Initial Position:",x_init)

    s_init = theta_init.clone().detach()
    if s_init > 16.0:
        s_init = s_init - centerline.s_length_cum[-1].detach()

    x_init_batch = x_init
    u_init_batch = torch.zeros((N+1,n_batch,n_ctrl), dtype=torch.float64)
    
    x_init_batch.requires_grad_()
    u_init_batch.requires_grad_()
    orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt = laser_torch.set_map(map_name)

    done = check_vehicle_collision(pose, veh_params, orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt)
    i=0

    while not done and i<40:
        planned_x, planned_u = planner(x_init_batch, u_init_batch, centerline)   
        x_new =  planner.dyn_obj(x_init_batch, planned_u[0])
        current_position = x_new[:, :2].unsqueeze(0)
        theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=closest_idx[0,0].int())
        x_new[:, -1] = theta_init   

        x_init_batch = x_new
        u_init_batch =  planned_u[0,:,:].repeat(planner.N + 1, 1, 1)

        pose = x_init_batch[:, :3]
        done = check_vehicle_collision(pose, veh_params, orig_x, orig_y, orig_c, orig_s, map_height, map_width, map_resolution, dt)

        i+=1
    
    loss = -x_init_batch[0,3]+s_init

    return loss




def train(planner, map_name):
    for param in planner.parameters():
        param.requires_grad = True  

    # optimizer    
    optimizer = optim.Adam(planner.parameters(), lr=0.01)
    
    prev_loss = 0
    not_improved_nr = 0
    num_epochs = 9
    num_steps =200
    step =0

    for epoch in range(num_epochs):
        total_loss = 0

        while step < num_steps and not_improved_nr < 5 :
            optimizer.zero_grad()  

            loss = compute_loss_complex(planner, map_name)    
            #loss = compute_loss_simple(planner, map_name)               # remember switsch to Planner_simple

            diff_loss = prev_loss - loss
            if diff_loss < 0.01:
                not_improved_nr +=1
            else:
                not_improved_nr = 0
            prev_loss = loss

            loss.backward(retain_graph = True)   
            
            # check gradients
            for param in planner.parameters():
                if param.grad is None:
                    print("No gradients!")
                if param.grad is not None and torch.isnan(param.grad).any():
                    print(param.grad)
                    print("NaN found in gradients!") 
                else:
                    print("Gradient:", param.grad.float().detach().cpu().numpy())

            optimizer.step()  
            total_loss += loss.item()

            weights_value = planner.weights.data
            print("weights:", weights_value)

            step +=1
            print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                        .format(epoch, num_epochs, step, num_steps, loss.item())) 

        step = 0   
        not_improved_nr = 0
        avg_loss = total_loss / num_steps

        print("Epoch {}, Average Loss: {}".format(epoch, avg_loss))





if __name__ == "__main__":
    map_name='big_track_new'
    centerline = CentreLine(map_name)

    # Initialize planner
    planner = MPCCPlanner(centerline,map_name) 

    # Initialize controller
    controller = CBFController(centerline,map_name)
 
    # Training
    train(planner,map_name)
