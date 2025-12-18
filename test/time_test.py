import cProfile  
import pstats
from io import StringIO
import torch
import matplotlib.pyplot as plt
import time
import csv
import os
import sys
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
#print(parent_folder_path)
sys.path.append(parent_folder_path)

#from Planner import  mpcc_planner
from Planner_simple import  mpcc_planner
from Controller import cbf_controller
from Simulation.track_interpolante import CentreLine,find_theta
from Simulation.util import generate_rand


def test_mpcc_planner(planner):                                         
    N = planner.N
    centerline = planner.centerline
    n_batch = planner.n_batch
    n_state = planner.n_state

    x_init = torch.zeros((n_batch,n_state), dtype=torch.float64)

    pose = generate_rand(-0.2,0.2,(n_batch,3))

    current_position = pose[:, :2].unsqueeze(0)
    theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=0)
    x_init[:,:2]=pose[:, :2]
    x_init[:,2]=pose[:,2]
    x_init[:, -1] = theta_init
    print(x_init.device)


    x_init_batch = x_init
    u_init_batch = torch.zeros((N+1,1,3), dtype=torch.float64)

    trajectory_x = [x_init[0,0].numpy()]
    trajectory_y = [x_init[0,1].numpy()]

    recorded_data = []

    for i in range(60):
        start_time = time.time()
        planned_x, planned_u = planner(x_init_batch, u_init_batch, centerline)
        end_time = time.time()
        execution_time = end_time - start_time
        data = {
        "pose_x": x_init_batch[:,0].squeeze(0).detach().numpy(),
        "pose_y": x_init_batch[:,1].squeeze(0).detach().numpy(),
        "pose_phi": x_init_batch[:,2].squeeze(0).detach().numpy(),
        "progress": x_init_batch[:,3].squeeze(0).detach().numpy(),
        "steering_angle": planned_u[0,:,0].squeeze(0).detach().numpy(),
        "velocity": planned_u[0,:,1].squeeze(0).detach().numpy(),
        "vel_progress": planned_u[0,:,2].squeeze(0).detach().numpy(),
        "planner_time": execution_time}
        recorded_data.append(data)        
        x_new =  planner.dyn_obj(x_init_batch, planned_u[0])
        
        current_position = x_new[:, :2].unsqueeze(0)
        theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=closest_idx[0,0].int())
        x_new[:, -1] = theta_init        
        
        x_init_batch = x_new
        u_init_batch = planned_u[0,:,:].repeat(planner.N + 1, 1, 1)

        trajectory_x.append(x_new[:,0].squeeze(0).detach().numpy())
        trajectory_y.append(x_new[:,1].squeeze(0).detach().numpy())

    filename = "recorded_data.csv"
    export_data_to_csv(filename, recorded_data)  

    return trajectory_x, trajectory_y


def test_cbf_controller(planner, controller):
    N = controller.N
    centerline = controller.centerline
    n_batch = planner.n_batch
    n_state = planner.n_state

    x_init = torch.zeros((n_batch,n_state), dtype=torch.float64)

    pose = generate_rand(-0.2,0.2,(n_batch,3))

    current_position = pose[:, :2].unsqueeze(0)
    theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=0)
    x_init[:,:2]=pose[:, :2]
    x_init[:,2]=pose[:,2]
    x_init[:, -1] = theta_init
    print(x_init.device)

    x_init_batch = x_init
    u_init_batch = torch.zeros((N+1,1,3), dtype=torch.float64)

    trajectory_x = [x_init[0,0].numpy()]
    trajectory_y = [x_init[0,1].numpy()]

    optimal_traj_x = [x_init[0,0].numpy()]
    optimal_traj_y = [x_init[0,1].numpy()]

    recorded_data = []

    for i in range(60):
        start_time = time.time()
        planned_x, planned_u = planner(x_init_batch, u_init_batch, centerline)
        optimal_traj_x.append(planned_x[:,:,0].squeeze(0).detach().numpy()) 
        optimal_traj_y.append(planned_x[:,:,1].squeeze(0).detach().numpy()) 
        optimal_x, optimal_u = controller(x_init_batch, u_init_batch, planned_x, planned_u, centerline)
        end_time = time.time()
        execution_time = end_time - start_time
        data = {
        "pose_x": x_init_batch[:,0].squeeze(0).detach().numpy(),
        "pose_y": x_init_batch[:,1].squeeze(0).detach().numpy(),
        "pose_phi": x_init_batch[:,2].squeeze(0).detach().numpy(),
        "progress": x_init_batch[:,3].squeeze(0).detach().numpy(),
        "steering_angle": planned_u[0,:,0].squeeze(0).detach().numpy(),
        "velocity": planned_u[0,:,1].squeeze(0).detach().numpy(),
        "vel_progress": planned_u[0,:,2].squeeze(0).detach().numpy(),
        "planner_time": execution_time}
        recorded_data.append(data)

        x_new =  planner.dyn_obj(x_init_batch, optimal_u[0])
        
        current_position = x_new[:, :2].unsqueeze(0)
        theta_init, closest_idx = find_theta(current_position, centerline, last_closestIdx=closest_idx[0,0].int())
        x_new[:, -1] = theta_init   

        x_init_batch = x_new
        u_init_batch =  optimal_u[0,:,:].repeat(planner.N + 1, 1, 1)

        trajectory_x.append(x_new[:,0].squeeze(0).detach().numpy())
        trajectory_y.append(x_new[:,1].squeeze(0).detach().numpy())

    filename = "recorded_data.csv"
    export_data_to_csv(filename, recorded_data)  

    return trajectory_x, trajectory_y, optimal_traj_x, optimal_traj_y

def export_data_to_csv(filename, recorded_data):
    """
    Export the recorded data to csv file
    """
    with open(filename, "a", newline="") as csvfile:
        fieldnames = ["pose_x", "pose_y", "pose_phi", "progress", "steering_angle", "velocity", "vel_progress", "planner_time"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if csvfile.tell() == 0:
            writer.writeheader()
        for data in recorded_data:
            writer.writerow(data)
    print("Recorded data exported to", filename)


if __name__ == "__main__":
    pr = cProfile.Profile()
    pr.enable()
    
    map_name = 'big_track_new'

    centerline = CentreLine(map_name = map_name)
    
    planner = mpcc_planner.MPCCPlanner(centerline, map_name)             # pnqp(only with box constraints)
    #trajectory_x, trajectory_y = test_mpcc_planner(planner)
    
    #planner = mpcc_planner_new.MPCCPlanner(centerline,map_name)         # cddp (with boundary constraints on state)
    #trajectory_x, trajectory_y = test_mpcc_planner(planner)
    
    controller = cbf_controller.CBFController(centerline, map_name)
    trajectory_x, trajectory_y, optimal_traj_x, optimal_traj_y = test_cbf_controller(planner, controller)

    pr.disable()
    s = StringIO()
    sortby = 'cumulative'
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(50)

    print(s.getvalue())
 
    center = planner.centerline.path
    x_center = center[:, 0].cpu()
    y_center = center[:, 1].cpu()

    widths = planner.centerline.widths
    norm_vector = planner.centerline.norm_vector
    width_right = widths[:, 0].unsqueeze(1)
    width_left = widths[:, 1].unsqueeze(1)
    bound_r = center + norm_vector * width_right
    bound_l = center - norm_vector * width_left

    plt.plot(x_center, y_center, color = 'red', linestyle = 'dashed')
    plt.plot(bound_r[:, 0].cpu(), bound_r[:, 1].cpu(), color = 'black')
    plt.plot(bound_l[:, 0].cpu(), bound_l[:, 1].cpu(), color = 'black')
    for i in range(len(optimal_traj_x)):
        plt.plot(optimal_traj_x[i], optimal_traj_y[i], marker = '*')
    plt.plot(trajectory_x, trajectory_y, marker = 'o')
    plt.grid()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("planned trajectory")
    plt.show() 
