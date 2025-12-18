
import numpy as np
import torch 
from Simulation.track_interpolante import CentreLine, find_theta
import os



# color setting
red_orange = "#ff3f34"
jade_dust = "#00d8d6"
minty_green = "#0be881"
chrome_yellow = "#ffa801"
disco_ball = "#0fbcf9"
free_speech = "#3c40c6"
high_pink = "#ef5777"
vibe_yellow = "#ffd32a"
periwinkle = "#575fcf"
sunset_orange = "#ff5e57"
sweedish_green = "#05c46b"
london_square = "#808e9b"
fresh_t = "#34e7e4"
nartjie = "#ffc048"
sizzling_red = "#f53b57"
megaman = "#4bcffa"
yerieal_yellow = "#ffdd59"
fresh_turquoise = "#34e7e4"
lighter_purple = "#a55eea"
good_grey = "#485460"


def load_trajectory(file_path):
    trajectory = np.loadtxt(file_path, delimiter=",", skiprows=1)
    x = trajectory[:,0]
    y = trajectory[:,1]
    phi = trajectory[:,2]
    steering = trajectory[:,3]
    velocity = trajectory[:,4]
    planner_time = trajectory[:,5]
    odom_time = trajectory[:,6]


    centerline = CentreLine(map_name='big_track_new')
    lap_length = centerline.s_length_cum[-1].detach().numpy()

    x_tensor = torch.tensor(x,dtype=torch.float64).unsqueeze(1)
    y_tensor = torch.tensor(y,dtype=torch.float64).unsqueeze(1)
    current_position = torch.cat((x_tensor,y_tensor), dim=-1)
    theta_tensor, closest_idx = find_theta(current_position, centerline, last_closestIdx=0)
    theta = theta_tensor.detach().numpy()
    theta_init = theta[0]
    theta_cum = [theta[0]]
    lap_num = 0
    for i in range(len(theta)-1):
        if abs(theta[i+1]-theta[i])>16:
            lap_num += 1
        theta_cum.append(lap_num * lap_length + theta[i+1])
    theta_cum = theta_cum[:]-theta_init
    
    center = centerline.path
    x_center = center[:, 0]
    y_center = center[:, 1]
    x_center=torch.cat((x_center,x_center[0].unsqueeze(0)))
    y_center=torch.cat((y_center,y_center[0].unsqueeze(0)))

    widths = centerline.widths
    norm_vector = centerline.norm_vector
    width_right = widths[:, 0].unsqueeze(1)
    width_left = widths[:, 1].unsqueeze(1)
    bound_r = center + norm_vector * width_right
    bound_l = center - norm_vector * width_left
    bound_r=torch.cat((bound_r,bound_r[0,:].unsqueeze(0)))
    bound_l=torch.cat((bound_l,bound_l[0,:].unsqueeze(0)))

    return x, y, phi, theta_cum, steering, velocity, planner_time, odom_time, x_center, y_center, bound_r, bound_l

def count_laptime(theta_cum, odom_time):
    #index = np.argmax(theta_cum > 0.1)                      # Please uncomment for real car tests
    #theta_cum = theta_cum[index:]
    #theta_cum = theta_cum - theta_cum[0]
    centerline = CentreLine(map_name='big_track_new')
    lap_length = centerline.s_length_cum[-1].detach().numpy()
    
    complete_loop_start_index = 0
    complete_loop_start_distance = 0
    complete_loop_times = []

    for i, distance in enumerate(theta_cum):
        if distance - complete_loop_start_distance >= lap_length:
            complete_loop_end_index = i
            complete_loop_end_distance = distance
            complete_loop_time = np.sum(odom_time[complete_loop_start_index:complete_loop_end_index + 1])
            complete_loop_times.append(complete_loop_time)
            complete_loop_start_index = complete_loop_end_index
            complete_loop_start_distance = complete_loop_end_distance
    
    return complete_loop_times


if __name__=='__main__': 
    data_folder_path = '/home/f1tenth/f1tenth_E2E_racing/sim'      # Change address based on actual data address
    plot_folder_path = '/home/f1tenth/f1tenth_E2E_racing/sim'

    file_name_list  = os.listdir(data_folder_path)
    lap_times_dict = {}
    for file_name in file_name_list:
        if file_name.split(".")[1] == 'csv':
            file_name_ = file_name.split(".")[0]
            file_path = data_folder_path + '/' + file_name
            save_path = plot_folder_path + '/' + file_name_

            key = file_name_.split("data_")[1]
            key = key.split("_sim")[0]
            key = key.split("_middle")[0]
            key = key.replace('_',',')
            x, y, phi, theta, steering, velocity, planner_time, odom_time,  x_center, y_center, bound_r, bound_l = load_trajectory(file_path)
            lap_times = count_laptime(theta, odom_time)
            lap_times_dict[key] = lap_times
    print(lap_times_dict)



    average_times = {param: np.mean(times) for param, times in lap_times_dict.items()}
    print(average_times)
