import matplotlib.pyplot as plt
import numpy as np
import torch 
from matplotlib.collections import LineCollection
from Simulation.track_interpolante import CentreLine, find_theta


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
    theta_cum = [theta[0]]
    lap_num = 0
    for i in range(len(theta)-1):
        if abs(theta[i+1]-theta[i])>16:
            lap_num += 1
        theta_cum.append(lap_num * lap_length + theta[i+1])
    if theta_cum[0]> 16:
        theta_cum = theta_cum[:]-lap_length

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


def plot_path_with_velocity_profile(x_center, y_center, bound_r, bound_l, x, y, v, save_path):
    plt.figure(1)#plt.figure(figsize=(16, 9))
    plt.clf()    
    plt.rc('font', size=15)
    plt.plot(x_center, y_center, color = 'red', linestyle = 'dashed')
    plt.plot(bound_r[:, 0], bound_r[:, 1], color = 'black')
    plt.plot(bound_l[:, 0], bound_l[:, 1], color = 'black')
    
    points = np.concatenate([x[:,None], y[:,None]], axis=1)
    points = points.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(1.5, 1.9)
    lc = LineCollection(segments, cmap='jet', norm=norm)
    lc.set_array(v)
    lc.set_linewidth(5)
    line = plt.gca().add_collection(lc)
    cbar = plt.colorbar(line,fraction=0.046, pad=0.04, shrink=0.99)
    cbar.ax.tick_params(labelsize=15)
    plt.gca().set_aspect('equal', adjustable='box')

    plt.xlabel(r"Position $x$ in m")
    plt.ylabel(r"Position $y$ in m")
    plt.tight_layout()
    plt.savefig(save_path + ".svg", format="svg", bbox_inches='tight', pad_inches=0) 
    plt.show() 



def plot_time(planner_time, odom_time, save_path):
    number = range(len(planner_time))
    average_planner_time = sum(planner_time) / len(planner_time)
    average_odom_time = sum(odom_time) / len(odom_time)

    fig = plt.figure(figsize=(8, 6))
    a1 = plt.subplot(211)
    a2 = plt.subplot(212, sharex=a1)
    plt.rcParams['lines.linewidth'] = 2
    plt.rcParams['legend.fontsize'] = 15

    a1.plot(number, planner_time, color=disco_ball)
    a1.axhline(y=average_planner_time, color= good_grey, linestyle='--', label=f'Average planner time: {average_planner_time:.4f}s')
    max_value_1 = np.max(np.abs(planner_time)) * 1.1
    a1.set_ylim(0, max_value_1)
    a1.set_ylabel("Planner time in s")
    a1.grid(True)
    a1.legend()


    a2.plot(number, odom_time, color=vibe_yellow)
    a2.axhline(y=average_odom_time, color= good_grey, linestyle='--', label=f'Average odom time: {average_odom_time:.4f}s')
    max_value_2 = np.max(np.abs(odom_time)) * 1.1
    a2.set_ylim(0, max_value_2)
    a2.grid(True)
    a2.legend()
    a2.set_ylabel("Odom time in s")

    plt.tight_layout()
    plt.savefig(save_path + "_Time.svg", bbox_inches='tight', pad_inches=0)
    plt.show() 



def plot_path_profile_compare(p1, x1, y1, phi1, p2, x2, y2, phi2, save_path):
    plt.rc('font', size=18)

    fig = plt.figure(figsize=(16, 9))
    a1 = plt.subplot(311)
    a2 = plt.subplot(312, sharex=a1)
    a3 = plt.subplot(313, sharex=a1)
    plt.rcParams['lines.linewidth'] = 2
    

    a1.plot(p1, x1, label=r"E2E trained weights", alpha=1, color=sunset_orange)
    a1.plot(p2, x2, label=r"Manuell tuned weights", alpha=1, color=periwinkle, linestyle = '--')
    a1.set_xlabel(r"Progress $s$ in m")
    a1.set_ylabel(r"Position $x$ in m")
    a1.legend(fontsize=18)
    a1.grid(True)

    a2.plot(p1, y1, label=r"E2E trained weights", alpha=1, color=sunset_orange)
    a2.plot(p2, y2, label=r"Manuell tuned weights", alpha=1, color=periwinkle, linestyle = '--')
    a2.set_xlabel(r"Progress $s$ in m")
    a2.set_ylabel(r"Position $y$ in m")
    a2.legend(fontsize=18)
    a2.grid(True)

    a3.plot(p1, phi1, label=r"E2E trained weights", alpha=1, color=sunset_orange)
    a3.plot(p2, phi2, label=r"Manuell tuned weights", alpha=1, color=periwinkle, linestyle = '--')
    a3.set_xlabel(r"Progress $s$ in m")
    a3.set_ylabel(r'Heading $\phi$ in rad')
    a3.legend(fontsize=18)
    a3.grid(True)

    plt.tight_layout()
    plt.savefig(save_path + "_Path.svg", bbox_inches='tight', pad_inches=0)
    plt.show() 

def plot_path_difference(p1, x1, y1, phi1, p2, x2, y2, phi2, save_path):
    plt.rc('font', size=18)

    fig = plt.figure(figsize=(16, 9))
    a1 = plt.subplot(311)
    a2 = plt.subplot(312, sharex=a1)
    a3 = plt.subplot(313, sharex=a1)
    plt.rcParams['lines.linewidth'] = 2
    
    p_min = max(min(p1), min(p2))
    p_max = min(max(p1), max(p2))

    p_interp = np.linspace(p_min, p_max, num=500)
    x1_interp = np.interp(p_interp, p1, x1)
    x2_interp = np.interp(p_interp, p2, x2)
    x_diff = x1_interp - x2_interp
    average_x_diff = sum(x_diff) / len(x_diff)
    x_min_index = np.argmin(x_diff)
    x_max_index = np.argmax(x_diff)
    x_min = x_diff[x_min_index]
    x_max = x_diff[x_max_index]

    y1_interp = np.interp(p_interp, p1, y1)
    y2_interp = np.interp(p_interp, p2, y2)
    y_diff = y1_interp - y2_interp
    average_y_diff = sum(y_diff) / len(y_diff)
    y_min_index = np.argmin(y_diff)
    y_max_index = np.argmax(y_diff)
    y_min = y_diff[y_min_index]
    y_max = y_diff[y_max_index]

    phi1_interp = np.interp(p_interp, p1, phi1)
    phi2_interp = np.interp(p_interp, p2, phi2)
    phi_diff = phi1_interp - phi2_interp
    average_phi_diff = sum(phi_diff) / len(phi_diff)
    phi_min_index = np.argmin(phi_diff)
    phi_max_index = np.argmax(phi_diff)
    phi_min = phi_diff[phi_min_index]
    phi_max = phi_diff[phi_max_index]

    a1.plot(p_interp, x_diff, alpha=1, color=sunset_orange)
    a1.scatter(p_interp[x_max_index], x_max, color='r', label=f'Maximum: {x_max:.4f}')
    a1.scatter(p_interp[x_min_index], x_min, color='g', label=f'Minimum: {x_min:.4f}')
    a1.axhline(y=average_x_diff, color= good_grey, linestyle='--', label=f'Average: {average_x_diff:.4f}')
    a1.set_xlabel(r"Progress $s$ in m")
    a1.set_ylabel(r'$\Delta x$ in m')
    a1.legend(fontsize=12)
    a1.grid(True)

    a2.plot(p_interp, y_diff, alpha=1, color=periwinkle)
    a2.scatter(p_interp[y_max_index], y_max, color='r', label=f'Maximum: {y_max:.4f}')
    a2.scatter(p_interp[y_min_index], y_min, color='g', label=f'Minimum: {y_min:.4f}')
    a2.axhline(y=average_y_diff, color= good_grey, linestyle='--', label=f'Average: {average_y_diff:.4f}')
    a2.set_xlabel(r"Progress $s$ in m")
    a2.set_ylabel(r'$\Delta y$ in m') 
    a2.legend(fontsize=12)
    a2.grid(True)

    a3.plot(p_interp, phi_diff, alpha=1, color=sweedish_green)
    a3.scatter(p_interp[phi_max_index], phi_max, color='r', label=f'Maximum: {phi_max:.4f}')
    a3.scatter(p_interp[phi_min_index], phi_min, color='g', label=f'Minimum: {phi_min:.4f}')
    a3.axhline(y=average_phi_diff, color= good_grey, linestyle='--', label=f'Average: {average_phi_diff:.4f}')
    a3.set_xlabel(r"Progress $s$ in m")
    a3.set_ylabel(r'$\Delta \phi$ in rad')
    a3.legend(fontsize=12)
    a3.grid(True)

    plt.tight_layout()
    plt.savefig(save_path + "_Path_difference.svg", bbox_inches='tight', pad_inches=0)
    plt.show() 

def plot_action_profile(theta, velocity, steering, save_path):
    fig = plt.figure(figsize=(8, 6))
    a1 = plt.subplot(211)
    a2 = plt.subplot(212, sharex=a1)
    plt.rcParams['lines.linewidth'] = 2

    a1.plot(theta, velocity, color=sunset_orange)
    a1.set_xlabel(r"Progress $s$ in m")
    a1.set_ylabel(r"Speed $v$ in m/s")
    a1.grid(True)

    a2.plot(theta, steering, color=periwinkle)
    max_value = np.max(np.abs(steering)) * 1.1
    a2.set_ylim(-max_value, max_value)
    a2.grid(True)
    a2.set_xlabel(r"Progress $s$ in m")
    a2.set_ylabel(r"Steering $\delta$ in rad")
    
    plt.tight_layout()
    plt.savefig(save_path + "_Action.svg", bbox_inches='tight', pad_inches=0)
    plt.show() 
    
def plot_action_profile_compare0(p1, v1, s1, p2, v2, s2, save_path):
    plt.rc('font', size=18)

    fig = plt.figure(figsize=(16, 9))
    a1 = plt.subplot(211)
    a2 = plt.subplot(212, sharex=a1)
    plt.rcParams['lines.linewidth'] = 2
    

    a1.plot(p1, v1, label=r"E2E trained weights", alpha=1, color=sunset_orange)
    a1.plot(p2, v2, label=r"Manuell tuned weights", alpha=1, color=periwinkle, linestyle = '--')
    a1.set_xlabel(r"Progress $s$ in m")
    a1.set_ylabel(r"Speed $v$ in m/s")
    a1.legend(fontsize=12)
    a1.grid(True)

    a2.plot(p1, s1, label=r"E2E trained weights", alpha=1, color=sunset_orange)
    a2.plot(p2, s2, label=r"Manuell tuned weights", alpha=1, color=periwinkle, linestyle = '--')

    a2.grid(True)
    a2.legend(fontsize=12)
    a2.set_xlabel(r"Progress $s$ in m")
    a2.set_ylabel(r"Steering $\delta$ in rad")
    
    plt.tight_layout()
    plt.savefig(save_path + "_Action.svg", bbox_inches='tight', pad_inches=0)
    plt.show() 

def plot_action_profile_compare(p1, v1, s1, p2, v2, s2, p3, v3, s3, save_path):
    plt.rc('font', size=18)

    fig = plt.figure(figsize=(16, 9))
    a1 = plt.subplot(211)
    a2 = plt.subplot(212, sharex=a1)
    plt.rcParams['lines.linewidth'] = 2
    

    a1.plot(p1, v1, label=r"velocity(30%), angle(45%)", alpha=1, color=sunset_orange)
    a1.plot(p2, v2, label=r"velocity(30%), angle(50%)", alpha=1, color=periwinkle, linestyle = '--')
    a1.plot(p3, v3, label=r"velocity(30%), angle(55%)", alpha=1, color=sweedish_green, linestyle = '-.')
    a1.set_xlabel(r"Progress $s$ in m")
    a1.set_ylabel(r"Speed $v$ in m/s")
    a1.legend(fontsize=18)
    a1.grid(True)

    a2.plot(p1, s1, label=r"velocity(30%), angle(45%)", alpha=1, color=sunset_orange)
    a2.plot(p2, s2, label=r"velocity(30%), angle(50%)", alpha=1, color=periwinkle, linestyle = '--')
    a2.plot(p3, s3, label=r"velocity(30%), angle(55%)", alpha=1, color=sweedish_green, linestyle = '-.')
    a2.grid(True)
    a2.legend(fontsize=18)
    a2.set_xlabel(r"Progress $s$ in m")
    a2.set_ylabel(r"Steering $\delta$ in rad")
    
    plt.tight_layout()
    plt.savefig(save_path + "_Action.svg", bbox_inches='tight', pad_inches=0)
    plt.show() 



if __name__=='__main__':
    data_folder_path = '/home/f1tenth/f1tenth_E2E_racing/sim'     # Change address based on actual data address
    plot_folder_path = '/home/f1tenth/f1tenth_E2E_racing/sim'

    file_name_1 = 'recorded_data_1611_dt01_N4_vel25%_ang50%_middle_sim.csv'
    file_path_1 = data_folder_path + '/' + file_name_1 
    x1, y1, phi1, theta1, steering1, velocity1, planner_time1, odom_time1, x_center, y_center, bound_r, bound_l = load_trajectory(file_path_1)
    0
    file_name_2 = 'recorded_data_cbf_xy5_phisteerv1_dt01_N4_tole005_lamb1_vel30%_ang50%_sim.csv'
    file_path_2 = data_folder_path + '/' + file_name_2 
    x2, y2, phi2, theta2, steering2, velocity2, planner_time2, odom_time2, x_center, y_center, bound_r, bound_l = load_trajectory(file_path_2)

    file_name_3 = 'recorded_data_cbf_xy5_phisteerv1_dt01_N4_tole005_lamb1_vel30%_ang55%_sim.csv'
    file_path_3 = data_folder_path + '/' + file_name_3
    x3, y3, phi3, theta3, steering3, velocity3, planner_time3, odom_time3, x_center, y_center, bound_r, bound_l = load_trajectory(file_path_3)

    compare_save_file_name = 'recorded_data_cbf_xy5_phisteerv1_dt01_N4_tole005_lamb1_vel30%_sim_compare'
    compare_save_path = plot_folder_path + '/' + compare_save_file_name

    path_compare_save_file_name = 'recorded_data_cbf_xy5_phisteerv1_dt01_N4_tole005_lamb1_vel30%_simpath_compare'
    path_compare_save_path = plot_folder_path + '/' + path_compare_save_file_name

    save_path_1 = file_path_1.split(".")[0]
    save_path_2 = file_path_2.split(".")[0]
    save_path_3 = file_path_3.split(".")[0]

    plot_path_with_velocity_profile(x_center, y_center, bound_r, bound_l, x1, y1, velocity1, save_path_1)
    plot_path_with_velocity_profile(x_center, y_center, bound_r, bound_l, x2, y2, velocity2, save_path_2)
    plot_path_with_velocity_profile(x_center, y_center, bound_r, bound_l, x3, y3, velocity3, save_path_3)

    plot_time(planner_time1, odom_time1, save_path_1)
    plot_time(planner_time2, odom_time2, save_path_2)
    plot_time(planner_time3, odom_time3, save_path_3)

    #plot_action_profile_compare0(theta1, velocity1, steering1, theta2, velocity2, steering2, compare_save_path)
    plot_action_profile_compare(theta1, velocity1, steering1, theta2, velocity2, steering2, theta3, velocity3, steering3, compare_save_path)

    #plot_path_profile_compare(theta1, x1, y1, phi1, theta2, x2, y2, phi2, path_compare_save_path)
    #plot_path_difference(theta1, x1, y1, phi1, theta2, x2, y2, phi2, path_compare_save_path)
    '''
    file_name_list  = os.listdir(data_folder_path)

    for file_name in file_name_list:

        file_name_ = file_name.split(".")[0]

        #print(file_name_)
        file_path = data_folder_path + '/' + file_name
        #print(file_path)

        save_path = plot_folder_path + '/' + file_name_
        #print(save_path)
        
        x, y, phi, theta, steering, velocity, planner_time, odom_time,  x_center, y_center, bound_r, bound_l = load_trajectory(file_path)
        
        plot_path_with_velocity_profile(x_center, y_center, bound_r, bound_l, x, y, velocity, save_path)

        #x, y, phi, theta, steering, velocity, vel_progress, planner_time, x_center, y_center, bound_r, bound_l = load_trajectory(file_path)
        #plot_path(x_center, y_center, bound_r, bound_l, x, y, save_path)
        plot_action_profile(theta, velocity, steering, save_path)
        plot_time(planner_time,odom_time, save_path)
'''
