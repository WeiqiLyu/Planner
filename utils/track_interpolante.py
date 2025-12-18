import torch
import numpy as np

import os
import sys
current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)


class CentreLine:
    def __init__(self, map_name, directory= f"/maps/") -> None:
        self.call_count = 0
        self.map_name = map_name
      
        self.load_track(map_name, directory)
        self.load_splines(map_name, directory)
        self.compute_interpolants()
        

    def load_track(self, map_name, directory):
        filepath = parent_folder_path + directory + map_name + "_centerline.csv"
        track = np.loadtxt(filepath, delimiter=";", skiprows=1)
        track = torch.tensor(track, dtype=torch.float64)
        self.path = track[:, 0:2]
        self.widths = track[:, 2:4]
        self.norm_vector = track[:, 4:]
        
    def load_splines(self, map_name, directory):
        filepath = parent_folder_path + directory + map_name + "_splines.csv"
        splines = np.loadtxt(filepath, delimiter=";", skiprows=1)
        splines = torch.tensor(splines, dtype=torch.float64)
        self.splines_length = splines[:, 0]
        self.coeff_x = splines[:, 1:5]
        self.coeff_y = splines[:, 5:]
        self.s_length_cum = torch.cumsum(self.splines_length, dim =0)    # cumulative splines lengths
        self.s_length_cum = torch.cat((torch.tensor([0]),self.s_length_cum))

    def compute_interpolants(self, step=0.01):
        
        self.interpolant_cache = {}
        #step = 0.01                         # interpolation distance
        self.sampled_s_length_cum = torch.linspace(0, self.s_length_cum[-1].item(),  steps=int(self.s_length_cum[-1].item() / step))
        for s_value in self.sampled_s_length_cum:
            x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds = self.calculate_values_at_s(s_value)
            self.interpolant_cache[s_value.item()] = {
                'x_virtl': x_virtl,
                'y_virtl': y_virtl,
                'dx_virtl_ds': dx_virtl_ds,
                'dy_virtl_ds': dy_virtl_ds,
                'ddx_virtl_dds': ddx_virtl_dds,
                'ddy_virtl_dds': ddy_virtl_dds,
                'phi_virtl': phi_virtl,
                'dphi_virtl_ds': dphi_virtl_ds,
                'ddphi_virtl_dds': ddphi_virtl_dds
            }


    def calculate_values_at_s(self, s):
        # s:                [1]
        # coeff_x, coeff_y: [n_point]
        # s_length_cum:     [n_point+1]
        coeff_x = self.coeff_x
        coeff_y = self.coeff_y
        s_length_cum = self.s_length_cum
        
        position = torch.searchsorted(s_length_cum, s, right=True)
        mask = position.gt(s_length_cum.shape[0]-1)
        position = torch.where(mask, s_length_cum.shape[0]-1, position)

        index = position - 1
        t = (s - s_length_cum[index]) / (s_length_cum[position] - s_length_cum[index])
        t = torch.where(mask, torch.tensor(1.0, dtype=torch.float64), t)

        x_virtl = coeff_x[index, 0] \
                + coeff_x[index, 1] * t \
                + coeff_x[index, 2] * t**2 \
                + coeff_x[index, 3] * t**3

        y_virtl = coeff_y[index, 0] \
                + coeff_y[index, 1] * t \
                + coeff_y[index, 2] * t**2 \
                + coeff_y[index, 3] * t**3
        
        dx_virtl_dt = coeff_x[index, 1] \
                    + 2 * coeff_x[index, 2] * t \
                    + 3 * coeff_x[index, 3] * t**2
        
        dy_virtl_dt = coeff_y[index, 1] \
                    + 2 * coeff_y[index, 2] * t \
                    + 3 * coeff_y[index, 3] * t**2

        ddx_virtl_ddt = 2 * coeff_x[index, 2] \
                     + 6 * coeff_x[index, 3] * t 
        
        ddy_virtl_ddt = 2 * coeff_y[index, 2] \
                     + 6 * coeff_y[index, 3] * t 

        dddx_virtl_dddt = 6 * coeff_x[index, 3]

        dddy_virtl_dddt = 6 * coeff_y[index, 3]

        phi_virtl = torch.atan2(dy_virtl_dt, dx_virtl_dt)
        dphi_virtl_dt = (dx_virtl_dt * ddy_virtl_ddt - dy_virtl_dt * ddx_virtl_ddt) / (dx_virtl_dt **2 + dy_virtl_dt**2)
        
        numerator_1 = (dx_virtl_dt * dddy_virtl_dddt - dy_virtl_dt * dddx_virtl_dddt) * (dx_virtl_dt **2 + dy_virtl_dt**2)
        numerator_2 = (dx_virtl_dt * ddy_virtl_ddt - dy_virtl_dt * ddx_virtl_ddt) * 2 * (dx_virtl_dt * ddx_virtl_ddt + dy_virtl_dt *ddy_virtl_ddt)
        numerator = numerator_1 - numerator_2 
        denominator = (dx_virtl_dt**2 + dy_virtl_dt**2)**2
        ddphi_virtl_ddt = numerator / denominator
        
        dt_ds = 1. / (s_length_cum[position] - s_length_cum[index])
        dphi_virtl_ds = dphi_virtl_dt * dt_ds
        ddphi_virtl_dds = ddphi_virtl_ddt * dt_ds**2
        dx_virtl_ds = dx_virtl_dt * dt_ds
        dy_virtl_ds = dy_virtl_dt * dt_ds
        ddx_virtl_dds = ddx_virtl_ddt * dt_ds**2
        ddy_virtl_dds = ddy_virtl_ddt * dt_ds**2

        return x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds
    
    def center_interpolant(self, s):
        self.call_count += 1
        # s:                [N+1, n_batch]
        s_flatten = s.flatten().contiguous().clone()

        # if s > lap length
        exceed_indices = torch.nonzero(s_flatten > self.sampled_s_length_cum[-1], as_tuple=True)
        #s_flatten_exceed = s_flatten[exceed_indices]
        #s_flatten_exceed -= self.sampled_s_length_cum[-1]
        #s_flatten[exceed_indices] = s_flatten_exceed
        s_flatten_exceed = s_flatten[exceed_indices] - self.sampled_s_length_cum[-1]  # 改成 out-of-place
        s_flatten = s_flatten.index_put(exceed_indices, s_flatten_exceed)

        position = torch.searchsorted(self.sampled_s_length_cum, s_flatten, right=True)
        mask = position.gt(self.sampled_s_length_cum.shape[0]-1)
        position = torch.where(mask, self.sampled_s_length_cum.shape[0]-1, position)

        
        x_virtl = []
        y_virtl = []
        dx_virtl_ds = []
        dy_virtl_ds = []
        ddx_virtl_dds = []
        ddy_virtl_dds = []
        phi_virtl = []
        dphi_virtl_ds = []
        ddphi_virtl_dds = []

        for pos in position:
            key = self.sampled_s_length_cum[pos.item()-1].item()
            x_virtl.append(self.interpolant_cache[key]['x_virtl'])
            y_virtl.append(self.interpolant_cache[key]['y_virtl'])
            phi_virtl.append(self.interpolant_cache[key]['phi_virtl'])
            dx_virtl_ds.append(self.interpolant_cache[key]['dx_virtl_ds'])
            dy_virtl_ds.append(self.interpolant_cache[key]['dy_virtl_ds'])
            dphi_virtl_ds.append(self.interpolant_cache[key]['dphi_virtl_ds'])
            ddx_virtl_dds.append(self.interpolant_cache[key]['ddx_virtl_dds'])
            ddy_virtl_dds.append(self.interpolant_cache[key]['ddy_virtl_dds'])
            ddphi_virtl_dds.append(self.interpolant_cache[key]['ddphi_virtl_dds'])

        x_virtl = torch.stack(x_virtl, dim=0)
        y_virtl = torch.stack(y_virtl, dim=0)
        phi_virtl = torch.stack(phi_virtl, dim=0)
        dx_virtl_ds = torch.stack(dx_virtl_ds, dim=0)
        dy_virtl_ds = torch.stack(dy_virtl_ds, dim=0)
        dphi_virtl_ds = torch.stack(dphi_virtl_ds, dim=0)
        ddx_virtl_dds = torch.stack(ddx_virtl_dds, dim=0)
        ddy_virtl_dds = torch.stack(ddy_virtl_dds, dim=0)
        ddphi_virtl_dds = torch.stack(ddphi_virtl_dds, dim=0)

        x_virtl = torch.reshape(x_virtl, s.shape)
        y_virtl = torch.reshape(y_virtl, s.shape)
        phi_virtl = torch.reshape(phi_virtl, s.shape)
        dx_virtl_ds = torch.reshape(dx_virtl_ds, s.shape)
        dy_virtl_ds = torch.reshape(dy_virtl_ds, s.shape)
        dphi_virtl_ds = torch.reshape(dphi_virtl_ds, s.shape)
        ddx_virtl_dds = torch.reshape(ddx_virtl_dds, s.shape)
        ddy_virtl_dds = torch.reshape(ddy_virtl_dds, s.shape)
        ddphi_virtl_dds = torch.reshape(ddphi_virtl_dds, s.shape)

        return x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds


def find_progress(current_position, centerline, last_closestIdx):
    # Returns progress, the index of the point on the centerline which is the closest to the current position
    # The algorithm first performs a local search around a guess where the closest point on the center line is 
    # if the error is too big (more than half the track width) a global search is performed.        
    posX = current_position[...,0]      # posX: [N+1, n_batch]   
    posY = current_position[...,1] 
    squeeze = False  
    if posX.ndim == 1:
        squeeze = True
        posX = posX.unsqueeze(1)

    if posY.ndim == 1:
        posY = posY.unsqueeze(1)
    
    assert posX.ndim == 2 and posY.ndim == 2

    #n_batch = posX.shape[1]
    
    Track = centerline.path
    TrackX = Track[:, 0].unsqueeze(-1)                
    TrackY = Track[:, 1].unsqueeze(-1)
    N_Track = TrackX.shape[0]- 1
    
    width = centerline.widths
    s_length_cum = centerline.s_length_cum

    # length of local search region
    N_searchRegion = 26
    searchRegion = torch.zeros(N_searchRegion)

    # determin index which are investigated
    k = 0
    for i in range(last_closestIdx-5, last_closestIdx + 21):
        searchRegion[k] = i
        k += 1


    # wrapping if necessary
    if last_closestIdx > N_Track - 20 or last_closestIdx <= 4:
        i = torch.where(searchRegion < 0)
        k = torch.where(searchRegion > N_Track)
        searchRegion[i] = N_Track + 1 + searchRegion[i]
        searchRegion[k] = searchRegion[k] - N_Track -1 


    # compute squared distance to the current location
    TrackXsmall = TrackX[searchRegion.long()]
    TrackYsmall = TrackY[searchRegion.long()]
    e = get_index(TrackXsmall, TrackYsmall, posX, posY)

    # find closest point
    values = e[0]                                              # values: [N+1, n_batch]                     
    minIndex = searchRegion[e[1].long()]                       # minIndex: [N+1, n_batch] 
    
    # if distance is to large perform global search with respect to track width
    currentWidth = width[minIndex.long()].squeeze(1)
    trackWidth = currentWidth[:,0]+currentWidth[:,1] 
    if trackWidth.ndim == 1:
        trackWidth = trackWidth.unsqueeze(1)
    condition = torch.sqrt(values).gt((trackWidth * 1.25) / 2)
    values = torch.where(condition, get_index(TrackX, TrackY, posX, posY)[0], values)
    minIndex = torch.where(condition, get_index(TrackX, TrackY, posX, posY)[1], minIndex.long())
    
    # circular edge conditions
    nextIdx = torch.where(minIndex == 0, torch.tensor(1), torch.where(minIndex == N_Track, torch.tensor(0), minIndex + 1))
    prevIdx = torch.where(minIndex == 0, N_Track, torch.where(minIndex == N_Track, N_Track - 1, minIndex - 1))

    # compute progress based on inner product projection
    closestIdx = minIndex
    pos = torch.cat(([posX.unsqueeze(-1), posY.unsqueeze(-1)]),dim = -1)    # pos: [N+1, n_batch, 2]
    # cosinus: [N+1, n_batch]
    cosinus = torch.matmul((pos - Track[minIndex.long()]).unsqueeze(-2), (Track[prevIdx.long()] - Track[minIndex.long()]).unsqueeze(-1)).squeeze(-1).squeeze(-1)
    
    minIndex2 = torch.where(cosinus > 0, prevIdx, minIndex)                 # minIndex: [N+1, n_batch]
    minIndex = torch.where(cosinus <= 0, nextIdx, minIndex)


    numerator = torch.matmul((pos - Track[minIndex2.long()]).unsqueeze(-2), (Track[minIndex.long()] - Track[minIndex2.long()]).unsqueeze(-1)).squeeze(-1).squeeze(-1)
    
    norm1 = torch.norm(pos - Track[minIndex2.long()], dim = -1)
    norm2 = torch.norm(Track[minIndex.long()] - Track[minIndex2.long()], dim = -1)
    denominator =  norm1 * norm2
    cosinus2 = numerator/ denominator
   
    cosinus = torch.where(values != 0, cosinus2.to(torch.float64), torch.tensor(0.,dtype=torch.float64))

    s_prev = s_length_cum[minIndex2.long()]
    delta_s = cosinus * torch.norm(pos - Track[minIndex2.long()], dim=-1)

    s = s_prev + delta_s
    if squeeze:
        s = s.squeeze(-1)
        closestIdx = closestIdx.squeeze(-1)

    return s, closestIdx

def get_index(track_x,track_y, pos_x, pos_y):
    distanceX = track_x.unsqueeze(-1) - pos_x                                         # (n_point, N+1, n_batch)
    distanceY = track_y.unsqueeze(-1) - pos_y 
    squared_distance_array = distanceX**2 + distanceY**2
    # find closest point
    e = torch.min(squared_distance_array, dim = 0)
    return e 

def calculate_progress_percent(position, centerline, last_closestIdx =0):
    position = torch.tensor(position, dtype=torch.float64)
    if position.ndim == 1:
        position = position.unsqueeze(0)
    s_m, closest_idx = find_progress(position, centerline, last_closestIdx)
    s_end = centerline.s_length_cum[-1].numpy()
    s_percent = s_m.numpy() / s_end

    return s_percent

def calculate_pose(s, centerline):
    # s:                [n_batch,1] or [1]
    # coeff_x, coeff_y: [n_point]
    # s_length_cum:     [n_point+1]
    
    coeff_x = centerline.coeff_x
    coeff_y = centerline.coeff_y
    s_length_cum = centerline.s_length_cum
    
    s = s.clone().detach().type(torch.float64)

    squeeze = False
    if s.ndim == 1:
        squeeze = True
        s = s.unsqueeze(0)
    s_flatten = s.flatten().contiguous()
    position = torch.searchsorted(s_length_cum, s_flatten, right=True)
    position = torch.reshape(position, s.shape)

    mask = position.gt(s_length_cum.shape[0]-1)
    position = torch.where(mask, s_length_cum.shape[0]-1, position)
    
    index =position - 1
    t = (s - s_length_cum[index])/(s_length_cum[position] - s_length_cum[index])
    t = torch.where(mask, torch.tensor(1.0, dtype=torch.float64), t)
    x = coeff_x[index, 0] \
      + coeff_x[index, 1] * t\
      + coeff_x[index, 2] * t**2 \
      + coeff_x[index, 3] * t**3
   
    y = coeff_y[index, 0] \
      + coeff_y[index, 1] * t \
      + coeff_y[index, 2] * t**2 \
      + coeff_y[index, 3] * t**3
    
    dx = coeff_x[index, 1] \
      + 2 * coeff_x[index, 2] * t \
      + 3 * coeff_x[index, 3] * t**2

    dy = coeff_y[index, 1] \
      + 2 * coeff_y[index, 2] * t \
      + 3 * coeff_y[index, 3] * t**2
        
    heading = torch.atan2(dy, dx)
    current_position = torch.cat((x,y), dim=-1).unsqueeze(0)
    pose = torch.cat((current_position.squeeze(0), heading), dim =-1)
    if squeeze:
        pose = pose.squeeze(0)
    pose = pose.numpy()                         # pose:[n_batch, 3] or [3]

    
    return pose

def get_boundary(current_position, centerline):
    # This is a function used for trajectory.                      # current_position: [T, n_batch, 2]       

    assert current_position.ndim == 3                              

    s, closest_idx = find_progress(current_position, centerline, last_closestIdx=0)
    path = centerline.path[closest_idx.long()]
    widths = centerline.widths[closest_idx.long()]
    norm_vector = centerline.norm_vector[closest_idx.long()]
    width_right = widths[:, :, 0].unsqueeze(1)
    width_left = widths[:, :, 1].unsqueeze(1)
    bound_r = path + norm_vector * width_right
    bound_l = path - norm_vector * width_left


    return width_right, width_left, bound_r, bound_l

if __name__=='__main__':
    
    centerline = CentreLine(map_name = 'big_track_new')

    s = torch.tensor(([[1., 2.], [3., 4.], [5., 6.], [7., 8.],[9., 10.], [11., 12.], [13., 14.], [15., 16.], [17., 17.6]]), dtype=torch.float)
    x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds = centerline.center_interpolant(s)


    #s = torch.tensor(([[1., 2.], [3., 4.], [5., 6.], [7., 8.],[9., 10.], [11., 12.], [13., 14.], [15., 16.], [17., 17.6]]), dtype=torch.float64)
    #x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds = center_interpolant(s,centerline)
    #print('x_virtl:',x_virtl)
    #print('y_virtl:',y_virtl)
    #print('phi_virtl:',phi_virtl)
    #print('dx_virtl_ds:',dx_virtl_ds)
    #print('dy_virtl_ds:',dy_virtl_ds)
    #print('dphi_virtl_ds:',dphi_virtl_ds)
    #print('ddx_virtl_dds:',ddx_virtl_dds)
    #print('ddy_virtl_dds:',ddy_virtl_dds)
    #print('ddphi_virtl_dds:',ddphi_virtl_dds)

    #current_position = torch.tensor(([[[-1., 0.],[1., 0.]],[[0., 0.],[0., 1.]], [[2., 0.],[2., 1.]]]), dtype=torch.float)
    #current_position = torch.tensor(([[-1., 0.],[0., 0.], [2., 0.]]), dtype=torch.float)
    #last_closestIdx = 0
    #s, closest_idx = find_progress(current_position, centerline, last_closestIdx)

    #s = [[1.], [3.], [5.], [7.], [9.], [11.], [13.], [15.], [17.]]
    #s = [0.]
    #pose = calculate_pose(s, centerline)

    #pose = [0.,1.]
    #s = calculate_progress_percent(pose, centerline,)

    #pose = torch.tensor(([[-1., 0.],[0., 0.], [2., 0.]]), dtype=torch.float)
    #pose = torch.tensor(([[[-1., 0.]],[[0., 0.]], [[2., 0.]]]), dtype=torch.float)
    #bound_r, bound_l = get_boundary(pose, centerline)
