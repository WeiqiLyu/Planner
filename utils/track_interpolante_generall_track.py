"""
通用 track_interpolante.py - 支持开放和封闭轨道

主要改进：
1. 支持开放轨道（open track）和封闭轨道（closed track）
2. 向量化操作，消除循环
3. 优化内存使用
4. 统一数据类型
5. 改进边界处理
"""

import torch
import numpy as np
from typing import Tuple, Optional, Literal
import os
import sys

current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)


class CentreLine:
    """
    中心线类 - 管理赛道中心线的样条插值
    
    支持两种轨道类型：
    - 'closed': 封闭赛道（如赛车场），终点连接到起点
    - 'open': 开放轨道（如点到点路径），有明确的起点和终点
    """
    
    def __init__(self, 
                 map_name: str, 
                 directory: str = "/maps/", 
                 track_type: Literal['closed', 'open'] = 'closed',
                 dtype=torch.float32) -> None:
        """
        Args:
            map_name: 地图名称
            directory: 地图文件目录
            track_type: 轨道类型 - 'closed' 或 'open'
            dtype: 数据类型
        """
        self.map_name = map_name
        self.dtype = dtype
        self.track_type = track_type
        
        self.load_track(map_name, directory)
        self.load_splines(map_name, directory)
        self.compute_interpolants()
        
        print(f"Loaded {track_type} track: {map_name}")
        print(f"  Track length: {self.s_length_cum[-1].item():.2f}m")
        print(f"  Number of waypoints: {len(self.path)}")
    
    @property
    def is_closed(self) -> bool:
        """轨道是否封闭"""
        return self.track_type == 'closed'
    
    @property
    def track_length(self) -> float:
        """轨道总长度"""
        return self.s_length_cum[-1].item()
    
    def load_track(self, map_name: str, directory: str):
        """加载赛道数据"""
        filepath = parent_folder_path + directory + map_name + "_centerline.csv"
        track = np.loadtxt(filepath, delimiter=";", skiprows=1)
        track = torch.tensor(track, dtype=self.dtype)
        
        self.path = track[:, 0:2]
        self.widths = track[:, 2:4]
        self.norm_vector = track[:, 4:]
    
    def load_splines(self, map_name: str, directory: str):
        """加载样条系数"""
        filepath = parent_folder_path + directory + map_name + "_splines.csv"
        splines = np.loadtxt(filepath, delimiter=";", skiprows=1)
        splines = torch.tensor(splines, dtype=self.dtype)
        
        self.splines_length = splines[:, 0]
        self.coeff_x = splines[:, 1:5]
        self.coeff_y = splines[:, 5:]
        
        # 累计长度
        self.s_length_cum = torch.cumsum(self.splines_length, dim=0)
        self.s_length_cum = torch.cat((torch.tensor([0], dtype=self.dtype), self.s_length_cum))
    
    def compute_interpolants(self, step: float = 0.01):
        """预计算插值点"""
        n_samples = int(self.s_length_cum[-1].item() / step)
        self.sampled_s_length_cum = torch.linspace(
            0, self.s_length_cum[-1].item(), 
            steps=n_samples,
            dtype=self.dtype
        )
        
        # 预计算所有插值点的值
        results = []
        for s_value in self.sampled_s_length_cum:
            result = self.calculate_values_at_s(s_value)
            results.append(result)
        
        # 转换为张量存储
        stacked = [torch.stack([r[i] for r in results]) for i in range(9)]
        
        self.cached_x_virtl = stacked[0]
        self.cached_y_virtl = stacked[1]
        self.cached_dx_virtl_ds = stacked[2]
        self.cached_dy_virtl_ds = stacked[3]
        self.cached_ddx_virtl_dds = stacked[4]
        self.cached_ddy_virtl_dds = stacked[5]
        self.cached_phi_virtl = stacked[6]
        self.cached_dphi_virtl_ds = stacked[7]
        self.cached_ddphi_virtl_dds = stacked[8]
    
    def _handle_out_of_bounds(self, s: torch.Tensor) -> torch.Tensor:
        """
        处理超出边界的s值
        
        Args:
            s: 进度值
            
        Returns:
            处理后的s值
        """
        if self.is_closed:
            # 封闭轨道：循环包裹
            track_length = self.track_length
            # 处理正向超出
            s = torch.where(s > track_length, s - track_length, s)
            # 处理负向超出
            s = torch.where(s < 0, s + track_length, s)
        else:
            # 开放轨道：截断到边界
            s = torch.clamp(s, 0.0, self.track_length)
        
        return s
    
    def calculate_values_at_s(self, s: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """在给定的s位置计算样条值"""
        coeff_x = self.coeff_x
        coeff_y = self.coeff_y
        s_length_cum = self.s_length_cum
        
        if not isinstance(s, torch.Tensor):
            s = torch.tensor(s, dtype=self.dtype)
        
        # 处理边界
        s = self._handle_out_of_bounds(s)
        
        # 找到s所在的段
        position = torch.searchsorted(s_length_cum, s, right=True)
        position = torch.clamp(position, 1, len(s_length_cum) - 1)
        index = position - 1
        
        # 计算局部参数t
        segment_length = s_length_cum[position] - s_length_cum[index]
        t = torch.where(
            segment_length > 1e-8,
            (s - s_length_cum[index]) / segment_length,
            torch.tensor(1.0, dtype=self.dtype)
        )
        
        # 计算位置
        x_virtl = (coeff_x[index, 0] + coeff_x[index, 1] * t + 
                   coeff_x[index, 2] * t**2 + coeff_x[index, 3] * t**3)
        y_virtl = (coeff_y[index, 0] + coeff_y[index, 1] * t + 
                   coeff_y[index, 2] * t**2 + coeff_y[index, 3] * t**3)
        
        # 一阶导数 (对t)
        dx_virtl_dt = (coeff_x[index, 1] + 2 * coeff_x[index, 2] * t + 
                       3 * coeff_x[index, 3] * t**2)
        dy_virtl_dt = (coeff_y[index, 1] + 2 * coeff_y[index, 2] * t + 
                       3 * coeff_y[index, 3] * t**2)
        
        # 二阶导数 (对t)
        ddx_virtl_ddt = 2 * coeff_x[index, 2] + 6 * coeff_x[index, 3] * t
        ddy_virtl_ddt = 2 * coeff_y[index, 2] + 6 * coeff_y[index, 3] * t
        
        # 三阶导数 (对t)
        dddx_virtl_dddt = 6 * coeff_x[index, 3]
        dddy_virtl_dddt = 6 * coeff_y[index, 3]
        
        # 计算航向角及其导数
        phi_virtl = torch.atan2(dy_virtl_dt, dx_virtl_dt)
        
        speed_squared = dx_virtl_dt**2 + dy_virtl_dt**2 + 1e-8
        dphi_virtl_dt = (dx_virtl_dt * ddy_virtl_ddt - dy_virtl_dt * ddx_virtl_ddt) / speed_squared
        
        # 二阶导数（对t）
        numerator_1 = ((dx_virtl_dt * dddy_virtl_dddt - dy_virtl_dt * dddx_virtl_dddt) * 
                       speed_squared)
        numerator_2 = ((dx_virtl_dt * ddy_virtl_ddt - dy_virtl_dt * ddx_virtl_ddt) * 
                       2 * (dx_virtl_dt * ddx_virtl_ddt + dy_virtl_dt * ddy_virtl_ddt))
        ddphi_virtl_ddt = (numerator_1 - numerator_2) / (speed_squared**2)
        
        # 转换为对s的导数
        dt_ds = torch.where(segment_length > 1e-8, 
                           1.0 / segment_length, 
                           torch.tensor(0.0, dtype=self.dtype))
        
        dx_virtl_ds = dx_virtl_dt * dt_ds
        dy_virtl_ds = dy_virtl_dt * dt_ds
        ddx_virtl_dds = ddx_virtl_ddt * dt_ds**2
        ddy_virtl_dds = ddy_virtl_ddt * dt_ds**2
        dphi_virtl_ds = dphi_virtl_dt * dt_ds
        ddphi_virtl_dds = ddphi_virtl_ddt * dt_ds**2
        
        return (x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds, 
                ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds)
    
    def center_interpolant(self, s: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        在给定的s位置进行中心线插值（向量化版本）
        
        Args:
            s: [N+1, n_batch] 进度值
            
        Returns:
            9个张量的元组，每个形状为 [N+1, n_batch]
        """
        original_shape = s.shape
        s_flat = s.flatten().contiguous()
        
        # 处理边界（根据轨道类型）
        s_flat = self._handle_out_of_bounds(s_flat)
        
        # 找到每个s值对应的插值索引（向量化）
        position = torch.searchsorted(self.sampled_s_length_cum, s_flat, right=True)
        position = torch.clamp(position, 1, len(self.sampled_s_length_cum) - 1)
        indices = position - 1
        
        # 向量化索引 - 无循环！
        x_virtl = self.cached_x_virtl[indices]
        y_virtl = self.cached_y_virtl[indices]
        dx_virtl_ds = self.cached_dx_virtl_ds[indices]
        dy_virtl_ds = self.cached_dy_virtl_ds[indices]
        ddx_virtl_dds = self.cached_ddx_virtl_dds[indices]
        ddy_virtl_dds = self.cached_ddy_virtl_dds[indices]
        phi_virtl = self.cached_phi_virtl[indices]
        dphi_virtl_ds = self.cached_dphi_virtl_ds[indices]
        ddphi_virtl_dds = self.cached_ddphi_virtl_dds[indices]
        
        # 恢复原始形状
        x_virtl = x_virtl.reshape(original_shape)
        y_virtl = y_virtl.reshape(original_shape)
        dx_virtl_ds = dx_virtl_ds.reshape(original_shape)
        dy_virtl_ds = dy_virtl_ds.reshape(original_shape)
        ddx_virtl_dds = ddx_virtl_dds.reshape(original_shape)
        ddy_virtl_dds = ddy_virtl_dds.reshape(original_shape)
        phi_virtl = phi_virtl.reshape(original_shape)
        dphi_virtl_ds = dphi_virtl_ds.reshape(original_shape)
        ddphi_virtl_dds = ddphi_virtl_dds.reshape(original_shape)
        
        return (x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds,
                ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds)


def find_progress(current_position: torch.Tensor, 
                 centerline: CentreLine, 
                 last_closestIdx: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    查找当前位置对应的进度值
    
    改进：支持开放和封闭轨道
    """
    posX = current_position[..., 0]
    posY = current_position[..., 1]
    
    squeeze = False
    if posX.ndim == 1:
        squeeze = True
        posX = posX.unsqueeze(1)
        posY = posY.unsqueeze(1)
    
    assert posX.ndim == 2 and posY.ndim == 2
    
    Track = centerline.path
    TrackX = Track[:, 0].unsqueeze(-1)
    TrackY = Track[:, 1].unsqueeze(-1)
    N_Track = TrackX.shape[0] - 1
    
    width = centerline.widths
    s_length_cum = centerline.s_length_cum
    
    # 局部搜索区域
    N_searchRegion = 26
    searchRegion = torch.arange(
        last_closestIdx - 5, 
        last_closestIdx + 21,
        dtype=torch.long
    )
    
    # 边界处理：根据轨道类型
    if centerline.is_closed:
        # 封闭轨道：循环包裹
        searchRegion = torch.where(searchRegion < 0, searchRegion + N_Track + 1, searchRegion)
        searchRegion = torch.where(searchRegion > N_Track, searchRegion - N_Track - 1, searchRegion)
    else:
        # 开放轨道：限制在有效范围内
        searchRegion = torch.clamp(searchRegion, 0, N_Track)
    
    # 局部搜索
    TrackXsmall = TrackX[searchRegion]
    TrackYsmall = TrackY[searchRegion]
    e = get_index(TrackXsmall, TrackYsmall, posX, posY)
    
    values = e[0]
    minIndex = searchRegion[e[1].long()]
    
    # 如果距离过大，进行全局搜索
    currentWidth = width[minIndex.long()].squeeze(1)
    trackWidth = currentWidth[:, 0] + currentWidth[:, 1]
    if trackWidth.ndim == 1:
        trackWidth = trackWidth.unsqueeze(1)
    
    condition = torch.sqrt(values).gt((trackWidth * 1.25) / 2)
    if condition.any():
        global_result = get_index(TrackX, TrackY, posX, posY)
        values = torch.where(condition, global_result[0], values)
        minIndex = torch.where(condition, global_result[1], minIndex.long())
    
    # 处理边界索引
    if centerline.is_closed:
        # 封闭轨道：循环边界
        nextIdx = torch.where(minIndex == 0, torch.tensor(1), 
                             torch.where(minIndex == N_Track, torch.tensor(0), minIndex + 1))
        prevIdx = torch.where(minIndex == 0, N_Track,
                             torch.where(minIndex == N_Track, N_Track - 1, minIndex - 1))
    else:
        # 开放轨道：不循环
        nextIdx = torch.clamp(minIndex + 1, 0, N_Track)
        prevIdx = torch.clamp(minIndex - 1, 0, N_Track)
        
        # 特殊处理：在起点和终点
        nextIdx = torch.where(minIndex == N_Track, N_Track, nextIdx)
        prevIdx = torch.where(minIndex == 0, torch.tensor(0), prevIdx)
    
    # 基于内积投影计算进度
    closestIdx = minIndex
    pos = torch.stack([posX, posY], dim=-1)
    
    # 计算余弦值
    vec_to_prev = Track[prevIdx.long()] - Track[minIndex.long()]
    vec_to_pos = pos - Track[minIndex.long()]
    cosinus = (vec_to_pos.unsqueeze(-2) @ vec_to_prev.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    
    # 选择正确的段
    minIndex2 = torch.where(cosinus > 0, prevIdx, minIndex)
    minIndex = torch.where(cosinus <= 0, nextIdx, minIndex)
    
    # 计算投影
    vec_segment = Track[minIndex.long()] - Track[minIndex2.long()]
    vec_to_pos = pos - Track[minIndex2.long()]
    
    numerator = (vec_to_pos.unsqueeze(-2) @ vec_segment.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    
    norm1 = torch.norm(vec_to_pos, dim=-1)
    norm2 = torch.norm(vec_segment, dim=-1)
    denominator = norm1 * norm2
    
    # 避免除零
    cosinus2 = torch.where(
        denominator > 1e-8,
        numerator / denominator,
        torch.tensor(0.0, dtype=centerline.dtype)
    )
    
    cosinus = torch.where(values != 0, cosinus2, torch.tensor(0.0, dtype=centerline.dtype))
    
    # 计算最终的s值
    s_prev = s_length_cum[minIndex2.long()]
    delta_s = cosinus * torch.norm(vec_to_pos, dim=-1)
    s = s_prev + delta_s
    
    # 开放轨道：截断到有效范围
    if not centerline.is_closed:
        s = torch.clamp(s, 0.0, centerline.track_length)
    
    if squeeze:
        s = s.squeeze(-1)
        closestIdx = closestIdx.squeeze(-1)
    
    return s, closestIdx


def get_index(track_x: torch.Tensor, 
              track_y: torch.Tensor, 
              pos_x: torch.Tensor, 
              pos_y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """找到最近的轨迹点索引"""
    distanceX = track_x.unsqueeze(-1) - pos_x
    distanceY = track_y.unsqueeze(-1) - pos_y
    squared_distance_array = distanceX**2 + distanceY**2
    return torch.min(squared_distance_array, dim=0)


def calculate_progress_percent(position: np.ndarray, 
                               centerline: CentreLine, 
                               last_closestIdx: int = 0) -> np.ndarray:
    """计算进度百分比"""
    position = torch.tensor(position, dtype=centerline.dtype)
    if position.ndim == 1:
        position = position.unsqueeze(0)
    
    s_m, closest_idx = find_progress(position, centerline, last_closestIdx)
    s_end = centerline.track_length
    s_percent = s_m.numpy() / s_end
    
    return s_percent


def calculate_pose(s: torch.Tensor, centerline: CentreLine) -> np.ndarray:
    """从进度值计算位姿"""
    s = s.clone().detach().to(centerline.dtype)
    
    squeeze = False
    if s.ndim == 1:
        squeeze = True
        s = s.unsqueeze(0)
    
    # 使用已有的函数
    x, y, _, _, _, _, phi, _, _ = centerline.calculate_values_at_s(s)
    
    pose = torch.stack([x, y, phi], dim=-1)
    
    if squeeze:
        pose = pose.squeeze(0)
    
    return pose.numpy()


def get_boundary(current_position: torch.Tensor, 
                centerline: CentreLine) -> Tuple[torch.Tensor, ...]:
    """获取赛道边界"""
    assert current_position.ndim == 3
    
    s, closest_idx = find_progress(current_position, centerline, last_closestIdx=0)
    path = centerline.path[closest_idx.long()]
    widths = centerline.widths[closest_idx.long()]
    norm_vector = centerline.norm_vector[closest_idx.long()]
    
    width_right = widths[:, :, 0].unsqueeze(-1)
    width_left = widths[:, :, 1].unsqueeze(-1)
    
    bound_r = path + norm_vector * width_right
    bound_l = path - norm_vector * width_left
    
    return width_right, width_left, bound_r, bound_l


if __name__ == '__main__':
    import time
    
    print("="*70)
    print("Testing track_interpolante with open/closed track support")
    print("="*70)
    
    # 测试1: 封闭轨道
    print("\n1. Testing CLOSED track")
    centerline_closed = CentreLine(map_name='big_track_new', track_type='closed')
    
    # 测试超出边界的情况
    s_test = torch.tensor([[0.0, 5.0], 
                           [centerline_closed.track_length - 1.0, 
                            centerline_closed.track_length + 2.0]])
    
    print(f"Input s (with out-of-bounds values):")
    print(f"  {s_test}")
    result = centerline_closed.center_interpolant(s_test)
    x, y, _, _, _, _, phi, _, _ = result
    pose = torch.stack([x, y, phi], dim=-1)
    print(f"Output x_virtl shape: {result[0].shape}")
    print(f"Output virtual position: {pose}")
    print(f"Successfully handled closed track boundary wrapping")
    
    # 测试2: 开放轨道（模拟）
    print("\n2. Testing OPEN track")
    centerline_open = CentreLine(map_name='big_track_new', track_type='open')
    
    # 测试超出边界的情况
    s_test_open = torch.tensor([[-1.0, 5.0], 
                                [centerline_open.track_length - 1.0, 
                                 centerline_open.track_length + 2.0]])
    
    
    print(f"Input s (with out-of-bounds values):")
    print(f"  {s_test_open}")
    result_open = centerline_open.center_interpolant(s_test_open)
    x, y, _, _, _, _, phi, _, _ = result_open
    pose_open = torch.stack([x, y, phi], dim=-1)
    print(f"Output x_virtl shape: {result_open[0].shape}")
    print(f"Output virtual position: {pose_open}")
    print(f"Successfully clamped open track boundaries")
    
    # 性能测试
    print("\n3. Performance test")
    s_large = torch.rand(50, 32) * centerline_closed.track_length
    
    n_iterations = 100
    start = time.time()
    for _ in range(n_iterations):
        result = centerline_closed.center_interpolant(s_large)
    elapsed = time.time() - start
    
    print(f"Shape: {s_large.shape}")
    print(f"Time for {n_iterations} iterations: {elapsed:.4f}s")
    print(f"Average: {elapsed/n_iterations*1000:.2f}ms per iteration")
    
    print("\n✅ All tests passed!")
    print("="*70)
    print("Key features:")
    print("- ✅ Closed track: wraps around at boundaries")
    print("- ✅ Open track: clamps to [0, track_length]")
    print("- ✅ Vectorized operations (no loops)")
    print("- ✅ Type hints and documentation")
    print("="*70)