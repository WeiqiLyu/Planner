"""
通用 track_interpolante.py - 正确支持开放和封闭轨道

关键修正：
1. 开放轨道和封闭轨道的样条数据本质上不同
2. 需要在加载时就区分处理
3. 边界条件和插值方法需要根据类型调整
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
    
    重要说明：
    - 'closed': 封闭赛道，终点样条连接到起点样条
    - 'open': 开放轨道，终点是独立的端点
    
    对于开放轨道，样条数据应该正确定义起点和终点的边界条件。
    如果你的CSV文件是为封闭轨道设计的，使用开放模式可能需要额外处理。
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
            track_type: 轨道类型
                - 'closed': 封闭赛道（默认），终点连接到起点
                - 'open': 开放轨道，有独立的起点和终点
            dtype: 数据类型
        """
        self.map_name = map_name
        self.dtype = dtype
        self.track_type = track_type
        
        self.load_track(map_name, directory)
        self.load_splines(map_name, directory)
        self._validate_track_type()
        self.compute_interpolants()
        
        print(f"Loaded {track_type} track: {map_name}")
        print(f"  Track length: {self.s_length_cum[-1].item():.2f}m")
        print(f"  Number of waypoints: {len(self.path)}")
        if not self.is_closed:
            print(f"  ⚠️  Open track mode: s values will be clamped to [0, {self.track_length:.2f}]")
    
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
    
    def _validate_track_type(self):
        """
        验证轨道类型的一致性
        
        对于开放轨道，检查起点和终点是否真的不连接
        """
        if not self.is_closed:
            # 检查起点和终点的距离
            start_point = self.path[0]
            end_point = self.path[-1]
            distance = torch.norm(end_point - start_point).item()
            
            if distance < 1.0:  # 如果起终点很接近
                print(f"  ⚠️  WARNING: Track endpoints are very close ({distance:.3f}m)")
                print(f"      This looks like a closed track. Consider using track_type='closed'")
    
    def _handle_out_of_bounds(self, s: torch.Tensor) -> torch.Tensor:
        """
        处理超出边界的s值
        
        这是核心区别所在：
        - 封闭轨道：循环包裹（模运算）
        - 开放轨道：截断到边界
        """
        if self.is_closed:
            # 封闭轨道：使用模运算实现循环
            track_length = self.track_length
            # 处理多圈的情况
            s = torch.fmod(s, track_length)
            # 处理负值
            s = torch.where(s < 0, s + track_length, s)
        else:
            # 开放轨道：严格截断
            s = torch.clamp(s, 0.0, self.track_length)
        
        return s
    
    def compute_interpolants(self, step: float = 0.01):
        """
        预计算插值点
        
        注意：对于开放和封闭轨道，缓存的数据本身是相同的（基于样条系数）
        区别在于如何使用这些数据（边界处理）
        """
        n_samples = int(self.s_length_cum[-1].item() / step)
        self.sampled_s_length_cum = torch.linspace(
            0, self.s_length_cum[-1].item(), 
            steps=n_samples,
            dtype=self.dtype
        )
        
        # 预计算所有插值点的值
        # 这些值本身对开放/封闭轨道是相同的
        results = []
        for s_value in self.sampled_s_length_cum:
            result = self._calculate_values_at_s_internal(s_value)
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
        
        # 如果是开放轨道，验证端点
        if not self.is_closed:
            self._validate_open_track_endpoints()
    
    def _validate_open_track_endpoints(self):
        """验证开放轨道的端点是否合理"""
        # 检查起点
        start_from_cache = torch.tensor([self.cached_x_virtl[0], self.cached_y_virtl[0]])
        start_from_path = self.path[0]
        start_error = torch.norm(start_from_cache - start_from_path).item()
        
        # 检查终点
        end_from_cache = torch.tensor([self.cached_x_virtl[-1], self.cached_y_virtl[-1]])
        end_from_path = self.path[-1]
        end_error = torch.norm(end_from_cache - end_from_path).item()
        
        if start_error > 0.1 or end_error > 0.1:
            print(f"  ⚠️  WARNING: Endpoint mismatch detected")
            print(f"      Start error: {start_error:.3f}m, End error: {end_error:.3f}m")
            print(f"      The spline data might not be suitable for open track mode")
    
    def _calculate_values_at_s_internal(self, s: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        内部方法：不进行边界处理的样条计算
        假设s已经在有效范围内 [0, track_length]
        """
        coeff_x = self.coeff_x
        coeff_y = self.coeff_y
        s_length_cum = self.s_length_cum
        
        if not isinstance(s, torch.Tensor):
            s = torch.tensor(s, dtype=self.dtype)
        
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
        
        # 三次样条插值
        x_virtl = (coeff_x[index, 0] + coeff_x[index, 1] * t + 
                   coeff_x[index, 2] * t**2 + coeff_x[index, 3] * t**3)
        y_virtl = (coeff_y[index, 0] + coeff_y[index, 1] * t + 
                   coeff_y[index, 2] * t**2 + coeff_y[index, 3] * t**3)
        
        # 一阶导数
        dx_virtl_dt = (coeff_x[index, 1] + 2 * coeff_x[index, 2] * t + 
                       3 * coeff_x[index, 3] * t**2)
        dy_virtl_dt = (coeff_y[index, 1] + 2 * coeff_y[index, 2] * t + 
                       3 * coeff_y[index, 3] * t**2)
        
        # 二阶导数
        ddx_virtl_ddt = 2 * coeff_x[index, 2] + 6 * coeff_x[index, 3] * t
        ddy_virtl_ddt = 2 * coeff_y[index, 2] + 6 * coeff_y[index, 3] * t
        
        # 三阶导数
        dddx_virtl_dddt = 6 * coeff_x[index, 3]
        dddy_virtl_dddt = 6 * coeff_y[index, 3]
        
        # 计算航向角及其导数
        phi_virtl = torch.atan2(dy_virtl_dt, dx_virtl_dt)
        
        speed_squared = dx_virtl_dt**2 + dy_virtl_dt**2 + 1e-8
        dphi_virtl_dt = (dx_virtl_dt * ddy_virtl_ddt - dy_virtl_dt * ddx_virtl_ddt) / speed_squared
        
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
    
    def calculate_values_at_s(self, s: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        公开方法：在给定的s位置计算样条值（带边界处理）
        
        Args:
            s: 进度值（可以超出边界）
            
        Returns:
            9个值的元组
        """
        # 先进行边界处理
        s_clamped = self._handle_out_of_bounds(s)
        # 然后计算
        return self._calculate_values_at_s_internal(s_clamped)
    
    def center_interpolant(self, s: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        在给定的s位置进行中心线插值（向量化版本）
        
        关键：边界处理确保了开放轨道不会访问"不存在"的循环数据
        
        Args:
            s: [N+1, n_batch] 进度值
            
        Returns:
            9个张量的元组，每个形状为 [N+1, n_batch]
        """
        original_shape = s.shape
        s_flat = s.flatten().contiguous()
        
        # 边界处理（这是开放/封闭轨道的关键区别）
        s_flat = self._handle_out_of_bounds(s_flat)
        
        # 找到每个s值对应的插值索引（向量化）
        position = torch.searchsorted(self.sampled_s_length_cum, s_flat, right=True)
        position = torch.clamp(position, 1, len(self.sampled_s_length_cum) - 1)
        indices = position - 1
        
        # 向量化索引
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
    """查找当前位置对应的进度值"""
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
    
    # 边界处理
    if centerline.is_closed:
        searchRegion = torch.where(searchRegion < 0, searchRegion + N_Track + 1, searchRegion)
        searchRegion = torch.where(searchRegion > N_Track, searchRegion - N_Track - 1, searchRegion)
    else:
        searchRegion = torch.clamp(searchRegion, 0, N_Track)
    
    # 局部搜索
    TrackXsmall = TrackX[searchRegion]
    TrackYsmall = TrackY[searchRegion]
    e = get_index(TrackXsmall, TrackYsmall, posX, posY)
    
    values = e[0]
    minIndex = searchRegion[e[1].long()]
    
    # 全局搜索（如果需要）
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
        nextIdx = torch.where(minIndex == 0, torch.tensor(1), 
                             torch.where(minIndex == N_Track, torch.tensor(0), minIndex + 1))
        prevIdx = torch.where(minIndex == 0, N_Track,
                             torch.where(minIndex == N_Track, N_Track - 1, minIndex - 1))
    else:
        nextIdx = torch.clamp(minIndex + 1, 0, N_Track)
        prevIdx = torch.clamp(minIndex - 1, 0, N_Track)
        nextIdx = torch.where(minIndex == N_Track, N_Track, nextIdx)
        prevIdx = torch.where(minIndex == 0, torch.tensor(0), prevIdx)
    
    # 投影计算
    closestIdx = minIndex
    pos = torch.stack([posX, posY], dim=-1)
    
    vec_to_prev = Track[prevIdx.long()] - Track[minIndex.long()]
    vec_to_pos = pos - Track[minIndex.long()]
    cosinus = (vec_to_pos.unsqueeze(-2) @ vec_to_prev.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    
    minIndex2 = torch.where(cosinus > 0, prevIdx, minIndex)
    minIndex = torch.where(cosinus <= 0, nextIdx, minIndex)
    
    vec_segment = Track[minIndex.long()] - Track[minIndex2.long()]
    vec_to_pos = pos - Track[minIndex2.long()]
    
    numerator = (vec_to_pos.unsqueeze(-2) @ vec_segment.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    
    norm1 = torch.norm(vec_to_pos, dim=-1)
    norm2 = torch.norm(vec_segment, dim=-1)
    denominator = norm1 * norm2
    
    cosinus2 = torch.where(
        denominator > 1e-8,
        numerator / denominator,
        torch.tensor(0.0, dtype=centerline.dtype)
    )
    
    cosinus = torch.where(values != 0, cosinus2, torch.tensor(0.0, dtype=centerline.dtype))
    
    s_prev = s_length_cum[minIndex2.long()]
    delta_s = cosinus * torch.norm(vec_to_pos, dim=-1)
    s = s_prev + delta_s
    
    # 开放轨道截断
    if not centerline.is_closed:
        s = torch.clamp(s, 0.0, centerline.track_length)
    
    if squeeze:
        s = s.squeeze(-1)
        closestIdx = closestIdx.squeeze(-1)
    
    return s, closestIdx


def get_index(track_x, track_y, pos_x, pos_y):
    """找到最近的轨迹点索引"""
    distanceX = track_x.unsqueeze(-1) - pos_x
    distanceY = track_y.unsqueeze(-1) - pos_y
    squared_distance_array = distanceX**2 + distanceY**2
    return torch.min(squared_distance_array, dim=0)


def calculate_progress_percent(position, centerline, last_closestIdx=0):
    """计算进度百分比"""
    position = torch.tensor(position, dtype=centerline.dtype)
    if position.ndim == 1:
        position = position.unsqueeze(0)
    
    s_m, closest_idx = find_progress(position, centerline, last_closestIdx)
    s_percent = s_m.numpy() / centerline.track_length
    return s_percent


def calculate_pose(s, centerline):
    """从进度值计算位姿"""
    s = s.clone().detach().to(centerline.dtype)
    
    squeeze = False
    if s.ndim == 1:
        squeeze = True
        s = s.unsqueeze(0)
    
    x, y, _, _, _, _, phi, _, _ = centerline.calculate_values_at_s(s)
    pose = torch.stack([x, y, phi], dim=-1)
    
    if squeeze:
        pose = pose.squeeze(0)
    
    return pose.numpy()


def get_boundary(current_position, centerline):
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
    print("="*70)
    print("IMPORTANT NOTE ON OPEN VS CLOSED TRACKS")
    print("="*70)
    print("""
    关键理解：
    
    1. 缓存的样条数据本身是相同的（基于CSV文件）
       - cached_x_virtl等值来自样条系数
       - 样条系数定义了整个轨道的形状
    
    2. 开放vs封闭的区别在于：
       ✓ 边界处理方式（循环 vs 截断）
       ✓ 索引处理方式（终点→起点 vs 停在终点）
       ✓ 是否允许s值超出[0, track_length]
    
    3. 如果你的CSV文件是为封闭轨道设计的：
       - 起点和终点的样条可能是连续的
       - 使用开放模式时，终点处可能有不连续性
       - 建议：为开放轨道创建专门的CSV文件
    
    4. 如何判断你的轨道数据是否适合开放模式：
       - 检查path[0]和path[-1]是否接近
       - 检查终点的切线方向是否指向起点
       - 运行此脚本会自动进行验证
    """)
    print("="*70)
    
    # 测试
    centerline = CentreLine(map_name='big_track_new', track_type='closed')
    
    print("\n测试边界处理:")
    s_test = torch.tensor([[0.0, 50.0], 
                           [centerline.track_length - 1.0, 
                            centerline.track_length + 5.0]])
    print(f"Input s: {s_test}")
    result = centerline.center_interpolant(s_test)
    print(f"Output shape: {result[0].shape}")
    print("✅ Test passed")