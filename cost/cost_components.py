"""
Cost Components Module
Defines interfaces and implementations for various cost components.

Adding a new cost type only requires:
1. Inheriting from BaseCostComponent
2. Implementing the compute_cost and compute_derivatives methods
3. Registering it in COST_COMPONENT_REGISTRY

Optimization: introduces a shared computation cache to avoid redundant calculations
(e.g., repeated centerline interpolations).
"""

import torch
from typing import Tuple, Optional, Dict, Any
from abc import ABC, abstractmethod
import os
import sys

current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)

from utils import track_interpolante
from system_model.system_model_config import VehicleModelConfig, create_model_config


class ComputationCache:
    """
    Computation Cache - stores intermediate results to avoid redundant calculations.

    Used to cache expensive operations such as centerline interpolation, variable extraction, etc.
    """
    
    def __init__(self):
        self._cache: Dict[str, Any] = {}
    
    def get(self, key: str) -> Optional[Any]:
        """Retrieve cached value."""
        return self._cache.get(key)
    
    def set(self, key: str, value: Any):
        """Store a computed value into the cache."""
        self._cache[key] = value
    
    def has(self, key: str) -> bool:
        """Check if a cache entry exists."""
        return key in self._cache
    
    def clear(self):
        """Clear all cached data."""
        self._cache.clear()
    
    def get_or_compute(self, key: str, compute_fn):
        """Retrieve a cached value, or compute and cache it if not already stored."""
        if key not in self._cache:
            self._cache[key] = compute_fn()
        return self._cache[key]


class BaseCostComponent(ABC):
    """
    Base Class for Cost Components - defines a unified interface.

    All cost components must implement this interface so that new cost types can be added in a plug-in manner.
    """
    
    def __init__(self, model_config: VehicleModelConfig, **kwargs):
        """
        Args:
            model_config: Vehicle model configuration.
            **kwargs: Additional parameters (e.g., dt, v_ref, etc.)
        """
        self.config = model_config
        self.params = kwargs
    
    @abstractmethod
    def is_applicable(self) -> bool:
        """
        Check whether this cost component applies to the current model.
        
        Returns:
            True if applicable, False otherwise
        """
        pass
    
    @abstractmethod
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        """
        Compute the cost value.

        Args:
            xu: [..., state_dim + control_dim]
            cache: Computation cache for storing/retrieving intermediate results.
            **kwargs: Extra parameters (e.g., centerline).

        Returns:
            cost: [...] cost tensor
        """
        pass
    
    @abstractmethod
    def compute_derivatives(self, xu: torch.Tensor, 
                          grad: torch.Tensor, 
                          hessian: torch.Tensor,
                          weight: torch.Tensor,
                          cache: ComputationCache,
                          **kwargs):
        """
        Compute and accumulate gradient and Hessian contributions.

        Args:
            xu: [..., state_dim + control_dim]
            grad: [..., total_dim] Gradient tensor (modified in-place)
            hessian: [..., total_dim, total_dim] Hessian tensor (modified in-place)
            weight: Scalar weight for this cost term.
            cache: Computation cache.
            **kwargs: Additional parameters (e.g., centerline).
        """
        pass
    
    @property
    def name(self) -> str:
        """Return the component name"""
        return self.__class__.__name__
    
    # ========== Shared helper methods ==========
    
    def _get_position_variables(self, xu: torch.Tensor, cache: ComputationCache) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve position variables (x, y) with caching."""
        def compute():
            x = self.config.get_variable_value('x', xu)
            y = self.config.get_variable_value('y', xu)
            return x, y
        return cache.get_or_compute('position_xy', compute)
    
    def _get_progress_variable(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        """Retrieve or estimate progress variable s (with caching)."""
        def compute():
            s = self.config.get_variable_value('s', xu)
            if s is None:
                # 需要从位置估计
                x, y = self._get_position_variables(xu, cache)
                centerline = kwargs.get('centerline')
                s = self._estimate_progress(x, y, centerline)
            return s
        return cache.get_or_compute('progress_s', compute)
    
    def _get_centerline_data(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> Tuple:
        """Retrieve centerline interpolated data (cached). Key performance optimization."""
        def compute():
            s = self._get_progress_variable(xu, cache, **kwargs)
            centerline = kwargs.get('centerline')
            if centerline is None:
                raise ValueError("centerline is required")
            return centerline.center_interpolant(s)
        return cache.get_or_compute('centerline_data', compute)
    
    def _get_tracking_errors(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve tracking errors (contouring and lag) with caching."""
        def compute():
            x, y = self._get_position_variables(xu, cache)
            centerline_data = self._get_centerline_data(xu, cache, **kwargs)
            x_virtl, y_virtl, phi_virtl = centerline_data[0], centerline_data[1], centerline_data[6]
            
            cos_phi, sin_phi = torch.cos(phi_virtl), torch.sin(phi_virtl)
            dx, dy = x - x_virtl, y - y_virtl
            
            ec = sin_phi * dx - cos_phi * dy  # contouring error
            el = -cos_phi * dx - sin_phi * dy  # lag error
            
            return ec, el
        return cache.get_or_compute('tracking_errors', compute)
    
    def _estimate_progress(self, x: torch.Tensor, y: torch.Tensor, centerline) -> torch.Tensor:
        """Estimate progress s from position."""
        current_position = torch.stack([x, y], dim=-1)
        s, _ = track_interpolante.find_progress(current_position, centerline, last_closestIdx=0)
        return s


class ContouringCostComponent(BaseCostComponent):
    """Contouring Error Cost Component"""
    
    def is_applicable(self) -> bool:
        return self.config.has_variable('x') and self.config.has_variable('y')
    
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        ec, _ = self._get_tracking_errors(xu, cache, **kwargs)
        return ec.square()
    
    def compute_derivatives(self, xu: torch.Tensor, grad: torch.Tensor, 
                          hessian: torch.Tensor, weight: torch.Tensor,
                          cache: ComputationCache, **kwargs):
        # Retrieve cached data
        x, y = self._get_position_variables(xu, cache)
        ec, _ = self._get_tracking_errors(xu, cache, **kwargs)
        centerline_data = self._get_centerline_data(xu, cache, **kwargs)
        
        (x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds,
         ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds) = centerline_data
        
        cos_phi, sin_phi = torch.cos(phi_virtl), torch.sin(phi_virtl)
        dx, dy = x - x_virtl, y - y_virtl
        
        x_idx = self.config.get_variable_gradient_index('x')
        y_idx = self.config.get_variable_gradient_index('y')
        s_idx = self.config.get_variable_gradient_index('s')
        
        # Gradients and Hessians for x, y, s
        if x_idx is not None:
            grad[..., x_idx] += 2 * weight * ec * sin_phi
            hessian[..., x_idx, x_idx] += 2 * weight * sin_phi**2
        
        if y_idx is not None:
            grad[..., y_idx] += 2 * weight * ec * (-cos_phi)
            hessian[..., y_idx, y_idx] += 2 * weight * cos_phi**2
        
        if x_idx is not None and y_idx is not None:
            xy_cross = 2 * weight * sin_phi * (-cos_phi)
            hessian[..., x_idx, y_idx] += xy_cross
            hessian[..., y_idx, x_idx] += xy_cross
        
        if s_idx is not None:
            dec_ds = (cos_phi * dphi_virtl_ds * dx - sin_phi * dx_virtl_ds +
                     sin_phi * dphi_virtl_ds * dy + cos_phi * dy_virtl_ds)
            grad[..., s_idx] += 2 * weight * ec * dec_ds
            
            ddec_dsds = (-sin_phi * dphi_virtl_ds**2 + cos_phi * ddphi_virtl_dds) * dx \
                - 2 * cos_phi * dphi_virtl_ds * dx_virtl_ds - sin_phi * ddx_virtl_dds \
                + (cos_phi * dphi_virtl_ds**2 + sin_phi * ddphi_virtl_dds) * dy \
                - 2 * sin_phi * dphi_virtl_ds * dy_virtl_ds + cos_phi * ddy_virtl_dds
            hessian[..., s_idx, s_idx] += 2 * weight * (dec_ds**2 + ec * ddec_dsds)
            
            if x_idx is not None:
                xs_cross = 2 * weight * (dec_ds * sin_phi + ec * cos_phi * dphi_virtl_ds)
                hessian[..., x_idx, s_idx] += xs_cross
                hessian[..., s_idx, x_idx] += xs_cross
            
            if y_idx is not None:
                ys_cross = 2 * weight * (dec_ds * (-cos_phi) + ec * sin_phi * dphi_virtl_ds)
                hessian[..., y_idx, s_idx] += ys_cross
                hessian[..., s_idx, y_idx] += ys_cross


class LagCostComponent(BaseCostComponent):
    """Lag Error Cost Component"""
    
    def is_applicable(self) -> bool:
        return self.config.has_variable('x') and self.config.has_variable('y')
    
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        _, el = self._get_tracking_errors(xu, cache, **kwargs)
        return el.square()
    
    def compute_derivatives(self, xu: torch.Tensor, grad: torch.Tensor,
                          hessian: torch.Tensor, weight: torch.Tensor,
                          cache: ComputationCache, **kwargs):
        # Retrieve cached data
        x, y = self._get_position_variables(xu, cache)
        _, el = self._get_tracking_errors(xu, cache, **kwargs)
        centerline_data = self._get_centerline_data(xu, cache, **kwargs)
        
        (x_virtl, y_virtl, dx_virtl_ds, dy_virtl_ds, ddx_virtl_dds,
         ddy_virtl_dds, phi_virtl, dphi_virtl_ds, ddphi_virtl_dds) = centerline_data
        
        cos_phi, sin_phi = torch.cos(phi_virtl), torch.sin(phi_virtl)
        dx, dy = x - x_virtl, y - y_virtl
        
        x_idx = self.config.get_variable_gradient_index('x')
        y_idx = self.config.get_variable_gradient_index('y')
        s_idx = self.config.get_variable_gradient_index('s')
        
        # Gradients and Hessians for x, y, s
        if x_idx is not None:
            grad[..., x_idx] += 2 * weight * el * (-cos_phi)
            hessian[..., x_idx, x_idx] += 2 * weight * cos_phi**2
        
        if y_idx is not None:
            grad[..., y_idx] += 2 * weight * el * (-sin_phi)
            hessian[..., y_idx, y_idx] += 2 * weight * sin_phi**2
        
        if x_idx is not None and y_idx is not None:
            xy_cross = 2 * weight * (-cos_phi) * (-sin_phi)
            hessian[..., x_idx, y_idx] += xy_cross
            hessian[..., y_idx, x_idx] += xy_cross
        
        if s_idx is not None:
            del_ds = (sin_phi * dphi_virtl_ds * dx + cos_phi * dx_virtl_ds -
                     cos_phi * dphi_virtl_ds * dy + sin_phi * dy_virtl_ds)
            grad[..., s_idx] += 2 * weight * el * del_ds
            
            ddel_dsds = (cos_phi * dphi_virtl_ds**2 + sin_phi * ddphi_virtl_dds) * dx \
                - 2 * sin_phi * dphi_virtl_ds * dx_virtl_ds + cos_phi * ddx_virtl_dds \
                + (sin_phi * dphi_virtl_ds**2 - cos_phi * ddphi_virtl_dds) * dy \
                + 2 * cos_phi * dphi_virtl_ds * dy_virtl_ds + sin_phi * ddy_virtl_dds
            hessian[..., s_idx, s_idx] += 2 * weight * (del_ds**2 + el * ddel_dsds)
            
            if x_idx is not None:
                xs_cross = 2 * weight * (del_ds * (-cos_phi) + el * sin_phi * dphi_virtl_ds)
                hessian[..., x_idx, s_idx] += xs_cross
                hessian[..., s_idx, x_idx] += xs_cross
            
            if y_idx is not None:
                ys_cross = 2 * weight * (del_ds * (-sin_phi) + el * (-cos_phi) * dphi_virtl_ds)
                hessian[..., y_idx, s_idx] += ys_cross
                hessian[..., s_idx, y_idx] += ys_cross


class ProgressCostComponent(BaseCostComponent):
    """Progress cost component (encourages rapid progress)"""
    
    def is_applicable(self) -> bool:
        return self.config.has_variable('vel_s')
    
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        def compute():
            vel_s = self.config.get_variable_value('vel_s', xu)
            dt = self.params.get('dt', 0.1)
            return -vel_s * dt
        return cache.get_or_compute('progress_cost', compute)
    
    def compute_derivatives(self, xu: torch.Tensor, grad: torch.Tensor,
                          hessian: torch.Tensor, weight: torch.Tensor,
                          cache: ComputationCache, **kwargs):
        vel_s_idx = self.config.get_variable_gradient_index('vel_s')
        dt = self.params.get('dt', 0.1)
        
        if vel_s_idx is not None:
            grad[..., vel_s_idx] += -weight * dt


class SteeringCostComponent(BaseCostComponent):
    """Steering cost components (penalty for large turns)"""
    
    def is_applicable(self) -> bool:
        return self.config.has_variable('delta')
    
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        def compute():
            delta = self.config.get_variable_value('delta', xu)
            return delta.square()
        return cache.get_or_compute('steering_cost', compute)
    
    def compute_derivatives(self, xu: torch.Tensor, grad: torch.Tensor,
                          hessian: torch.Tensor, weight: torch.Tensor,
                          cache: ComputationCache, **kwargs):
        delta = self.config.get_variable_value('delta', xu)
        delta_idx = self.config.get_variable_gradient_index('delta')
        
        if delta is not None and delta_idx is not None:
            grad[..., delta_idx] += 2 * weight * delta
            hessian[..., delta_idx, delta_idx] += 2 * weight


class AccelerationCostComponent(BaseCostComponent):
    """Acceleration cost component (penalty for large acceleration)"""
    
    def is_applicable(self) -> bool:
        return self.config.has_variable('acc')
    
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        def compute():
            acc = self.config.get_variable_value('acc', xu)
            return acc.square()
        return cache.get_or_compute('acceleration_cost', compute)
    
    def compute_derivatives(self, xu: torch.Tensor, grad: torch.Tensor,
                          hessian: torch.Tensor, weight: torch.Tensor,
                          cache: ComputationCache, **kwargs):
        acc = self.config.get_variable_value('acc', xu)
        acc_idx = self.config.get_variable_gradient_index('acc')
        
        if acc is not None and acc_idx is not None:
            grad[..., acc_idx] += 2 * weight * acc
            hessian[..., acc_idx, acc_idx] += 2 * weight


class VelocityCostComponent(BaseCostComponent):
    """Speed ​​cost component (encouraging/penalizing specific speeds)"""
    
    def is_applicable(self) -> bool:
        return self.config.has_variable('v')
    
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        def compute():
            v = self.config.get_variable_value('v', xu)
            v_ref = self.params.get('v_ref', 0.0)
            return (v - v_ref).square()
        return cache.get_or_compute('velocity_cost', compute)
    
    def compute_derivatives(self, xu: torch.Tensor, grad: torch.Tensor,
                          hessian: torch.Tensor, weight: torch.Tensor,
                          cache: ComputationCache, **kwargs):
        v = self.config.get_variable_value('v', xu)
        v_idx = self.config.get_variable_gradient_index('v')
        v_ref = self.params.get('v_ref', 0.0)
        
        if v is not None and v_idx is not None:
            grad[..., v_idx] += 2 * weight * (v - v_ref)
            hessian[..., v_idx, v_idx] += 2 * weight


class AngularVelocityCostComponent(BaseCostComponent):
    """Angular velocity cost component (penalizing large angular velocities)"""
    
    def is_applicable(self) -> bool:
        return self.config.has_variable('omega')
    
    def compute_cost(self, xu: torch.Tensor, cache: ComputationCache, **kwargs) -> torch.Tensor:
        def compute():
            omega = self.config.get_variable_value('omega', xu)
            omega_ref = self.params.get('omega_ref', 0.0)
            return (omega - omega_ref).square()
        return cache.get_or_compute('angular_velocity_cost', compute)
    
    def compute_derivatives(self, xu: torch.Tensor, grad: torch.Tensor,
                          hessian: torch.Tensor, weight: torch.Tensor,
                          cache: ComputationCache, **kwargs):
        omega = self.config.get_variable_value('omega', xu)
        omega_idx = self.config.get_variable_gradient_index('omega')
        omega_ref = self.params.get('omega_ref', 0.0)
        
        if omega is not None and omega_idx is not None:
            grad[..., omega_idx] += 2 * weight * (omega - omega_ref)
            hessian[..., omega_idx, omega_idx] += 2 * weight


# ============================================================================
# Cost Component Registry - Simply register a new cost type here.
# ============================================================================

COST_COMPONENT_REGISTRY = {
    'contouring': ContouringCostComponent,
    'lag': LagCostComponent,
    'progress': ProgressCostComponent,
    'steering': SteeringCostComponent,
    'acceleration': AccelerationCostComponent,
    'velocity': VelocityCostComponent,
    'angular_velocity': AngularVelocityCostComponent,
}


def create_cost_component(component_name: str, 
                         model_config: VehicleModelConfig,
                         **kwargs) -> BaseCostComponent:
    """
    Factory function for creating cost components

    Args:
        component_name: Cost component name
        model_config: Vehicle model configuration
        **kwargs: Additional parameters

    Returns:
        Cost component instance

    Raises:
        ValueError: Error when cost component name is unknown

    """
    if component_name.lower() not in COST_COMPONENT_REGISTRY:
        raise ValueError(
            f"Unknown cost component: {component_name}. "
            f"Available: {list(COST_COMPONENT_REGISTRY.keys())}"
        )
    
    component_class = COST_COMPONENT_REGISTRY[component_name.lower()]
    return component_class(model_config, **kwargs)


def get_available_components() -> list:
    """Get all available cost component names"""
    return list(COST_COMPONENT_REGISTRY.keys())


# Usage Example
if __name__ == "__main__":
    
    # Create model configuration
    config = create_model_config('dynamic')
    
    # Create cost component
    contouring = create_cost_component('contouring', config)
    progress = create_cost_component('progress', config, dt=0.1)
    
    print(f"Contouring applicable: {contouring.is_applicable()}")
    print(f"Progress applicable: {progress.is_applicable()}")
    
    print(f"\nAvailable components: {get_available_components()}")
    
    # Test caching mechanism
    print("\n=== Testing Cache Mechanism ===")
    cache = ComputationCache()
    xu = torch.randn(10, 1, 11)  # [N+1, batch, state+ctrl]
    
    # Simulate multiple cost components sharing a cache
    print("First component computes centerline data...")
    # contouring.compute_cost(xu, cache, centerline=some_centerline)
    
    print("Second component reuses cached centerline data...")
    # lag.compute_cost(xu, cache, centerline=some_centerline)
    
    print("Cache keys:", list(cache._cache.keys()) if hasattr(cache, '_cache') else "No cache yet")