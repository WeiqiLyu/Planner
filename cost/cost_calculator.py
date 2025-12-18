import torch
from typing import Tuple, List
import os
import sys

current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)

from utils import util
from system_model.system_model_config import VehicleModelConfig
from cost.cost_components import BaseCostComponent, ComputationCache


class CompositeCostCalculator:
    """
    Composite Cost Calculator

    Combines multiple cost components to compute the total cost, completely independent of specific cost types.

    To add a new cost type, simply implement and register it in `cost_components.py`.
    
    Optimization: For each computation, a shared cache object is created and used across all components to avoid redundant calculations.
    """
    
    def __init__(self, 
                 model_config: VehicleModelConfig,
                 cost_components: List[BaseCostComponent]):
        """
        Args:
            model_config: Vehicle model configuration
            cost_components: List of cost component instances
        """
        self.config = model_config
        self.components = cost_components
        
        # Validate that all components are applicable to the current model
        for component in self.components:
            if not component.is_applicable():
                raise ValueError(
                    f"Cost component '{component.name}' is not applicable "
                    f"to the current model configuration"
                )
    
    def compute_cost_terms(self, xu: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Compute all individual cost terms.
        
        Optimization: uses a shared cache to avoid redundant calculations,
        such as repeated centerline interpolations.
        
        Key: A new cache object is created for each computation.  
        The cache is shared only within a single forward pass.
        
        Args:
            xu: [N+1, n_batch, n_state+n_ctrl]
            **kwargs: Additional arguments passed to each cost component
            
        Returns:
            cost_terms: [N+1, n_batch, n_components] — cost values for each component
        """
        if len(self.components) == 0:
            batch_shape = xu.shape[:-1]
            return torch.zeros((*batch_shape, 1), dtype=xu.dtype, device=xu.device)
        
        # IMPORTANT: Create a NEW cache for this computation
        # The cache is shared only within this specific xu computation and will NOT be reused across different xu values.
        cache = ComputationCache()
        
        cost_terms = []
        for component in self.components:
            # All components share the SAME cache to avoid repeated computation
            # (e.g., computing centerline interpolants multiple times)
            cost = component.compute_cost(xu, cache, **kwargs)
            cost_terms.append(cost)
        
        # After computation, the cache is automatically discarded.
        # Next call will create a new cache.
        return torch.stack(cost_terms, dim=-1)
    
    def compute_gradients_and_hessians(self, 
                                      xu: torch.Tensor,
                                      weights: torch.Tensor,
                                      **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the gradient and Hessian of the total cost.
        
        Optimization: uses a shared cache so multiple components can reuse
        intermediate results (e.g., centerline interpolations).
        
        Key: A new cache object is created for each computation.  
        The cache is shared only within a single call.
        
        Args:
            xu: [N+1, n_batch, n_state+n_ctrl]
            weights: [n_components] — weight for each cost term
            **kwargs: Additional arguments passed to cost components
            
        Returns:
            grad: [N+1, n_batch, total_dim]
            hessian: [N+1, n_batch, total_dim, total_dim]
        """
        batch_shape = xu.shape[:-1]
        total_dim = self.config.total_dim
        
        grad = torch.zeros((*batch_shape, total_dim), dtype=xu.dtype, device=xu.device)
        hessian = torch.zeros((*batch_shape, total_dim, total_dim), 
                             dtype=xu.dtype, device=xu.device)
        
        # IMPORTANT: Create a NEW cache for this computation
        # The cache is shared only within the current xu computation and will not persist between different xu values.
        cache = ComputationCache()
        
        # Each cost component contributes its gradient and Hessian, sharing the same cache to reuse intermediate results.
        for i, component in enumerate(self.components):
            component.compute_derivatives(xu, grad, hessian, weights[i], cache, **kwargs)
        
        # After computation, the cache is destroyed.
        # The next call will automatically create a fresh one.
        return grad, hessian
