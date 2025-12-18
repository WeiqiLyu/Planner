"""
The MPCC Cost Function Module 

Provides a flexible cost function implementation based on pluggable cost components, using calculation caching to avoid duplicate calculations.

Adding a new cost type only requires modifying 'cost_components.py'; this file remains unchanged.
"""

import torch
from torch.autograd import Variable
from typing import Tuple, List, Dict, Union
import os
import sys

current_script_path = os.path.abspath(__file__)
parent_folder_path = os.path.dirname(os.path.dirname(current_script_path))
sys.path.append(parent_folder_path)

from utils import util
from system_model.system_model_config import VehicleModelConfig, create_model_config
from cost.cost_components import BaseCostComponent, create_cost_component, get_available_components
from cost.cost_calculator import CompositeCostCalculator


class MPCC_Cost(torch.nn.Module):
    """
    General MPCC cost function
    
    Fully modular and plugin-based, new cost components can be added without modifying this class.
    Automatically manages computation caching to prevent redundant calculations.
    """
    
    def __init__(self,
                 model_config: VehicleModelConfig,
                 cost_spec: Union[List[str], Dict[str, Dict]],
                 weights: torch.Tensor,
                 **global_params):
        """
        Args:
            model_config: Vehicle model configuration
            cost_spec: Cost component specification, can be either:
                       - List[str]: list of cost component names, e.g. ['contouring', 'lag', 'progress']
                       - Dict[str, Dict]: mapping of component name to its parameters, e.g. 
                         {'contouring': {}, 'progress': {'dt': 0.1}, 'velocity': {'v_ref': 10.0}}
            weights: [n_components] weights for each cost term
            **global_params: global parameters (e.g. dt), passed to all components
        """
        super().__init__()
        
        self.config = model_config
        self.global_params = global_params
        
        # Create cost components
        self.components = self._create_components(cost_spec)
        
        # Validate weight dimensions
        if len(weights) != len(self.components):
            raise ValueError(
                f"Expected {len(self.components)} weights, got {len(weights)}"
            )
        
        self.register_buffer('weights', weights)
        self.cost_calculator = CompositeCostCalculator(model_config, self.components)
    
    def _create_components(self, cost_spec: Union[List[str], Dict[str, Dict]]) -> List[BaseCostComponent]:
        """Create cost components based on the given specification"""
        components = []
        
        if isinstance(cost_spec, list):
            # Simple list form
            for component_name in cost_spec:
                component = create_cost_component(
                    component_name, 
                    self.config, 
                    **self.global_params
                )
                components.append(component)
        
        elif isinstance(cost_spec, dict):
            # Dict form, allows specific parameters for each component
            for component_name, component_params in cost_spec.items():
                # Merge global parameters and component-specific parameters
                merged_params = {**self.global_params, **component_params}
                component = create_cost_component(
                    component_name,
                    self.config,
                    **merged_params
                )
                components.append(component)
        
        else:
            raise TypeError(
                f"cost_spec must be list or dict, got {type(cost_spec)}"
            )
        
        return components
    
    def forward(self,
                xu: torch.Tensor,
                keep_components: bool = True,
                **kwargs) -> torch.Tensor:
        """
        Compute the cost
        
        Args:
            xu: [N+1, n_state+n_ctrl] or [N+1, n_batch, n_state+n_ctrl]
            keep_components: whether to keep costs separated per component
            **kwargs: additional arguments passed to cost components (e.g. centerline)
            
        Returns:
            cost: 
                if keep_components=True → [N+1, n_batch, n_components]
                else → [N+1, n_batch]
        """
        # Shape handling
        if xu.ndim == 2:
            xu = xu.unsqueeze(1)
            squeeze_output = True
        else:
            squeeze_output = False
        
         # Compute individual cost terms (internally uses cache)
        cost_terms = self.cost_calculator.compute_cost_terms(xu, **kwargs)
        
       # Apply weights or sum weighted costs
        if keep_components:
            cost = cost_terms * self.weights.view(1, 1, -1)
        else:
            cost = torch.einsum('nbc,c->nb', cost_terms, self.weights)
        
        if squeeze_output:
            cost = cost.squeeze(1)
        
        return cost
    
    def approx_quadratic(self,
                        state: torch.Tensor,
                        control: torch.Tensor,
                        diff: bool = True,
                        **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute quadratic approximation of the cost
        
        cost = 1/2 * x^T*C*x + c^T*x
        
        Args:
            state: [N+1, n_batch, n_state]
            control: [N+1, n_batch, n_ctrl]
            diff: whether to keep gradient information
            **kwargs: extra parameters passed to components (e.g. centerline)
            
        Returns:
            C: Hessian matrix [N+1, n_batch, total_dim, total_dim]
            c: linear term coefficients [N+1, n_batch, total_dim]
        """
        xu = torch.cat((state, control), dim=-1)
        
         # Compute gradients and Hessians (internally uses cache)
        grad, hessian = self.cost_calculator.compute_gradients_and_hessians(
            xu, self.weights, **kwargs
        )
        
        # Quadratic approximation parameters
        C = hessian
        c = grad - torch.matmul(hessian, xu.unsqueeze(-1)).squeeze(-1)
        
        if not diff:
            C, c = C.detach(), c.detach()
        
        return C, c
    
    def get_component_names(self) -> List[str]:
        """Get the names of all cost components"""
        return [comp.name for comp in self.components]
    
    def get_component_info(self) -> Dict:
        """Get detailed information about cost components (for debugging)"""
        info = {
            'n_components': len(self.components),
            'components': [
                {
                    'name': comp.name,
                    'applicable': comp.is_applicable(),
                    'params': comp.params
                }
                for comp in self.components
            ],
            'weights': self.weights.tolist()
        }
        return info


def approx_quadratic_autodiff(T, x, u, Cf, diff=True, **kwargs):
    """
    Compute quadratic approximation using automatic differentiation
    (for comparison and debugging)
    
    Note: supports only n_batch = 1
    """
    with torch.enable_grad():
        tau = torch.cat((x, u), dim=-1).data
        tau = Variable(tau, requires_grad=True)
        costs = list()
        hessians = list()
        grads = list()

        for t in range(T):
            tau_t = tau[t]                                    # tau_t: [n_batch, n_tau]
            cost = Cf(tau_t.unsqueeze(0), **kwargs)           # cost:  [n_batch]
            grad = torch.autograd.grad(cost.sum(), tau_t,     # grad: [n_batch, n_tau]    
                                      create_graph=True, retain_graph=True)[0]
            hessian = list()
            for v_i in range(tau.shape[2]):
                hessian.append(
                    torch.autograd.grad(grad[:, v_i].sum(), tau_t,
                                      retain_graph=True)[0]
                )
            hessian = torch.stack(hessian, dim=-1)            # hessian: [n_batch, n_tau, n_tau]
            costs.append(cost)
            grads.append(grad - util.bmv(hessian, tau_t))
            hessians.append(hessian)
            print('grad_autodiff:', grad)
        
        costs = torch.stack(costs, dim=0)
        grads = torch.stack(grads, dim=0)
        hessians = torch.stack(hessians, dim=0)
        
        if not diff:
            return hessians.data, grads.data, costs.data
        return hessians, grads, costs


# ============================================================================
# Convenience Factory Functions
# ============================================================================

def create_mpcc_cost(model_type: str,
                    cost_spec: Union[List[str], Dict[str, Dict]],
                    weights: torch.Tensor,
                    **params) -> MPCC_Cost:
    """
    Convenience factory function for creating an MPCC cost function
    
    Args:
        model_type: type of vehicle model
        cost_spec: cost component specification
        weights: cost weights
        **params: additional parameters
        
    Returns:
        MPCC_Cost object
    """
    config = create_model_config(model_type)
    return MPCC_Cost(config, cost_spec, weights, **params)


def create_standard_mpcc_cost(model_type: str,
                              weights: torch.Tensor,
                              dt: float = 0.1) -> MPCC_Cost:
    """
    Create a standard MPCC cost function 
    (contouring + lag + progress + steering)
    
    Automatically selects appropriate components based on model type.
    """
    config = create_model_config(model_type)
    
    # Automatically select cost components based on the model
    cost_spec = ['contouring', 'lag']
    
    if config.has_variable('vel_s'):
        cost_spec.append('progress')
    
    if config.has_variable('delta'):
        cost_spec.append('steering')
    
    return MPCC_Cost(config, cost_spec, weights, dt=dt)


# ============================================================================
# Usage Examples
# ============================================================================

if __name__ == "__main__":
    """Usage examples and tests"""
    
    print("Available cost components:", get_available_components())
    print()
    
    # Method 1: specify cost components as a list (simple)
    print("=== Method 1: List specification ===")
    weights1 = torch.tensor([1.0, 1.0, 0.1, 0.5])
    cost_spec1 = ['contouring', 'lag', 'progress', 'steering']
    mpcc1 = create_mpcc_cost('dynamic', cost_spec1, weights1, dt=0.1)
    print(f"Components: {mpcc1.get_component_names()}")
    print()
    
    # Method 2: specify cost components as a dict (allows per-component parameters)
    print("=== Method 2: Dict specification ===")
    weights2 = torch.tensor([1.0, 1.0, 0.1, 0.5, 0.2])
    cost_spec2 = {
        'contouring': {},
        'lag': {},
        'progress': {},
        'steering': {},
        'velocity': {'v_ref': 10.0}  # additional cost with specific parameters
    }
    mpcc2 = create_mpcc_cost('dynamic', cost_spec2, weights2, dt=0.1)
    print(f"Components: {mpcc2.get_component_names()}")
    print()
    
    # Method 3: use the standard factory (auto-selection)）
    print("=== Method 3: Standard factory ===")
    weights3 = torch.tensor([1.0, 1.0, 0.1, 0.5])
    mpcc3 = create_standard_mpcc_cost('dynamic', weights3, dt=0.1)
    print(f"Components: {mpcc3.get_component_names()}")
    print()
    
    # Demonstrate cache mechanism benefit
    print("=== Cache Mechanism Demonstration ===")
    print("When computing costs with multiple components:")
    print("- Contouring and Lag both need centerline interpolation")
    print("- With cache: centerline.center_interpolant() called ONCE")
    print("- Without cache: called TWICE (once per component)")
    print("- This saves significant computation time!")
    print()
    
    # View component information
    print("=== Component Info ===")
    import json
    print(json.dumps(mpcc1.get_component_info(), indent=2))
    
    print("\n" + "="*70)
    print("KEY OPTIMIZATION:")
    print("- Shared ComputationCache within EACH forward/backward pass")
    print("- centerline.center_interpolant() computed only ONCE per xu")
    print("- Position variables (x, y) extracted only ONCE per xu")
    print("- Tracking errors (ec, el) computed only ONCE per xu")
    print("- Cache is created fresh for each new xu value")
    print("="*70)
    print("\nCache Lifecycle:")
    print("1. forward(xu1) -> creates cache1 -> computes -> cache1 destroyed")
    print("2. forward(xu2) -> creates cache2 -> computes -> cache2 destroyed")
    print("   Each xu gets its own cache, preventing stale data bugs!")
    print("="*70)