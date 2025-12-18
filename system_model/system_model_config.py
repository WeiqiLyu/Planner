"""
Vehicle Model Configuration Module
Defines configuration information for various vehicle models, 
including state space, control space, variable mapping, and more.
"""

import torch
from typing import Optional, Dict, List, Callable
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class VariableType(Enum):
    """Enumeration of variable types"""
    STATE = "state"
    CONTROL = "control"
    DERIVED = "derived"  # Computed from other variables
    ABSENT = "absent"    # Variable does not exist in this model


@dataclass
class VariableInfo:
    """Data class describing variable information"""
    var_type: VariableType
    index: Optional[int] = None
    name: Optional[str] = None
    computation: Optional[Callable] = None  # For DERIVED variable computations


class VehicleModelConfig(ABC):
    """
    Abstract Base Class: Vehicle Model Configuration
    
    Provides a unified interface for accessing configuration information of different vehicle models, 
    including state dimension, control dimension, and variable mappings.
    """
    
    def __init__(self):
        self._variable_map = self._build_variable_map()
    
    @property
    @abstractmethod
    def state_dim(self) -> int:
        """Dimension of the state space"""
        pass
    
    @property
    @abstractmethod
    def control_dim(self) -> int:
        """Dimension of the control space"""
        pass
    
    @property
    def total_dim(self) -> int:
        """Total dimension (state + control)"""
        return self.state_dim + self.control_dim
    
    @abstractmethod
    def _build_variable_map(self) -> Dict[str, VariableInfo]:
        """Build and return the variable mapping table"""
        pass
    
    def get_variable_info(self, var_name: str) -> VariableInfo:
        """Retrieve information for a given variable"""
        return self._variable_map.get(
            var_name, 
            VariableInfo(VariableType.ABSENT)
        )
    
    def has_variable(self, var_name: str) -> bool:
        """Check whether the model includes a given variable"""
        return self.get_variable_info(var_name).var_type != VariableType.ABSENT
    
    def get_variable_value(self, var_name: str, xu: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Extract the value of a variable from the xu tensor.
        
        Args:
            var_name: Name of the variable
            xu: Concatenated state and control tensor [..., state_dim + control_dim]
            
        Returns:
            The variable tensor, or None if the variable does not exist.
        """
        var_info = self.get_variable_info(var_name)
        
        if var_info.var_type == VariableType.ABSENT:
            return None
        elif var_info.var_type == VariableType.STATE:
            return xu[..., var_info.index]
        elif var_info.var_type == VariableType.CONTROL:
            return xu[..., self.state_dim + var_info.index]
        elif var_info.var_type == VariableType.DERIVED:
            return var_info.computation(xu) if var_info.computation else None
        
        return None
    
    def get_variable_gradient_index(self, var_name: str) -> Optional[int]:
        """
        Get the index of the variable in the gradient vector.
        
        Args:
            var_name: Variable name
            
        Returns:
            Gradient index, or None if the variable is not directly optimizable.
        """
        var_info = self.get_variable_info(var_name)
        
        if var_info.var_type == VariableType.STATE:
            return var_info.index
        elif var_info.var_type == VariableType.CONTROL:
            return self.state_dim + var_info.index
        else:
            return None  # DERIVED and ABSENT types are not directly optimizable
    
    def get_all_variables(self) -> Dict[str, VariableInfo]:
        """Get information for all variables"""
        return self._variable_map.copy()
    
    def get_model_info(self) -> Dict:
        """Retrieve complete model information (for debugging)"""
        return {
            'state_dim': self.state_dim,
            'control_dim': self.control_dim,
            'total_dim': self.total_dim,
            'variables': {name: {
                'type': info.var_type.value,
                'index': info.index
            } for name, info in self._variable_map.items()}
        }


class DynamicModelConfig(VehicleModelConfig):
    """
    Dynamic Model Configuration
    
    Characteristics:
    - Steering angle (delta) is part of the state
    - Includes progress variable (s)
    - Contains full dynamic state representation
    """
    
    @property
    def state_dim(self) -> int:
        return 8
    
    @property
    def control_dim(self) -> int:
        return 3
    
    def _build_variable_map(self) -> Dict[str, VariableInfo]:
        return {
            'x': VariableInfo(VariableType.STATE, 0, 'x'),
            'y': VariableInfo(VariableType.STATE, 1, 'y'), 
            'delta': VariableInfo(VariableType.STATE, 2, 'delta'),
            'v': VariableInfo(VariableType.STATE, 3, 'v'),
            'phi': VariableInfo(VariableType.STATE, 4, 'phi'),
            'omega': VariableInfo(VariableType.STATE, 5, 'omega'),
            'beta': VariableInfo(VariableType.STATE, 6, 'beta'),
            's': VariableInfo(VariableType.STATE, 7, 's'),
            'vel_delta': VariableInfo(VariableType.CONTROL, 0, 'vel_delta'),
            'acc': VariableInfo(VariableType.CONTROL, 1, 'acc'),
            'vel_s': VariableInfo(VariableType.CONTROL, 2, 'vel_s')
        }


class KinematicModelConfig(VehicleModelConfig):
    """
    Kinematic Model Configuration
    
    Characteristics:
    - Steering angle (delta) is part of the control input
    - Includes progress variable (s)
    """
    
    @property
    def state_dim(self) -> int:
        return 4
    
    @property
    def control_dim(self) -> int:
        return 3
    
    def _build_variable_map(self) -> Dict[str, VariableInfo]:
        return {
            'x': VariableInfo(VariableType.STATE, 0, 'x'),
            'y': VariableInfo(VariableType.STATE, 1, 'y'),
            'phi': VariableInfo(VariableType.STATE, 2, 'phi'),
            's': VariableInfo(VariableType.STATE, 3, 's'),
            'delta': VariableInfo(VariableType.CONTROL, 0, 'delta'),
            'v': VariableInfo(VariableType.CONTROL, 1, 'v'),
            'vel_s': VariableInfo(VariableType.CONTROL, 2, 'vel_s')
        }

class CoupledDynamicModelConfig(VehicleModelConfig):
    """
    Coupled Dynamic Model Configuration
    
    Characteristics:
    - Steering angle (delta) is part of the state
    - Includes progress variable (s)
    - Contains full dynamic state representation
    """
    
    @property
    def state_dim(self) -> int:
        return 7
    
    @property
    def control_dim(self) -> int:
        return 3
    
    def _build_variable_map(self) -> Dict[str, VariableInfo]:
        return {
            'x': VariableInfo(VariableType.STATE, 0, 'x'),
            'y': VariableInfo(VariableType.STATE, 1, 'y'), 
            'theta': VariableInfo(VariableType.STATE, 2, 'delta'),
            'phi': VariableInfo(VariableType.STATE, 3, 'phi'),
            'delta': VariableInfo(VariableType.STATE, 4, 'delta'),
            'v': VariableInfo(VariableType.STATE, 5, 'v'),
            's': VariableInfo(VariableType.STATE, 6, 's'),
            'f': VariableInfo(VariableType.CONTROL, 0, 'f'),
            'omega': VariableInfo(VariableType.CONTROL, 1, 'omega'),
            'vel_s': VariableInfo(VariableType.CONTROL, 2, 'vel_s')
        }
    
class CoupledKinematicModelConfig(VehicleModelConfig):
    """
    Coupled Kinematic Model Configuration
    
    Characteristics:
    - Steering angle (delta) is part of the control input
    - Includes progress variable (s)
    """
    
    @property
    def state_dim(self) -> int:
        return 5
    

    @property
    def control_dim(self) -> int:
        return 3
    
    def _build_variable_map(self) -> Dict[str, VariableInfo]:
        return {
            'x': VariableInfo(VariableType.STATE, 0, 'x'),
            'y': VariableInfo(VariableType.STATE, 1, 'y'),
            'theta': VariableInfo(VariableType.STATE, 2, 'theta'),
            'phi': VariableInfo(VariableType.STATE, 3, 'phi'),
            's': VariableInfo(VariableType.STATE, 4, 's'),
            'v': VariableInfo(VariableType.CONTROL, 0, 'v'),
            'delta': VariableInfo(VariableType.CONTROL, 1, 'delta'),
            'vel_s': VariableInfo(VariableType.CONTROL, 2, 'vel_s')
        }


class GeometricModelConfig(VehicleModelConfig):
    """
    Geometric Model Configuration
    
    Characteristics:
    - Contains only position and orientation
    - No steering angle
    - No progress variable
    """
    
    @property
    def state_dim(self) -> int:
        return 3
    
    @property
    def control_dim(self) -> int:
        return 2
    
    def _build_variable_map(self) -> Dict[str, VariableInfo]:
        return {
            'x': VariableInfo(VariableType.STATE, 0, 'x'),
            'y': VariableInfo(VariableType.STATE, 1, 'y'),
            'phi': VariableInfo(VariableType.STATE, 2, 'phi'),
            'v_x': VariableInfo(VariableType.CONTROL, 0, 'v_x'),
            'v_y': VariableInfo(VariableType.CONTROL, 1, 'v_y'),
            # Speed magnitude as a derived variable
            'v': VariableInfo(
                VariableType.DERIVED, 
                computation=lambda xu: torch.sqrt(xu[..., 3]**2 + xu[..., 4]**2)
            )
        }

# ============================================================================
# Model Configuration Factory Function
# Adding a new model type only requires registering it here.
# ============================================================================
# 
def create_model_config(model_type: str) -> VehicleModelConfig:
    """
    Create a vehicle model configuration.
    
    Args:
        model_type: Model type 
                    ('dynamic', 'kinematic', 'coupled_dynamic', 
                     'coupled_kinematic', 'geometric')
        
    Returns:
        Corresponding model configuration object.
        
    Raises:
        ValueError: If the model type is unknown.
    """
    model_configs = {
        'dynamic': DynamicModelConfig,
        'kinematic': KinematicModelConfig, 
        'coupled_dynamic': CoupledDynamicModelConfig,
        'coupled_kinematic': CoupledKinematicModelConfig,
        'geometric': GeometricModelConfig
    }
    
    model_type_lower = model_type.lower()
    if model_type_lower not in model_configs:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Available: {list(model_configs.keys())}"
        )
    
    return model_configs[model_type_lower]()


# Example usage
if __name__ == "__main__":
    # Create different model configurations
    dynamic_config = create_model_config('dynamic')
    kinematic_config = create_model_config('kinematic')
    coupled_dynamic_config = create_model_config('coupled_dynamic')
    coupled_kinematic_config = create_model_config('coupled_kinematic')

    # Display model info
    print("Dynamic Model Info:")
    print(dynamic_config.get_model_info())
    
    print("\nKinematic Model Info:")
    print(kinematic_config.get_model_info())
    
    print("\nCoupled Dynamic Model Info:")
    print(coupled_dynamic_config.get_model_info())
    
    print("\nCoupled Kinematic Model Info:")
    print(coupled_kinematic_config.get_model_info())

    # Test variable access
    xu = torch.randn(10, 11)  # [batch, state_dim + control_dim]
    x = dynamic_config.get_variable_value('x', xu)
    print(f"\nExtracted x variable shape: {x.shape}")