"""
Vehicle dynamics models.

This module provides a complete multi-body vehicle dynamics model with:
- Pacejka Magic Formula tire model
- Full suspension dynamics (sprung and unsprung masses)
- Steering and acceleration constraints
- Kinematic model fallback for low velocities
"""

from .vehicle_model import VehicleModelMB
from .vehicle_parameters import (
    VehicleParameters,
    TireParameters,
    SteeringParameters,
    LongitudinalParameters,
    load_parameters_from_yaml
)
from .physics_engine import PhysicsEngine, setup_physics_engine

__all__ = [
    'VehicleModelMB',
    'VehicleParameters',
    'TireParameters',
    'SteeringParameters',
    'LongitudinalParameters',
    'load_parameters_from_yaml',
    'PhysicsEngine',
    'setup_physics_engine'
]
