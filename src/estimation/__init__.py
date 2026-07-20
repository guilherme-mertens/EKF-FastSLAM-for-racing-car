"""
State estimation module for vehicle SLAM.

Provides Extended Kalman Filter for sensor fusion of:
- IMU (acceleration + gyro)
- GPS (velocity)
- Wheel encoders (slip ratios)

The EstimatorManager coordinates EKF with sensors via MessageBroker.
"""

from .extended_kalman_filter import ExtendedKalmanFilter, StateVector
from .estimator_manager import EstimatorManager, setup_estimator_manager

__all__ = [
    'ExtendedKalmanFilter',
    'StateVector',
    'EstimatorManager',
    'setup_estimator_manager'
]
