"""
Sensor implementations with realistic timing and noise.

Available sensors:
- IMU: 6-axis inertial measurement (100Hz)
- GPS: Position and velocity (10Hz)
- WheelEncoder: Individual wheel speeds (50Hz per wheel)
"""

from .base_sensor import BaseSensor
from .imu import IMU, setup_imu
from .gps import GPS, setup_gps
from .wheel_encoder import WheelEncoder, setup_wheel_encoders
from .landmark_sensor import LandmarkSensor, setup_landmark_sensor

__all__ = [
    'BaseSensor',
    'IMU',
    'GPS',
    'WheelEncoder',
    'LandmarkSensor',
    'setup_imu',
    'setup_gps',
    'setup_wheel_encoders',
    'setup_landmark_sensor',
]
