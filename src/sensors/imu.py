"""
IMU (Inertial Measurement Unit) sensor.

Provides:
- Angular velocities (roll rate, pitch rate, yaw rate)
- Linear accelerations (ax, ay, az in body frame)

Runs at 50-100Hz with variable frequency.
"""

import numpy as np
from .base_sensor import BaseSensor
from typing import Dict, Any


class IMU(BaseSensor):
    """IMU sensor providing 6-axis inertial measurements."""

    def __init__(self, broker, vehicle, frequency: float = 100.0):
        """
        Initialize IMU sensor.

        Args:
            broker: MessageBroker instance
            vehicle: Vehicle instance
            frequency: Nominal sensor frequency in Hz (default: 100Hz)
        """
        # Noise parameters (standard deviations)
        noise_std = {
            'angular_velocity': 0.02,  # rad/s
            'linear_acceleration': 0.2  # m/s^2
        }

        super().__init__(
            broker=broker,
            vehicle=vehicle,
            topic='sensors/imu',
            nominal_frequency=frequency,
            frequency_jitter=0.0,  # ±5% frequency variation
            noise_std=noise_std,
            outlier_probability=0.00  # 0.1% outlier rate
        )


    def _read_sensor(self) -> Dict[str, Any]:
        """
        Read IMU data.

        Returns:
            Dictionary with:
            - angular_velocity: [wx, wy, wz] (rad/s) in body frame
            - linear_acceleration: [ax, ay, az] (m/s^2) in body frame
        """
        # Get full vehicle state
        state = self.vehicle.get_state()

        # Extract states (see vehicle_model.py for state vector definition)
        # state[3] = vx (longitudinal velocity)
        # state[10] = vy (lateral velocity)
        # state[12] = vz (vertical velocity)
        # state[5] = yaw_rate
        # state[7] = roll_rate
        # state[9] = pitch_rate

        # Angular velocities (already in body frame)
        wx = state[7]  # roll rate
        wy = state[9]  # pitch rate
        wz = state[5]  # yaw rate

        angular_velocity = np.array([wx, wy, wz])

        # Add noise
        angular_velocity_noisy = self.add_noise_vector(
            angular_velocity,
            'angular_velocity'
        )

        # Linear accelerations from vehicle dynamics (exact, no numerical differentiation)
        linear_acceleration = self.vehicle.get_body_accelerations()

        # Add noise
        linear_acceleration_noisy = self.add_noise_vector(
            linear_acceleration,
            'linear_acceleration'
        )

        return {
            'angular_velocity': angular_velocity_noisy,  # [wx, wy, wz] rad/s
            'linear_acceleration': linear_acceleration_noisy,  # [ax, ay, az] m/s^2
            'sensor': 'imu'
        }


def setup_imu(broker, vehicle, frequency: float = 100.0) -> IMU:
    """
    Setup and return IMU sensor.

    Args:
        broker: MessageBroker instance
        vehicle: Vehicle instance
        frequency: Sensor frequency in Hz

    Returns:
        Configured IMU sensor (not started)
    """
    imu = IMU(broker, vehicle, frequency)
    return imu