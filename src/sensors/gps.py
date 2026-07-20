"""
GPS sensor.

Provides:
- Position: x, y in world frame
- Velocity: vx, vy in **vehicle frame** (body-fixed axes)

Runs at 5-10Hz with variable frequency.
"""

import numpy as np
from .base_sensor import BaseSensor
from typing import Dict, Any


class GPS(BaseSensor):
    """GPS sensor providing position and velocity measurements."""

    def __init__(self, broker, vehicle, frequency: float = 10.0):
        """
        Initialize GPS sensor.

        Args:
            broker: MessageBroker instance
            vehicle: Vehicle instance
            frequency: Nominal sensor frequency in Hz (default: 10Hz)
        """
        # Noise parameters (standard deviations)
        # Consumer automotive GPS (good conditions)
        noise_std = {
            'position': 2.0,  # meters (typical consumer GPS)
            'velocity': 0.2   # m/s (velocity from GPS can be noisy)
        }

        super().__init__(
            broker=broker,
            vehicle=vehicle,
            topic='sensors/gps',
            nominal_frequency=frequency,
            frequency_jitter=0.,  # ±10% frequency variation (GPS can vary more)
            noise_std=noise_std,
            outlier_probability=0.00  # 0.2% outlier rate (occasional jumps)
        )

    def _read_sensor(self) -> Dict[str, Any]:
        """
        Read GPS data.

        Returns:
            Dictionary with:
            - position: [x, y] in world frame (meters)
            - velocity: [vx, vy] in **vehicle frame** (m/s)
        """
        # Get vehicle state
        state = self.vehicle.get_state()

        # Position in world frame
        x_world = state[0]
        y_world = state[1]

        position_world = np.array([x_world, y_world])

        # Add noise to position
        position_noisy = self.add_noise_vector(position_world, 'position')

        # Velocity in vehicle (body) frame — state[3] and state[10] are already body-frame
        vx_body = state[3]   # longitudinal velocity in body frame
        vy_body = state[10]  # lateral velocity in body frame (sprung mass)

        velocity_body = np.array([vx_body, vy_body])

        # Add noise to velocity
        velocity_noisy = self.add_noise_vector(velocity_body, 'velocity')

        return {
            'position': position_noisy,  # [x, y] in world frame
            'velocity': velocity_noisy,  # [vx, vy] in vehicle frame
            'noise_std_position': self.noise_std['position'],
            'noise_std_velocity': self.noise_std['velocity'],
            'sensor': 'gps'
        }


def setup_gps(broker, vehicle, frequency: float = 10.0) -> GPS:
    """
    Setup and return GPS sensor.

    Args:
        broker: MessageBroker instance
        vehicle: Vehicle instance
        frequency: Sensor frequency in Hz

    Returns:
        Configured GPS sensor (not started)
    """
    gps = GPS(broker, vehicle, frequency)
    return gps
