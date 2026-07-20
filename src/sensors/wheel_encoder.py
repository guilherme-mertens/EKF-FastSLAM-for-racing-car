"""
Wheel Encoder sensor.

Provides angular velocity measurements from individual wheels.
Each wheel has its own encoder instance.

Wheels: FL (Front Left), FR (Front Right), RL (Rear Left), RR (Rear Right)

Runs at 20-50Hz with variable frequency per wheel.
"""

import numpy as np
import math
from .base_sensor import BaseSensor
from typing import Dict, Any


class WheelEncoder(BaseSensor):
    """Wheel encoder sensor for individual wheel velocity measurement."""

    def __init__(self, broker, vehicle, wheel_id: str, frequency: float = 50.0):
        """
        Initialize wheel encoder sensor.

        Args:
            broker: MessageBroker instance
            vehicle: Vehicle instance
            wheel_id: Wheel identifier ('FL', 'FR', 'RL', 'RR')
            frequency: Nominal sensor frequency in Hz (default: 50Hz)
        """
        if wheel_id not in ['FL', 'FR', 'RL', 'RR']:
            raise ValueError(f"Invalid wheel_id: {wheel_id}. Must be FL, FR, RL, or RR")

        self.wheel_id = wheel_id

        # Noise parameters (standard deviations)
        noise_std = {
            'angular_velocity': 0.1  # rad/s
        }

        super().__init__(
            broker=broker,
            vehicle=vehicle,
            topic=f'sensors/wheel_encoder/{wheel_id}',
            nominal_frequency=frequency,
            frequency_jitter=0.0,  # ±5% frequency variation
            noise_std=noise_std,
            outlier_probability=0.000  # 0.05% outlier rate (very reliable)
        )

        # Wheel parameters
        self.wheel_radius = 0.230  # meters (from vehicle parameters)
        self.ticks_per_revolution = 1000

        # Map wheel to state indices
        # Vehicle state indices for wheel angular speeds:
        # [23]: left front, [24]: right front, [25]: left rear, [26]: right rear
        self.wheel_state_idx = {
            'FL': 23,
            'FR': 24,
            'RL': 25,
            'RR': 26
        }

    def _read_sensor(self) -> Dict[str, Any]:
        """
        Read wheel encoder data.

        Returns:
            Dictionary with:
            - wheel_id: Wheel identifier
            - angular_velocity: Wheel angular velocity (rad/s)
            - ticks: Encoder tick count (discrete)
        """
        # Get vehicle state
        state = self.vehicle.get_state()

        # Get wheel angular velocity from state
        wheel_idx = self.wheel_state_idx[self.wheel_id]
        omega = state[wheel_idx]  # rad/s

        # Add noise
        omega_noisy = self.add_noise(omega, 'angular_velocity')

        # Ensure non-negative (wheel doesn't spin backwards in our model)
        omega_noisy = max(0, omega_noisy)

        # Convert to discrete ticks (quantization)
        # This adds realistic discretization
        ticks = int(omega_noisy * self.ticks_per_revolution / (2 * math.pi))

        return {
            'wheel_id': self.wheel_id,
            'angular_velocity': omega_noisy,  # rad/s
            'ticks': ticks,  # discrete encoder count
            'sensor': 'wheel_encoder'
        }


def setup_wheel_encoders(broker, vehicle, frequency: float = 50.0) -> Dict[str, WheelEncoder]:
    """
    Setup all four wheel encoder sensors.

    Args:
        broker: MessageBroker instance
        vehicle: Vehicle instance
        frequency: Base sensor frequency in Hz (each wheel varies slightly)

    Returns:
        Dictionary of WheelEncoder instances keyed by wheel_id
    """
    encoders = {}

    # Create encoder for each wheel with slightly different frequencies
    # to simulate real asynchronous sensors
    wheel_ids = ['FL', 'FR', 'RL', 'RR']
    frequency_offsets = [0, 2, -1, 1]  # Small variations per wheel

    for wheel_id, freq_offset in zip(wheel_ids, frequency_offsets):
        wheel_freq = frequency + freq_offset
        encoder = WheelEncoder(broker, vehicle, wheel_id, wheel_freq)
        encoders[wheel_id] = encoder

    return encoders
