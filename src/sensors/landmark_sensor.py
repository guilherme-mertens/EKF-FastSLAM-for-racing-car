"""
Landmark sensor: detects track boundary cones/posts visible from the vehicle.

Returns range and bearing to each landmark within max_range and the frontal FOV.
Observations are published to 'sensors/landmarks' and logged for SLAM post-processing.
"""

import math
import numpy as np
from typing import List, Tuple

from .base_sensor import BaseSensor


class LandmarkSensor(BaseSensor):
    """
    Simulates a cone/landmark detector (e.g. LiDAR or stereo camera).

    For each track landmark within range and inside the frontal FOV, emits:
        [landmark_id, range_m, bearing_rad]

    bearing is measured from the vehicle heading (positive = left).
    """

    def __init__(
        self,
        broker,
        vehicle,
        track_landmarks: List[Tuple[float, float]],
        max_range: float = 20.0,
        fov: float = math.pi,
        frequency: float = 10.0,
        range_noise_std: float = 0.1,
        bearing_noise_std: float = 0.005,
    ):
        """
        Args:
            broker: MessageBroker instance.
            vehicle: Vehicle model instance.
            track_landmarks: List of (x, y) world-frame landmark positions.
            max_range: Maximum detection range in metres.
            fov: Full field-of-view angle in radians (centred on heading).
            frequency: Sensor update rate in Hz.
            range_noise_std: Gaussian range measurement noise (m).
            bearing_noise_std: Gaussian bearing measurement noise (rad).
        """
        super().__init__(
            broker=broker,
            vehicle=vehicle,
            topic="sensors/landmarks",
            nominal_frequency=frequency,
            frequency_jitter=0.05,
        )
        self._landmarks = list(track_landmarks)
        self._max_range = max_range
        self._fov = fov
        self._fov_half = fov / 2.0
        self._frequency = frequency
        self._range_noise = range_noise_std
        self._bearing_noise = bearing_noise_std

    def _read_sensor(self):
        state = self.vehicle.get_state()
        car_x = float(state[0])
        car_y = float(state[1])
        car_theta = float(state[4])

        observations = []
        for lm_id, (lx, ly) in enumerate(self._landmarks):
            dx = lx - car_x
            dy = ly - car_y
            dist = math.sqrt(dx * dx + dy * dy)

            if dist > self._max_range or dist < 1e-3:
                continue

            bearing = math.atan2(dy, dx) - car_theta
            bearing = (bearing + math.pi) % (2 * math.pi) - math.pi

            if abs(bearing) > self._fov_half:
                continue

            noisy_dist = max(0.01, dist + np.random.normal(0, self._range_noise))
            noisy_bearing = bearing + np.random.normal(0, self._bearing_noise)
            noisy_bearing = (noisy_bearing + math.pi) % (2 * math.pi) - math.pi

            observations.append([lm_id, float(noisy_dist), float(noisy_bearing)])

        return {"observations": observations}

    def get_config(self) -> dict:
        """Return detector parameters needed for offline SLAM replay."""
        return {
            "max_range": float(self._max_range),
            "fov": float(self._fov),
            "frequency": float(self._frequency),
            "range_noise_std": float(self._range_noise),
            "bearing_noise_std": float(self._bearing_noise),
        }


def setup_landmark_sensor(
    broker,
    vehicle,
    track_landmarks: List[Tuple[float, float]],
    max_range: float = 15.0,
    fov: float = math.pi,
    frequency: float = 10.0,
) -> LandmarkSensor:
    """Create and return a LandmarkSensor (not yet started)."""
    return LandmarkSensor(
        broker=broker,
        vehicle=vehicle,
        track_landmarks=track_landmarks,
        max_range=max_range,
        fov=fov,
        frequency=frequency,
    )
