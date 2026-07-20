"""
Base class for sensors with realistic timing and noise modeling.

All sensors inherit from this class and implement the _read_sensor() method.
"""

import threading
import time
import logging
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import random

logger = logging.getLogger(__name__)


class BaseSensor(ABC, threading.Thread):
    """
    Base class for all sensors with threading support.

    Provides:
    - Variable frequency with jitter
    - Gaussian noise
    - Outlier generation (optional)
    - Thread-safe operation
    - Pub-sub messaging
    """

    def __init__(self, broker, vehicle, topic: str,
                 nominal_frequency: float,
                 frequency_jitter: float = 0.05,
                 noise_std: Optional[Dict[str, float]] = None,
                 outlier_probability: float = 0.0):
        """
        Initialize sensor.

        Args:
            broker: MessageBroker instance for publishing data
            vehicle: Vehicle instance to read ground truth from
            topic: Topic name to publish sensor data to
            nominal_frequency: Nominal sensor frequency in Hz
            frequency_jitter: Frequency variation (e.g., 0.05 = ±5%)
            noise_std: Dictionary of noise standard deviations per measurement
            outlier_probability: Probability of outlier (0.0 to 0.01 typical)
        """
        super().__init__(daemon=True)

        self.broker = broker
        self.vehicle = vehicle
        self.topic = topic

        # Timing
        self.nominal_frequency = nominal_frequency
        self.nominal_dt = 1.0 / nominal_frequency
        self.frequency_jitter = frequency_jitter

        # Noise parameters
        self.noise_std = noise_std if noise_std else {}
        self.outlier_probability = outlier_probability

        # Thread control
        self._running = False
        self._stop_event = threading.Event()

        # Statistics
        self.message_count = 0
        self.last_message_time = None

        # Measurement log: list of {'t': float, 'data': dict}
        self._log = []

        logger.info(f"{self.__class__.__name__} initialized at {nominal_frequency:.1f} Hz (±{frequency_jitter*100:.0f}%)")

    def run(self):
        """Main sensor loop (runs in separate thread)."""
        self._running = True
        logger.info(f"{self.__class__.__name__} thread started (TID: {threading.get_ident()})")

        while not self._stop_event.is_set():
            start_time = time.time()

            try:
                # Read sensor data
                data = self._read_sensor()
                measurement_time = self._measurement_time(start_time)

                # Add timestamp (when measurement was taken)
                data['timestamp'] = measurement_time
                data['wall_timestamp'] = start_time
                data['sensor_id'] = self.__class__.__name__

                # Publish to topic
                self.broker.publish(self.topic, data)

                # Save measurement to log
                self._log.append({'t': measurement_time, 'data': self._serialize(data)})

                self.message_count += 1
                self.last_message_time = start_time

            except Exception as e:
                logger.error(f"Error in {self.__class__.__name__}: {e}", exc_info=True)

            # Variable sleep time (frequency jitter)
            jitter = random.uniform(-self.frequency_jitter, self.frequency_jitter)
            actual_dt = self.nominal_dt * (1 + jitter)

            elapsed = time.time() - start_time
            sleep_time = max(0, actual_dt - elapsed)
            self._stop_event.wait(sleep_time)

        logger.info(f"{self.__class__.__name__} thread stopped (sent {self.message_count} messages)")

    @abstractmethod
    def _read_sensor(self) -> Dict[str, Any]:
        """
        Read sensor data. Must be implemented by subclasses.

        Returns:
            Dictionary containing sensor data
        """
        pass

    def _measurement_time(self, wall_time: float) -> float:
        """Return simulation time when available, otherwise wall-clock time."""
        get_sim_time = getattr(self.vehicle, "get_sim_time", None)
        if callable(get_sim_time):
            return float(get_sim_time())
        return wall_time

    def add_noise(self, value: float, std_key: str) -> float:
        """
        Add Gaussian noise to a value.

        Args:
            value: Clean value
            std_key: Key in noise_std dictionary

        Returns:
            Noisy value
        """
        if std_key not in self.noise_std:
            return value

        std = self.noise_std[std_key]

        # Check for outlier
        if random.random() < self.outlier_probability:
            # Outlier: 5-10x normal noise
            noise = np.random.normal(0, std * random.uniform(5, 10))
        else:
            # Normal Gaussian noise
            noise = np.random.normal(0, std)

        return value + noise

    def add_noise_vector(self, vector: np.ndarray, std_key: str) -> np.ndarray:
        """
        Add Gaussian noise to a vector (element-wise).

        Args:
            vector: Clean vector
            std_key: Key in noise_std dictionary

        Returns:
            Noisy vector
        """
        if std_key not in self.noise_std:
            return vector

        std = self.noise_std[std_key]

        # Check for outlier
        if random.random() < self.outlier_probability:
            noise = np.random.normal(0, std * random.uniform(5, 10), size=vector.shape)
        else:
            noise = np.random.normal(0, std, size=vector.shape)

        return vector + noise

    def stop(self):
        """Stop the sensor thread."""
        logger.info(f"Stopping {self.__class__.__name__}...")
        self._stop_event.set()
        self.join(timeout=2.0)

    def get_stats(self) -> Dict[str, Any]:
        """Get sensor statistics."""
        return {
            'sensor': self.__class__.__name__,
            'message_count': self.message_count,
            'nominal_frequency': self.nominal_frequency,
            'last_message_time': self.last_message_time
        }

    @staticmethod
    def _serialize(data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert numpy arrays to lists for JSON serialisation."""
        out = {}
        for k, v in data.items():
            if isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif hasattr(v, 'item'):   # numpy scalar
                out[k] = v.item()
            else:
                out[k] = v
        return out

    def get_log(self) -> list:
        """Return a copy of the accumulated measurement log."""
        return list(self._log)

    def save_log(self, path: str):
        """Save measurement log to a JSON file."""
        import json
        with open(path, 'w') as f:
            json.dump(self._log, f)
