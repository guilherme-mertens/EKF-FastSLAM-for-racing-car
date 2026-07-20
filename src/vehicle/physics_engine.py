"""
Physics engine that runs vehicle dynamics in a separate thread.

Runs at high frequency (100Hz) independent of rendering.
"""

import threading
import time
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


class PhysicsEngine(threading.Thread):
    """
    Physics engine for vehicle dynamics.

    Runs vehicle.update() at fixed frequency in separate thread.
    """

    def __init__(self, vehicle, frequency: float = 100.0, integration_steps: int = 1):
        """
        Initialize physics engine.

        Args:
            vehicle: VehicleModelMB instance
            frequency: Physics update frequency in Hz (default: 100Hz)
            integration_steps: Sub-steps per update (default: 1)
        """
        super().__init__(daemon=True)

        self.vehicle = vehicle
        self.frequency = frequency
        self.dt = 1.0 / frequency
        self.integration_steps = integration_steps
        self.sub_dt = self.dt / integration_steps

        # Thread control
        self._running = False
        self._stop_event = threading.Event()

        # Control inputs (set by user/controller)
        self._control_lock = threading.Lock()
        self._steering_velocity = 0.0
        self._acceleration = 0.0

        # Statistics
        self.update_count = 0
        self.total_time = 0.0

        logger.info(f"PhysicsEngine initialized at {frequency} Hz with {integration_steps} sub-steps")

    def set_control(self, steering_velocity: float, acceleration: float):
        """
        Set vehicle control inputs (thread-safe).

        Args:
            steering_velocity: Steering angle velocity [rad/s]
            acceleration: Acceleration [m/s^2]
        """
        with self._control_lock:
            self._steering_velocity = steering_velocity
            self._acceleration = acceleration

    def get_control(self) -> Tuple[float, float]:
        """Get current control inputs (thread-safe)."""
        with self._control_lock:
            return self._steering_velocity, self._acceleration

    def run(self):
        """Main physics loop."""
        self._running = True
        logger.info(f"PhysicsEngine thread started (TID: {threading.get_ident()})")

        while not self._stop_event.is_set():
            start_time = time.time()

            try:
                # Get control inputs
                steer_vel, accel = self.get_control()

                # Set control on vehicle
                self.vehicle.set_control(steer_vel, accel)

                # Update vehicle dynamics (with sub-stepping)
                for _ in range(self.integration_steps):
                    self.vehicle.update(self.sub_dt)

                self.update_count += 1

            except Exception as e:
                logger.error(f"Error in PhysicsEngine: {e}", exc_info=True)

            # Maintain fixed update rate
            elapsed = time.time() - start_time
            self.total_time += elapsed
            sleep_time = max(0, self.dt - elapsed)
            self._stop_event.wait(sleep_time)

        avg_time = self.total_time / max(1, self.update_count)
        logger.info(f"PhysicsEngine stopped ({self.update_count} updates, {avg_time*1000:.2f}ms avg)")

    def stop(self):
        """Stop physics engine."""
        logger.info("Stopping PhysicsEngine...")
        self._stop_event.set()
        self.join(timeout=2.0)

    def get_stats(self) -> dict:
        """Get physics engine statistics."""
        avg_time = self.total_time / max(1, self.update_count) if self.update_count > 0 else 0
        return {
            'update_count': self.update_count,
            'frequency': self.frequency,
            'avg_update_time_ms': avg_time * 1000,
            'total_time': self.total_time
        }


def setup_physics_engine(vehicle, frequency: float = 100.0,
                        integration_steps: int = 1) -> PhysicsEngine:
    """
    Setup physics engine.

    Args:
        vehicle: VehicleModelMB instance
        frequency: Physics frequency in Hz
        integration_steps: Sub-steps per update

    Returns:
        Configured PhysicsEngine (not started)
    """
    engine = PhysicsEngine(vehicle, frequency, integration_steps)
    return engine
