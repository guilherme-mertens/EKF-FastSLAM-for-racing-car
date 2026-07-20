"""
Estimator Manager for coordinating EKF with sensor measurements.

Handles:
- High-frequency prediction loop (500-1000 Hz)
- Sensor measurement callbacks
- Control input coordination
- Estimate publishing
- Outlier rejection and validation
"""

import threading
import time
import numpy as np
import logging
from typing import Optional, Dict, Any
from collections import deque

from .extended_kalman_filter import ExtendedKalmanFilter

logger = logging.getLogger(__name__)


class EstimatorManager(threading.Thread):
    """
    Manages EKF prediction loop and sensor updates.

    Architecture:
    - Runs prediction loop at high frequency (100-200 Hz)
    - Subscribes to sensor topics on MessageBroker
    - Calls EKF update methods when measurements arrive
    - Publishes state estimates to 'estimation/state' topic
    - Handles outlier rejection and validation
    """

    def __init__(
        self,
        broker,
        vehicle,
        ekf: ExtendedKalmanFilter,
        prediction_frequency: float = 200.0,
        publish_frequency: float = 100.0,
        enable_outlier_rejection: bool = True
    ):
        """
        Initialize Estimator Manager.

        Args:
            broker: MessageBroker instance
            vehicle: VehicleModelMB instance (for control inputs)
            ekf: ExtendedKalmanFilter instance
            prediction_frequency: Prediction loop frequency (Hz)
            publish_frequency: Estimate publishing frequency (Hz)
            enable_outlier_rejection: Enable chi-squared outlier rejection
        """
        super().__init__(daemon=True, name="EstimatorManager")

        self.broker = broker
        self.vehicle = vehicle
        self.ekf = ekf

        # Timing
        self.prediction_dt = 1.0 / prediction_frequency
        self.publish_dt = 1.0 / publish_frequency
        self.last_publish_time = 0

        # Thread control
        self._running = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Statistics
        self.prediction_loop_count = 0
        self.publish_count = 0
        self.sensor_update_count = {
            'imu_accel': 0,
            'imu_gyro': 0,
            'gps': 0,
            'wheel_encoder': 0
        }

        # Buffer for syncing 4 wheel encoder measurements before joint update
        self._wheel_buffer = {'FL': None, 'FR': None, 'RL': None, 'RR': None}
        self._wheel_buffer_time = {'FL': None, 'FR': None, 'RL': None, 'RR': None}
        self._wheel_buffer_lock = threading.Lock()

        # Recent measurements (for monitoring)
        self.recent_innovations = {
            'imu_accel': deque(maxlen=100),
            'imu_gyro': deque(maxlen=100),
            'gps': deque(maxlen=100)
        }

        # Setup sensor subscriptions
        self._setup_sensor_subscriptions()

        logger.info(f"EstimatorManager initialized:")
        logger.info(f"  Prediction: {prediction_frequency} Hz")
        logger.info(f"  Publishing: {publish_frequency} Hz")
        logger.info(f"  Outlier rejection: {enable_outlier_rejection}")

    def _setup_sensor_subscriptions(self):
        """Subscribe to all sensor topics."""
        # IMU
        self.broker.subscribe('sensors/imu', self._handle_imu)
        logger.info("  ✓ Subscribed to IMU")

        # GPS
        self.broker.subscribe('sensors/gps', self._handle_gps)
        logger.info("  ✓ Subscribed to GPS")

        # Wheel encoders
        for wheel_id in ['FL', 'FR', 'RL', 'RR']:
            topic = f'sensors/wheel_encoder/{wheel_id}'
            # Use lambda with default argument to capture wheel_id
            self.broker.subscribe(
                topic,
                lambda msg, wid=wheel_id: self._handle_wheel_encoder(msg, wid)
            )
        logger.info("  ✓ Subscribed to Wheel Encoders (4x)")

    # ========================================================================
    # Main Prediction Loop
    # ========================================================================

    def run(self):
        """Main prediction loop thread."""
        self._running = True
        logger.info(f"EstimatorManager prediction loop started (TID: {threading.get_ident()})")

        while not self._stop_event.is_set():
            start_time = time.time()

            try:
                # Get control inputs from vehicle/physics
                sim_time = self._sim_time_s()
                control_inputs = self._get_control_inputs()

                # Predict to this control timestamp with the old command, then
                # store the new command for future predictions.
                self.ekf.set_control_input(
                    control_inputs['motor_torques'],
                    control_inputs['steering_angle'],
                    sim_time,
                )

                self.prediction_loop_count += 1

                # Publish estimates at lower rate
                current_time = time.time()
                if current_time - self.last_publish_time >= self.publish_dt:
                    self._publish_estimates()
                    self.last_publish_time = current_time

            except Exception as e:
                logger.error(f"Error in prediction loop: {e}", exc_info=True)

            # Maintain fixed rate
            elapsed = time.time() - start_time
            sleep_time = max(0, self.prediction_dt - elapsed)
            self._stop_event.wait(sleep_time)

        logger.info(f"EstimatorManager stopped ({self.prediction_loop_count} predictions)")

    def _get_control_inputs(self) -> Dict[str, Any]:
        """
        Get control inputs from vehicle dynamics.

        Returns:
            Dictionary with motor_torques and steering_angle
        """
        return {
            'motor_torques': self.vehicle.get_motor_torques(),
            'steering_angle': self.vehicle.get_steering_angle()
        }

    def _sim_time_s(self) -> float:
        get_sim_time = getattr(self.vehicle, "get_sim_time", None)
        if callable(get_sim_time):
            return float(get_sim_time())
        return time.time()

    def _message_time_s(self, msg: Dict[str, Any]) -> float:
        ts = msg.get("timestamp")
        if ts is None:
            return self._sim_time_s()
        return float(ts)

    # ========================================================================
    # Sensor Measurement Handlers
    # ========================================================================

    def _handle_imu(self, msg: Dict[str, Any]):
        """
        Handle IMU measurement.

        Message contains:
        - angular_velocity: [wx, wy, wz]
        - linear_acceleration: [ax, ay, az]
        """
        try:
            # Extract measurements
            angular_vel = np.array(msg['angular_velocity'])
            linear_accel = np.array(msg['linear_acceleration'])
            t = self._message_time_s(msg)

            # IMU provides wz (yaw rate) and [ax, ay] in body frame
            wz = angular_vel[2]
            ax = linear_accel[0]
            ay = linear_accel[1]

            # # Update gyro (angular velocity)
            self.ekf.update_imu_gyro(wz, t)
            self.sensor_update_count['imu_gyro'] += 1

            # # Update accelerometer
            accel_measurement = np.array([ax, ay])
            self.ekf.update_imu_accel(accel_measurement, t)
            self.sensor_update_count['imu_accel'] += 1

        except Exception as e:
            logger.error(f"Error handling IMU: {e}")

    def _handle_gps(self, msg: Dict[str, Any]):
        """
        Handle GPS measurement.

        Message contains:
        - position: [x, y] in world frame
        - velocity: [vx, vy] in vehicle frame
        """
        try:
            # Extract velocity (in vehicle frame as specified)
            velocity = np.array(msg['velocity'])
            t = self._message_time_s(msg)

            # # Validate and update
            self.ekf.update_gps(velocity, t)
            self.sensor_update_count['gps'] += 1

        except Exception as e:
            logger.error(f"Error handling GPS: {e}")

    def _handle_wheel_encoder(self, msg: Dict[str, Any], wheel_id: str):
        """
        Handle wheel encoder measurement.

        Message contains:
        - wheel_id: 'FL', 'FR', 'RL', 'RR'
        - angular_velocity: rad/s
        """
        try:
            omega = msg['angular_velocity']
            t = self._message_time_s(msg)

            with self._wheel_buffer_lock:
                self._wheel_buffer[wheel_id] = omega
                self._wheel_buffer_time[wheel_id] = t
                # Wait until all 4 wheels have a fresh measurement
                if any(v is None for v in self._wheel_buffer.values()):
                    return
                measurements = self._wheel_buffer.copy()
                measurement_t = max(self._wheel_buffer_time.values())
                self._wheel_buffer = {'FL': None, 'FR': None, 'RL': None, 'RR': None}
                self._wheel_buffer_time = {'FL': None, 'FR': None, 'RL': None, 'RR': None}

            self.ekf.update_wheel_encoders(measurements, measurement_t)
            self.sensor_update_count['wheel_encoder'] += 1

        except Exception as e:
            logger.error(f"Error handling wheel encoder {wheel_id}: {e}")


    # ========================================================================
    # Publishing
    # ========================================================================

    def _publish_estimates(self):
        """
        Publish state estimates to message broker.

        Published to topic: 'estimation/state'
        """
        try:
            # Get estimates
            state = self.ekf.get_state()
            covariance = self.ekf.get_covariance()
            vx, vy = self.ekf.get_velocity()
            w = self.ekf.get_angular_velocity()
            ax, ay = self.ekf.get_acceleration()
            slip_ratios = self.ekf.get_slip_ratios()

            # Create message
            estimate_msg = {
                'timestamp': time.time(),
                'state': state.tolist(),
                'covariance': covariance.diagonal().tolist(),  # Just diagonal for efficiency
                'velocity': {'vx': vx, 'vy': vy, 'speed': np.sqrt(vx**2 + vy**2)},
                'angular_velocity': w,
                'acceleration': {'ax': ax, 'ay': ay},
                'slip_ratios': slip_ratios,
                'statistics': self.get_statistics()
            }

            # Publish
            self.broker.publish('estimation/state', estimate_msg)
            self.publish_count += 1

        except Exception as e:
            logger.error(f"Error publishing estimates: {e}")

    # ========================================================================
    # Control and Statistics
    # ========================================================================

    def stop(self):
        """Stop estimator manager."""
        logger.info("Stopping EstimatorManager...")
        self._stop_event.set()
        self.join(timeout=2.0)

    def get_statistics(self) -> Dict:
        """
        Get estimator statistics.

        Returns:
            Dictionary with counts and metrics
        """
        return {
            'prediction_count': self.prediction_loop_count,
            'publish_count': self.publish_count,
            'sensor_updates': self.sensor_update_count.copy(),
            'ekf_stats': self.ekf.get_statistics(),
            'prediction_frequency': 1.0 / self.prediction_dt,
            'publish_frequency': 1.0 / self.publish_dt
        }

    def get_current_estimate(self) -> Dict:
        """
        Get current state estimate.

        Returns:
            Dictionary with current estimates
        """
        vx, vy = self.ekf.get_velocity()
        w = self.ekf.get_angular_velocity()
        ax, ay = self.ekf.get_acceleration()
        slip_ratios = self.ekf.get_slip_ratios()

        return {
            'velocity': {'vx': vx, 'vy': vy, 'speed': np.sqrt(vx**2 + vy**2)},
            'angular_velocity': w,
            'acceleration': {'ax': ax, 'ay': ay},
            'slip_ratios': slip_ratios,
            'state': self.ekf.get_state(),
            'covariance': self.ekf.get_covariance()
        }

    def reset(self):
        """Reset estimator to initial state."""
        with self._lock:
            self.ekf.reset()
            self.prediction_loop_count = 0
            self.publish_count = 0
            self.sensor_update_count = {k: 0 for k in self.sensor_update_count}
            self.last_publish_time = 0

        logger.info("EstimatorManager reset")


def setup_estimator_manager(
    broker,
    vehicle,
    vehicle_params: Optional[Dict] = None,
    prediction_frequency: float = 200.0,
    publish_frequency: float = 100.0
) -> EstimatorManager:
    """
    Setup estimator manager with EKF.

    Args:
        broker: MessageBroker instance
        vehicle: VehicleModelMB instance
        vehicle_params: Vehicle parameters for EKF
        prediction_frequency: Prediction loop frequency (Hz)
        publish_frequency: Estimate publishing frequency (Hz)

    Returns:
        Configured EstimatorManager (not started)
    """
    # Create EKF
    ekf = ExtendedKalmanFilter(vehicle_params=vehicle_params)

    # Create manager
    manager = EstimatorManager(
        broker=broker,
        vehicle=vehicle,
        ekf=ekf,
        prediction_frequency=prediction_frequency,
        publish_frequency=publish_frequency,
        enable_outlier_rejection=True
    )

    logger.info("EstimatorManager setup complete")

    return manager
