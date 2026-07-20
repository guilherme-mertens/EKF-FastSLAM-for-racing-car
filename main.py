"""
Data-collection entry point for the Vehicle SLAM project.

Drives the vehicle live and records ground truth + raw sensor data to disk.
Run ekf_post_processor.py afterwards to replay the EKF offline on the recording.

Architecture:
- Main Thread (60Hz): Pygame rendering and user input
- Physics Thread (600Hz): Vehicle dynamics
- Sensor Threads (variable): IMU, GPS, 4x Wheel Encoders, Landmark sensor
- Supervisor Thread: ground-truth + control-input recording
"""

import sys
import json
import threading
import logging
import time
import pygame
from pathlib import Path

# For CPU affinity on macOS (optional)
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Import our modules
from src.utils.pubsub import MessageBroker
from src.vehicle import (
    VehicleParameters,
    load_parameters_from_yaml,
    setup_physics_engine
)
from src.sensors import setup_imu, setup_gps, setup_wheel_encoders, setup_landmark_sensor
from src.environment import PyGameInterface
from src.supervisor import setup_supervisor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ── Runtime rates ────────────────────────────────────────────────────────────
PHYSICS_HZ = 600.0
PHYSICS_INTEGRATION_STEPS = 3
GT_HZ = 500.0   # groundtruth.csv + control_log recording rate (ekf_post_processor.py runs the EKF offline)
IMU_HZ = 500.0
GPS_HZ = 20.0
WHEEL_ENCODER_HZ = 500.0
LANDMARK_SENSOR_HZ = 10.0


def setup_cpu_affinity():
    """
    Distribute threads across CPU cores for better performance.

    On M4 Pro, we have many cores - let's use them!
    """
    if not HAS_PSUTIL:
        logger.warning("psutil not installed - cannot set CPU affinity")
        logger.warning("Install with: pip install psutil")
        return

    try:
        cpu_count = psutil.cpu_count(logical=True)
        logger.info(f"System has {cpu_count} CPU cores (logical)")

        # Note: macOS doesn't support per-thread CPU affinity like Linux
        # But we can set process-level affinity and let the OS scheduler handle it
        # The threading will still benefit from multiple cores

        process = psutil.Process()
        logger.info(f"Process ID: {process.pid}")

        # Set process to use all available cores (default, but explicit)
        # macOS will distribute threads automatically
        logger.info("Threads will be distributed across cores by macOS scheduler")

    except Exception as e:
        logger.warning(f"Could not configure CPU affinity: {e}")


def load_vehicle_parameters():
    """Load vehicle parameters from YAML or use defaults."""
    project_root = Path(__file__).parent
    vehicle_yaml = project_root / "parameters_vehicle.yaml"
    tire_yaml = project_root / "parameters_tire.yaml"

    if vehicle_yaml.exists() and tire_yaml.exists():
        logger.info("Loading vehicle parameters from YAML files...")
        try:
            params = load_parameters_from_yaml(
                vehicle_yaml=str(vehicle_yaml),
                tire_yaml=str(tire_yaml)
            )
            logger.info("✓ Vehicle parameters loaded from YAML")
            return params
        except Exception as e:
            logger.error(f"Failed to load YAML parameters: {e}")
            logger.info("Falling back to default parameters")
            return VehicleParameters()
    else:
        logger.info("Using default vehicle parameters")
        return VehicleParameters()


class SLAMSimulation:
    """
    Main SLAM simulation coordinator.

    Manages all threads and coordinates the simulation.
    """

    def __init__(self):
        """Initialize simulation."""
        logger.info("="*60)
        logger.info("Initializing SLAM Simulation (data collection)")
        logger.info("="*60)

        self._accel_command = 0.0
        self._accel_rise_rate = 4.0      # m/s^3, throttle press
        self._accel_release_rate = 2.0   # m/s^3, throttle lift/coast
        self._accel_brake_rate = 12.0    # m/s^3, brake press

        # Setup CPU affinity
        setup_cpu_affinity()

        # Message broker for pub-sub
        self.broker = MessageBroker()

        # Load vehicle parameters
        vehicle_params = load_vehicle_parameters()

        # Create pygame interface (includes vehicle and track)
        logger.info("\n1. Creating environment...")
        self.interface = PyGameInterface(
            vehicle_params=vehicle_params,
            track_type="circuit1"
        )
        self.vehicle = self.interface.get_vehicle()
        self.track = self.interface.get_track()

        logger.info(f"   Track: {len(self.track.get_landmarks())} landmarks")
        logger.info(f"   Vehicle: {len(self.vehicle.get_state())} states")

        # Create physics engine (separate thread)
        logger.info("\n2. Creating physics engine...")
        self.physics_engine = setup_physics_engine(
            vehicle=self.vehicle,
            frequency=PHYSICS_HZ,
            integration_steps=PHYSICS_INTEGRATION_STEPS,
        )
        logger.info(
            f"   Physics: {PHYSICS_HZ:.0f}Hz with "
            f"{PHYSICS_INTEGRATION_STEPS} integration step(s)"
        )

        # Create sensors
        logger.info("\n3. Creating sensors...")

        self.imu = setup_imu(self.broker, self.vehicle, frequency=IMU_HZ)
        logger.info(f"   IMU: {IMU_HZ:.0f}Hz")

        self.gps = setup_gps(self.broker, self.vehicle, frequency=GPS_HZ)
        logger.info(f"   GPS: {GPS_HZ:.0f}Hz")

        self.wheel_encoders = setup_wheel_encoders(
            self.broker, self.vehicle, frequency=WHEEL_ENCODER_HZ
        )
        logger.info(f"   Wheel Encoders: 4x ~{WHEEL_ENCODER_HZ:.0f}Hz")

        self.landmark_sensor = setup_landmark_sensor(
            self.broker, self.vehicle,
            track_landmarks=self.track.get_landmarks(),
            max_range=15.0,
            fov=3.14159,   # frontal hemisphere (±90°)
            frequency=LANDMARK_SENSOR_HZ,
        )
        logger.info(
            f"   Landmark sensor: {LANDMARK_SENSOR_HZ:.0f}Hz, "
            f"{len(self.track.get_landmarks())} landmarks, range=30m"
        )

        # Vehicle params dict, saved to session.json for ekf_post_processor.py
        _Fz = vehicle_params.m * 9.81 / 4  # Nominal load per tire [N]
        _t = vehicle_params.tire
        self._vehicle_params_dict = {
            'mass':              vehicle_params.m,
            'Iz':                vehicle_params.I_z,
            'lf':                vehicle_params.a,
            'lr':                vehicle_params.b,
            'track_width':       vehicle_params.T_f,
            'track_width_rear':  vehicle_params.T_r,
            'wheel_radius':      vehicle_params.R_w,
            'wheel_inertia':     vehicle_params.I_y_w,
            # Linear stiffness (slope of Pacejka at origin = B*C*D = p_kx1/ky1 * Fz)
            'C_sigma':           _t.p_kx1 * _Fz,
            'C_alpha':           abs(_t.p_ky1) * _Fz,
            # Longitudinal Pacejka (Fx)
            'pacejka_Cx':        _t.p_cx1,
            'pacejka_Dx':        _t.p_dx1 * _Fz,
            'pacejka_Bx':        _t.p_kx1 / (_t.p_cx1 * _t.p_dx1),
            # Lateral Pacejka (Fy)
            'pacejka_Cy':        _t.p_cy1,
            'pacejka_Dy':        _t.p_dy1 * _Fz,
            'pacejka_By':        abs(_t.p_ky1) / (_t.p_cy1 * _t.p_dy1),
        }

        logger.info("\n4. Creating run data recorder...")
        self.supervisor = setup_supervisor(
            broker=self.broker,
            vehicle=self.vehicle,
            gt_hz=GT_HZ,
        )
        logger.info("   Supervisor: recording ground truth and session data")

        self.threads = []

        logger.info("\n" + "="*60)
        logger.info("Initialization Complete")
        logger.info("="*60 + "\n")

    def _smooth_accel_command(self, target_accel: float, dt: float) -> float:
        """Rate-limit keyboard acceleration so wheel torque changes smoothly."""
        if target_accel < self._accel_command:
            rate = self._accel_brake_rate if target_accel < 0.0 else self._accel_release_rate
        elif target_accel > self._accel_command:
            rate = self._accel_release_rate if target_accel == 0.0 else self._accel_rise_rate
        else:
            return self._accel_command

        max_delta = rate * dt
        delta = target_accel - self._accel_command
        if abs(delta) <= max_delta:
            self._accel_command = target_accel
        else:
            self._accel_command += max_delta * (1 if delta > 0 else -1)

        return self._accel_command

    def start(self):
        """Start all threads."""
        logger.info("Starting threads...")

        logger.info(f"  - Physics engine ({PHYSICS_HZ:.0f}Hz)...")
        self.physics_engine.start()
        self.threads.append(self.physics_engine)

        logger.info(f"  - IMU sensor ({IMU_HZ:.0f}Hz)...")
        self.imu.start()
        self.threads.append(self.imu)

        logger.info(f"  - GPS sensor ({GPS_HZ:.0f}Hz)...")
        self.gps.start()
        self.threads.append(self.gps)

        logger.info(f"  - Wheel encoders (4x ~{WHEEL_ENCODER_HZ:.0f}Hz)...")
        for wheel_id, encoder in self.wheel_encoders.items():
            encoder.start()
            self.threads.append(encoder)

        logger.info(f"  - Landmark sensor ({LANDMARK_SENSOR_HZ:.0f}Hz)...")
        self.landmark_sensor.start()
        self.threads.append(self.landmark_sensor)

        logger.info("  - Supervisor (ground truth collection)...")
        self.supervisor.start()
        self.threads.append(self.supervisor)

        logger.info(f"✓ Started {len(self.threads)} threads")

        logger.info("\nActive threads:")
        for thread in threading.enumerate():
            logger.info(f"  - {thread.name} (TID: {thread.ident})")

        logger.info("")

    def run(self):
        """Run main simulation loop (rendering + input in main thread)."""
        logger.info("="*60)
        logger.info("Starting Main Simulation Loop")
        logger.info("="*60)
        logger.info("\nControls:")
        logger.info("  Arrow Keys / WASD: Drive")
        logger.info("  SPACE / R: Reset")
        logger.info("  ESC: Exit")
        logger.info("")

        try:
            self.interface.running = True
            clock = pygame.time.Clock()

            while self.interface.running:
                dt = clock.tick(60) / 1000.0

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.interface.running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            self.interface.running = False
                        elif event.key in [pygame.K_SPACE, pygame.K_r]:
                            self.interface.reset()
                            self._accel_command = 0.0

                target_steer, accel = self.interface.handle_input()
                accel = self._smooth_accel_command(accel, dt)

                physics_dt = self.physics_engine.dt
                current_steer = self.vehicle.get_steering_angle()
                error = target_steer - current_steer

                if abs(error) < 0.001:
                    steer_vel = 0.0
                else:
                    steer_vel = 2.0 * (1 if error > 0 else -1)
                    max_change = 2.0 * physics_dt
                    if abs(error) < max_change:
                        steer_vel = error / physics_dt

                self.physics_engine.set_control(steer_vel, accel)

                x, y = self.vehicle.get_position()
                self.interface.trajectory.append((x, y))

                self.interface.camera.update(x, y)

                self.interface.render()

        except KeyboardInterrupt:
            logger.info("\nReceived interrupt signal...")

        finally:
            self.stop()

    def save_logs(self):
        """Save sensor logs + control inputs to session.json in the run directory."""
        run_dir = self.supervisor.get_run_dir()
        path = run_dir / 'session.json'

        def _jsonable(v):
            if hasattr(v, 'tolist'):
                return v.tolist()
            if hasattr(v, 'item'):
                return v.item()
            return v

        meta = {
            'start_time': 0.0,   # sensor logs already store relative timestamps
            'time_base': 'simulation',
            'track_type': getattr(self.track, 'track_type', 'circuit1'),
            'n_landmarks': len(self.track.get_landmarks()),
            'vehicle_params': {k: _jsonable(v) for k, v in self._vehicle_params_dict.items()},
        }

        sensor_logs = {
            'imu': self.imu.get_log(),
            'gps': self.gps.get_log(),
            **{f'wheel_encoder_{wid}': enc.get_log()
               for wid, enc in self.wheel_encoders.items()},
            'landmarks': self.supervisor.get_landmark_log(),
        }

        data = {
            'meta': meta,
            'sensor_logs': sensor_logs,
            'control_log': self.supervisor.get_control_log(),
        }

        with open(path, 'w') as f:
            json.dump(data, f)

        logger.info(f"\n✓ Session log saved → {path}")
        for name, log in sensor_logs.items():
            logger.info(f"  {name:25s}: {len(log)} samples")
        logger.info(f"  {'control_log':25s}: {len(data['control_log'])} samples")

        return str(path)

    def stop(self):
        """Stop all threads and cleanup."""
        logger.info("\n" + "="*60)
        logger.info("Shutting Down")
        logger.info("="*60)

        logger.info("Stopping threads...")

        for thread in self.threads:
            if hasattr(thread, 'stop'):
                thread.stop()

        logger.info("Waiting for threads to finish...")
        time.sleep(0.5)

        logger.info("\nThread Statistics:")
        logger.info(f"  Physics: {self.physics_engine.get_stats()}")
        logger.info(f"  IMU: {self.imu.get_stats()}")
        logger.info(f"  GPS: {self.gps.get_stats()}")
        logger.info(f"  Landmark sensor: {self.landmark_sensor.get_stats()}")
        for wheel_id, encoder in self.wheel_encoders.items():
            logger.info(f"  Encoder {wheel_id}: {encoder.get_stats()}")

        self.save_logs()

        self.supervisor.stop()

        pygame.quit()

        logger.info("\n✓ Shutdown complete")


def main():
    """Main entry point."""
    try:
        sim = SLAMSimulation()
        sim.start()
        sim.run()

    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
