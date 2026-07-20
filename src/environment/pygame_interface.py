"""
PyGame interface for SLAM simulation.

Provides visualization and interactive control for the vehicle and SLAM system.
"""

import pygame
import numpy as np
from collections import deque
import logging
from typing import Optional

from ..vehicle import VehicleModelMB, VehicleParameters
from .track import Track
from .renderer import Camera, VehicleRenderer, TrackRenderer, HUD, Colors

logger = logging.getLogger(__name__)


class Config:
    """Configuration for pygame interface."""
    # Screen settings
    SCREEN_WIDTH = 1400
    SCREEN_HEIGHT = 900
    FPS = 60

    # Scaling
    PPM = 30.0  # Pixels per meter

    # Physics
    INTEGRATION_STEPS = 10

    # Control parameters
    MAX_STEER_ANGLE = 0.5  # rad
    STEER_VELOCITY = 2.0  # rad/s
    MAX_ACCEL = 3.0  # m/s^2
    MAX_BRAKE = 5.0  # m/s^2


class PyGameInterface:
    """
    Main pygame interface for SLAM simulation.

    Handles:
    - Vehicle visualization and control
    - Track rendering
    - Camera following
    - HUD display
    - Integration with sensors and SLAM
    """

    def __init__(self, vehicle_params: Optional[VehicleParameters] = None,
                 track_type: str = "circuit1"):
        """
        Initialize pygame interface.

        Args:
            vehicle_params: Vehicle parameters (if None, uses defaults)
            track_type: Type of track to generate ("circuit1", "simple", "complex")
        """
        pygame.init()

        # Screen setup
        self.screen = pygame.display.set_mode((Config.SCREEN_WIDTH, Config.SCREEN_HEIGHT))
        pygame.display.set_caption("SLAM Simulation - Multi-Body Vehicle")
        self.clock = pygame.time.Clock()
        self.running = False

        # Track
        self.track = Track(track_type=track_type)
        logger.info(f"Loaded track: {track_type} with {len(self.track.get_landmarks())} landmarks")

        # Vehicle
        start_x, start_y, start_heading = self.track.get_start_position()
        initial_state = [start_x, start_y, 0.0, 5.0, start_heading, 0.0, 0.0]  # Start at 5 m/s
        self.vehicle = VehicleModelMB(
            parameters=vehicle_params,
            initial_state=initial_state
        )

        # Rendering
        self.camera = Camera(Config.SCREEN_WIDTH, Config.SCREEN_HEIGHT, Config.PPM)
        self.vehicle_renderer = VehicleRenderer(Config.PPM)
        self.track_renderer = TrackRenderer()
        self.hud = HUD()

        # Initialize camera to vehicle starting position
        self.camera.update(start_x, start_y)

        # Trajectory tracking
        self.trajectory = deque(maxlen=2000)

        # Control state
        self.current_steer_vel = 0.0
        self.current_accel = 0.0

        # SLAM placeholder (to be connected later)
        self.slam_active = False
        self.detected_landmarks = []

        logger.info("PyGame interface initialized")

    def reset(self):
        """Reset simulation to initial state."""
        start_x, start_y, start_heading = self.track.get_start_position()
        initial_state = [start_x, start_y, 0.0, 5.0, start_heading, 0.0, 0.0]
        self.vehicle.reset(initial_state)
        self.trajectory.clear()
        # Reset camera to vehicle position
        self.camera.update(start_x, start_y)
        # Reset control inputs
        self.current_steer_vel = 0.0
        self.current_accel = 0.0
        logger.info("Simulation reset")

    def handle_input(self) -> tuple:
        """
        Handle user input and return control commands.

        Returns:
            (target_steering_angle, acceleration)
        """
        keys = pygame.key.get_pressed()

        # Steering
        target_steer = 0.0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            target_steer = Config.MAX_STEER_ANGLE
        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            target_steer = -Config.MAX_STEER_ANGLE

        # Acceleration
        accel = 0.0
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            accel = Config.MAX_ACCEL
        elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
            accel = -Config.MAX_BRAKE

        return target_steer, accel

    def update_vehicle_control(self, target_steer: float, accel: float, dt: float):
        """
        Update vehicle control with steering velocity control.

        Args:
            target_steer: Target steering angle [rad]
            accel: Acceleration command [m/s^2]
            dt: Time step [s]
        """
        # Get current steering
        current_steer = self.vehicle.get_steering_angle()

        # Calculate steering velocity (P-controller)
        error = target_steer - current_steer

        if abs(error) < 0.001:
            steer_vel = 0.0
        else:
            steer_vel = Config.STEER_VELOCITY * np.sign(error)

            # Avoid overshooting
            max_change = Config.STEER_VELOCITY * dt
            if abs(error) < max_change:
                steer_vel = error / dt

        self.current_steer_vel = steer_vel
        self.current_accel = accel

        # Set control
        self.vehicle.set_control(steering_velocity=steer_vel, acceleration=accel)

    def update(self, dt: float):
        """
        Update simulation state.

        Args:
            dt: Time step [s]
        """
        # Sub-stepping for stability
        sub_dt = dt / Config.INTEGRATION_STEPS
        for _ in range(Config.INTEGRATION_STEPS):
            self.vehicle.update(sub_dt)

        # Update trajectory
        x, y = self.vehicle.get_position()
        self.trajectory.append((x, y))

        # Update camera
        self.camera.update(x, y)

        # TODO: Update SLAM and sensors here when integrated

    def render(self):
        """Render current frame."""
        # Clear screen
        self.screen.fill(Colors.BACKGROUND)

        # Get track bounds for grid
        bounds = self.track.get_bounds()

        # Draw grid
        self.track_renderer.draw_grid(self.screen, self.camera, bounds, spacing=5.0)

        # Draw track elements
        inner, outer = self.track.get_boundaries()
        self.track_renderer.draw_track_boundaries(self.screen, self.camera, inner, outer)

        # Optionally draw centerline (commented out for cleaner look)
        # self.track_renderer.draw_centerline(self.screen, self.camera, self.track.get_centerline())

        # Draw landmarks
        self.track_renderer.draw_landmarks(self.screen, self.camera, self.track.get_landmarks())

        # Draw vehicle
        x, y = self.vehicle.get_position()
        heading = self.vehicle.get_heading()
        steering = self.vehicle.get_steering_angle()

        self.vehicle_renderer.draw(
            self.screen, self.camera,
            x, y, heading, steering,
            trajectory=list(self.trajectory)
        )

        # Draw HUD
        vehicle_state = {
            'velocity': self.vehicle.get_velocity(),
            'steering': steering,
            'position': (x, y)
        }

        slam_info = {
            'landmarks_detected': len(self.detected_landmarks),
            'map_size': len(self.track.get_landmarks())
        }

        self.hud.draw(self.screen, vehicle_state, slam_info)

        # Update display
        pygame.display.flip()

    def run(self):
        """Main simulation loop."""
        self.running = True
        logger.info("Starting simulation loop")

        while self.running:
            dt = self.clock.tick(Config.FPS) / 1000.0

            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_SPACE:
                        self.reset()
                    elif event.key == pygame.K_r:
                        self.reset()

            # Handle input
            target_steer, accel = self.handle_input()

            # Update vehicle control
            self.update_vehicle_control(target_steer, accel, dt)

            # Update simulation
            self.update(dt)

            # Render
            self.render()

        # Cleanup
        pygame.quit()
        logger.info("Simulation ended")

    def get_vehicle(self) -> VehicleModelMB:
        """Get vehicle instance."""
        return self.vehicle

    def get_track(self) -> Track:
        """Get track instance."""
        return self.track

    def set_slam_landmarks(self, landmarks: list):
        """
        Update SLAM detected landmarks for visualization.

        Args:
            landmarks: List of detected landmark positions
        """
        self.detected_landmarks = landmarks


# Standalone test function
def main():
    """Run pygame interface as standalone simulation."""
    import sys
    from pathlib import Path

    # Try to load parameters from YAML
    project_root = Path(__file__).parent.parent.parent
    vehicle_yaml = project_root / "parameters_vehicle.yaml"
    tire_yaml = project_root / "parameters_tire.yaml"

    try:
        if vehicle_yaml.exists() and tire_yaml.exists():
            from ..vehicle import load_parameters_from_yaml
            params = load_parameters_from_yaml(
                vehicle_yaml=str(vehicle_yaml),
                tire_yaml=str(tire_yaml)
            )
            print("Loaded parameters from YAML files")
        else:
            params = VehicleParameters()
            print("Using default vehicle parameters")
    except Exception as e:
        print(f"Warning: Could not load parameters: {e}")
        params = VehicleParameters()

    # Select track type from command line or use default
    track_type = sys.argv[1] if len(sys.argv) > 1 else "circuit1"
    print(f"Track type: {track_type}")

    # Create and run interface
    interface = PyGameInterface(vehicle_params=params, track_type=track_type)

    print("\n" + "="*60)
    print("SLAM Simulation Environment")
    print("="*60)
    print("\nControls:")
    print("  Arrow Keys / WASD: Steer and accelerate")
    print("  SPACE / R: Reset simulation")
    print("  ESC: Exit")
    print("\nRed circles are landmarks for SLAM")
    print("="*60 + "\n")

    interface.run()


if __name__ == "__main__":
    main()