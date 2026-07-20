"""
Rendering utilities for pygame visualization.

Handles drawing of track, landmarks, vehicle, and overlays.
"""

import pygame
import numpy as np
import math
from typing import Tuple, List, Optional


class Colors:
    """Color definitions."""
    # Background
    BACKGROUND = (20, 20, 20)

    # Track
    TRACK_SURFACE = (50, 50, 50)
    TRACK_LINE = (100, 100, 100)
    TRACK_BOUNDARY = (200, 200, 200)

    # Landmarks
    LANDMARK = (255, 50, 50)
    LANDMARK_DETECTED = (255, 255, 0)

    # Vehicle
    VEHICLE_BODY = (50, 150, 255)
    VEHICLE_WINDOW = (50, 50, 50)
    VEHICLE_LIGHT = (255, 255, 0)
    VEHICLE_STEERING = (0, 255, 0)

    # Trajectory
    TRAJECTORY = (50, 150, 255)
    TRAJECTORY_ESTIMATED = (255, 100, 0)

    # Grid
    GRID = (40, 40, 40)

    # UI
    TEXT = (200, 200, 200)
    TEXT_HIGHLIGHT = (0, 255, 0)


class Camera:
    """Camera for following vehicle and converting coordinates."""

    def __init__(self, screen_width: int, screen_height: int, ppm: float = 15.0):
        """
        Initialize camera.

        Args:
            screen_width: Screen width in pixels
            screen_height: Screen height in pixels
            ppm: Pixels per meter scaling factor
        """
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.ppm = ppm
        self.offset_x = 0.0
        self.offset_y = 0.0

    def update(self, target_x: float, target_y: float):
        """
        Update camera to follow target position.

        Args:
            target_x: Target x position in meters
            target_y: Target y position in meters
        """
        self.offset_x = (self.screen_width / 2) - (target_x * self.ppm)
        self.offset_y = (self.screen_height / 2) - (-target_y * self.ppm)

    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert world coordinates to screen coordinates.

        Args:
            x, y: World coordinates in meters

        Returns:
            (screen_x, screen_y) in pixels
        """
        sx = (x * self.ppm) + self.offset_x
        sy = (-y * self.ppm) + self.offset_y
        return (int(sx), int(sy))

    def screen_to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        """
        Convert screen coordinates to world coordinates.

        Args:
            sx, sy: Screen coordinates in pixels

        Returns:
            (x, y) in meters
        """
        x = (sx - self.offset_x) / self.ppm
        y = -(sy - self.offset_y) / self.ppm
        return (x, y)


class VehicleRenderer:
    """Renders vehicle sprite."""

    def __init__(self, ppm: float = 15.0):
        """
        Initialize vehicle renderer.

        Args:
            ppm: Pixels per meter
        """
        self.ppm = ppm
        self.car_length_m = 2.95
        self.car_width_m = 1.45
        self.l_px = int(self.car_length_m * ppm)
        self.w_px = int(self.car_width_m * ppm)

        # Create vehicle sprite
        self.surf = pygame.Surface((self.l_px, self.w_px), pygame.SRCALPHA)
        pygame.draw.rect(
            self.surf,
            (255, 255, 255),
            (0, 0, self.l_px, self.w_px),
            border_radius=int(0.5 * ppm)
        )
        # Windows
        pygame.draw.rect(
            self.surf,
            Colors.VEHICLE_WINDOW,
            (self.l_px * 0.6, 2, self.l_px * 0.2, self.w_px - 4)
        )
        # Headlights
        pygame.draw.rect(
            self.surf,
            Colors.VEHICLE_LIGHT,
            (self.l_px - 4, 2, 4, 6)
        )
        pygame.draw.rect(
            self.surf,
            Colors.VEHICLE_LIGHT,
            (self.l_px - 4, self.w_px - 8, 4, 6)
        )

    def draw(self, surface: pygame.Surface, camera: Camera,
             x: float, y: float, heading: float, steering: float,
             trajectory: Optional[List[Tuple[float, float]]] = None):
        """
        Draw vehicle on surface.

        Args:
            surface: pygame surface
            camera: Camera instance
            x, y: Vehicle position in meters
            heading: Vehicle heading in radians
            steering: Steering angle in radians
            trajectory: Optional list of (x, y) trajectory points
        """
        screen_x, screen_y = camera.world_to_screen(x, y)

        # Draw trajectory
        if trajectory and len(trajectory) > 1:
            points = [camera.world_to_screen(p[0], p[1]) for p in trajectory]
            if len(points) > 1:
                pygame.draw.lines(surface, Colors.TRAJECTORY, False, points, 2)

        # Prepare colored car sprite
        car_sprite = self.surf.copy()
        car_sprite.fill(Colors.VEHICLE_BODY, special_flags=pygame.BLEND_MULT)

        # Rotate sprite
        angle_deg = np.degrees(heading)
        rotated_surf = pygame.transform.rotate(car_sprite, angle_deg)
        rect = rotated_surf.get_rect(center=(screen_x, screen_y))

        surface.blit(rotated_surf, rect)

        # Draw steering indicator
        total_angle = angle_deg + np.degrees(steering)
        v_len = 30
        end_x = screen_x + v_len * math.cos(math.radians(total_angle))
        end_y = screen_y - v_len * math.sin(math.radians(total_angle))

        pygame.draw.line(surface, Colors.VEHICLE_STEERING,
                        (screen_x, screen_y), (end_x, end_y), 2)


class TrackRenderer:
    """Renders track elements."""

    def __init__(self):
        """Initialize track renderer."""
        pass

    def draw_grid(self, surface: pygame.Surface, camera: Camera,
                  bounds: Tuple[float, float, float, float], spacing: float = 10.0):
        """
        Draw reference grid.

        Args:
            surface: pygame surface
            camera: Camera instance
            bounds: (min_x, max_x, min_y, max_y) in meters
            spacing: Grid spacing in meters
        """
        min_x, max_x, min_y, max_y = bounds

        # Helper to check if coordinate is reasonable for pygame
        def is_valid_coord(coord):
            """Check if screen coordinate is within reasonable bounds."""
            x, y = coord
            # Pygame can handle coords outside screen, but extreme values cause issues
            # Allow generous margin beyond screen bounds
            margin = 10000
            return (-margin <= x <= camera.screen_width + margin and
                    -margin <= y <= camera.screen_height + margin)

        # Vertical lines
        x = int(min_x / spacing) * spacing
        while x <= max_x:
            p1 = camera.world_to_screen(x, min_y)
            p2 = camera.world_to_screen(x, max_y)
            if is_valid_coord(p1) or is_valid_coord(p2):
                try:
                    pygame.draw.line(surface, Colors.GRID, p1, p2, 1)
                except (TypeError, ValueError):
                    pass  # Skip invalid lines
            x += spacing

        # Horizontal lines
        y = int(min_y / spacing) * spacing
        while y <= max_y:
            p1 = camera.world_to_screen(min_x, y)
            p2 = camera.world_to_screen(max_x, y)
            if is_valid_coord(p1) or is_valid_coord(p2):
                try:
                    pygame.draw.line(surface, Colors.GRID, p1, p2, 1)
                except (TypeError, ValueError):
                    pass  # Skip invalid lines
            y += spacing

    def draw_track_boundaries(self, surface: pygame.Surface, camera: Camera,
                             inner_boundary: List[Tuple[float, float]],
                             outer_boundary: List[Tuple[float, float]]):
        """
        Draw track boundaries.

        Args:
            surface: pygame surface
            camera: Camera instance
            inner_boundary: List of (x, y) points
            outer_boundary: List of (x, y) points
        """
        if len(inner_boundary) > 2:
            try:
                points = [camera.world_to_screen(p[0], p[1]) for p in inner_boundary]
                pygame.draw.lines(surface, Colors.TRACK_BOUNDARY, True, points, 3)
            except (TypeError, ValueError, OverflowError):
                pass  # Skip if coordinates are invalid

        if len(outer_boundary) > 2:
            try:
                points = [camera.world_to_screen(p[0], p[1]) for p in outer_boundary]
                pygame.draw.lines(surface, Colors.TRACK_BOUNDARY, True, points, 3)
            except (TypeError, ValueError, OverflowError):
                pass  # Skip if coordinates are invalid

    def draw_centerline(self, surface: pygame.Surface, camera: Camera,
                       centerline: List[Tuple[float, float]]):
        """
        Draw track centerline.

        Args:
            surface: pygame surface
            camera: Camera instance
            centerline: List of (x, y) points
        """
        if len(centerline) > 2:
            try:
                points = [camera.world_to_screen(p[0], p[1]) for p in centerline]
                pygame.draw.lines(surface, Colors.TRACK_LINE, True, points, 1)
            except (TypeError, ValueError, OverflowError):
                pass  # Skip if coordinates are invalid

    def draw_landmarks(self, surface: pygame.Surface, camera: Camera,
                      landmarks: List[Tuple[float, float]], radius: float = 0.2):
        """
        Draw landmarks.

        Args:
            surface: pygame surface
            camera: Camera instance
            landmarks: List of (x, y) landmark positions
            radius: Landmark radius in meters
        """
        radius_px = max(3, int(radius * camera.ppm))
        for lm_x, lm_y in landmarks:
            try:
                screen_pos = camera.world_to_screen(lm_x, lm_y)
                # Only draw if on or near screen
                if (-1000 <= screen_pos[0] <= camera.screen_width + 1000 and
                    -1000 <= screen_pos[1] <= camera.screen_height + 1000):
                    pygame.draw.circle(surface, Colors.LANDMARK, screen_pos, radius_px)
                    pygame.draw.circle(surface, (255, 255, 255), screen_pos, radius_px, 1)
            except (TypeError, ValueError, OverflowError):
                pass  # Skip invalid landmarks


class HUD:
    """Heads-up display for showing vehicle state and info."""

    def __init__(self, font_size: int = 16):
        """
        Initialize HUD.

        Args:
            font_size: Font size for text
        """
        self.font = pygame.font.SysFont("monospace", font_size)

    def draw(self, surface: pygame.Surface, vehicle_state: dict,
             slam_info: Optional[dict] = None):
        """
        Draw HUD information.

        Args:
            surface: pygame surface
            vehicle_state: Dictionary with vehicle state info
            slam_info: Optional dictionary with SLAM info
        """
        lines = []

        # Vehicle info
        lines.append("SLAM Simulation")
        lines.append(f"Velocity: {vehicle_state.get('velocity', 0):.1f} m/s")
        lines.append("----------------")

        # Steering info
        if 'steering' in vehicle_state:
            lines.append(f"Steering: {vehicle_state['steering']:.3f} rad")

        # Position
        if 'position' in vehicle_state:
            x, y = vehicle_state['position']
            lines.append(f"Position: ({x:.1f}, {y:.1f})")

        # SLAM info
        if slam_info:
            lines.append("")
            lines.append("SLAM Status:")
            if 'landmarks_detected' in slam_info:
                lines.append(f"Landmarks: {slam_info['landmarks_detected']}")
            if 'map_size' in slam_info:
                lines.append(f"Map size: {slam_info['map_size']}")

        # Controls hint
        lines.append("")
        lines.append("Controls:")
        lines.append("  Arrows: Steer/Accel")
        lines.append("  SPACE: Reset")
        lines.append("  ESC: Exit")

        # Render text
        y_offset = 20
        for line in lines:
            color = Colors.TEXT
            if "SLAM" in line or "Landmarks" in line:
                color = Colors.TEXT_HIGHLIGHT

            text = self.font.render(line, True, color)
            surface.blit(text, (20, y_offset))
            y_offset += 20
