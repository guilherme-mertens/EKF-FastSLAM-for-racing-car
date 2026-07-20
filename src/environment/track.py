"""
Track generation for SLAM simulation.

Creates a closed-loop racing circuit with landmarks marking the boundaries.
"""

import numpy as np
from scipy.interpolate import splprep, splev
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class Track:
    """
    Generates a closed-loop racing track with landmarks.

    The track features:
    - Straight sections for acceleration
    - Sharp turns
    - Smooth curves
    - S-curves (chicanes)
    - Landmarks placed along inner and outer boundaries
    """

    def __init__(self, track_type: str = "circuit1"):
        """
        Initialize track.

        Args:
            track_type: Type of track to generate ("circuit1", "simple", "complex")
        """
        self.track_type = track_type
        self.landmarks = []
        self.inner_boundary = []
        self.outer_boundary = []
        self.centerline = []
        self.track_width = 4.0  # meters

        self._generate_track()

        logger.info(f"Track '{track_type}' generated with {len(self.landmarks)} landmarks")

    def _generate_track(self):
        """Generate track based on track type."""
        if self.track_type == "circuit1":
            self._generate_circuit1()
        elif self.track_type == "simple":
            self._generate_simple_oval()
        elif self.track_type == "complex":
            self._generate_complex_circuit()
        else:
            self._generate_circuit1()

    def _generate_circuit1(self):
        """
        Generate C/horseshoe-shaped racing circuit.

        Layout:
        - C-shape opening to the right
        - Top arm with gentle undulations
        - Sweeping left curve with S-section in the middle
        - Bottom arm with gentle undulations
        - Short closing section on the right (start/finish)
        """
        waypoints = [
            # Start / finish: top-right
            (70, 52),

            # Top arm - gentle undulations going left
            (57, 56),
            (43, 54),
            (30, 59),
            (17, 54),

            # Top-left sweeping curve
            (8, 48),
            (2, 40),
            (0, 30),

            # Left side S-curve
            (3, 21),
            (11, 14),
            (8, 5),
            (1, -3),
            (4, -12),

            # Bottom-left sweeping curve
            (10, -20),
            (20, -27),

            # Bottom arm - gentle undulations going right
            (33, -30),
            (47, -27),
            (60, -32),
            (72, -26),
        ]

        # Create smooth centerline
        self.centerline = self._smooth_path(waypoints, num_points=300)

        # Generate inner and outer boundaries
        self._generate_boundaries()

        # Place landmarks along boundaries
        self._place_landmarks_on_boundaries()

    def _generate_simple_oval(self):
        """Generate a simple oval track."""
        # Oval parameters
        length = 100.0
        width = 60.0
        num_points = 100

        centerline = []
        for i in range(num_points):
            t = 2 * np.pi * i / num_points

            # Parametric oval (rounded rectangle)
            if t < np.pi / 2:  # Right straight
                x = length / 2
                y = width / 2 * np.sin(2 * t)
            elif t < np.pi:  # Top curve
                angle = (t - np.pi / 2)
                x = length / 2 * np.cos(2 * angle)
                y = width / 2
            elif t < 3 * np.pi / 2:  # Left straight
                x = -length / 2
                y = -width / 2 * np.sin(2 * (t - np.pi))
            else:  # Bottom curve
                angle = (t - 3 * np.pi / 2)
                x = -length / 2 * np.cos(2 * angle)
                y = -width / 2

            centerline.append((x, y))

        self.centerline = centerline
        self._generate_boundaries()
        self._place_landmarks_on_boundaries()

    def _generate_complex_circuit(self):
        """Generate a complex circuit with many features."""
        waypoints = [
            (0, 0), (50, 0), (70, 10), (80, 25),
            (85, 45), (80, 65), (65, 75), (45, 80),
            (25, 78), (10, 70), (-5, 55), (-10, 35),
            (-8, 15), (-2, 5)
        ]

        self.centerline = self._smooth_path(waypoints, num_points=250)
        self._generate_boundaries()
        self._place_landmarks_on_boundaries()

    def _smooth_path(self, waypoints: List[Tuple[float, float]], num_points: int = 200) -> List[Tuple[float, float]]:
        """
        Create a smooth closed path through waypoints using periodic cubic spline.

        Args:
            waypoints: List of (x, y) waypoints
            num_points: Number of points in smooth path

        Returns:
            List of (x, y) points along smooth path
        """
        if len(waypoints) < 3:
            return waypoints

        wp_array = np.array(waypoints)
        x = wp_array[:, 0]
        y = wp_array[:, 1]

        # Fit a periodic cubic spline (per=True closes the loop smoothly)
        tck, _ = splprep([x, y], s=0, per=True, k=3)

        # Evaluate at evenly spaced parameter values (endpoint=False avoids duplicate start point)
        u_new = np.linspace(0, 1, num_points, endpoint=False)
        x_smooth, y_smooth = splev(u_new, tck)

        return [(float(x_smooth[i]), float(y_smooth[i])) for i in range(num_points)]

    def _generate_boundaries(self):
        """Generate inner and outer track boundaries from centerline."""
        self.inner_boundary = []
        self.outer_boundary = []

        half_width = self.track_width / 2

        for i, (x, y) in enumerate(self.centerline):
            # Calculate tangent vector (approximate)
            if i < len(self.centerline) - 1:
                dx = self.centerline[i + 1][0] - x
                dy = self.centerline[i + 1][1] - y
            else:
                dx = self.centerline[0][0] - x
                dy = self.centerline[0][1] - y

            # Normalize
            length = np.sqrt(dx**2 + dy**2)
            if length > 0:
                dx /= length
                dy /= length

            # Perpendicular vector (normal)
            nx = -dy
            ny = dx

            # Inner and outer points
            inner_x = x + nx * half_width
            inner_y = y + ny * half_width
            outer_x = x - nx * half_width
            outer_y = y - ny * half_width

            self.inner_boundary.append((inner_x, inner_y))
            self.outer_boundary.append((outer_x, outer_y))

    def _place_landmarks_on_boundaries(self, spacing: float = 5.0):
        """
        Place landmarks along track boundaries.

        Args:
            spacing: Approximate spacing between landmarks (meters)
        """
        self.landmarks = []

        # Place on inner boundary
        self._place_landmarks_on_path(self.inner_boundary, spacing)

        # Place on outer boundary
        self._place_landmarks_on_path(self.outer_boundary, spacing)

        logger.debug(f"Placed {len(self.landmarks)} landmarks on track boundaries")

    def _place_landmarks_on_path(self, path: List[Tuple[float, float]], spacing: float):
        """Place landmarks along a path with given spacing."""
        if not path:
            return

        accumulated_distance = 0.0
        last_landmark_pos = path[0]
        self.landmarks.append(last_landmark_pos)

        for i in range(1, len(path)):
            current_pos = path[i]
            prev_pos = path[i - 1]

            # Distance between consecutive points
            dx = current_pos[0] - prev_pos[0]
            dy = current_pos[1] - prev_pos[1]
            segment_length = np.sqrt(dx**2 + dy**2)

            accumulated_distance += segment_length

            # Check if we should place a landmark
            if accumulated_distance >= spacing:
                self.landmarks.append(current_pos)
                accumulated_distance = 0.0

    def get_landmarks(self) -> List[Tuple[float, float]]:
        """Get list of landmark positions."""
        return self.landmarks

    def get_boundaries(self) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """Get inner and outer boundary points."""
        return self.inner_boundary, self.outer_boundary

    def get_centerline(self) -> List[Tuple[float, float]]:
        """Get track centerline."""
        return self.centerline

    def is_on_track(self, x: float, y: float) -> bool:
        """
        Check if a point is on the track (between boundaries).

        Args:
            x, y: Point coordinates

        Returns:
            True if point is on track
        """
        # Simple approximation: check distance to centerline
        min_dist_to_center = float('inf')
        for cx, cy in self.centerline:
            dist = np.sqrt((x - cx)**2 + (y - cy)**2)
            min_dist_to_center = min(min_dist_to_center, dist)

        return min_dist_to_center < self.track_width / 2

    def get_start_position(self) -> Tuple[float, float, float]:
        """
        Get starting position and heading for vehicles.

        Returns:
            (x, y, heading) tuple
        """
        if not self.centerline:
            return (0.0, 0.0, 0.0)

        # Start at first centerline point
        start_x, start_y = self.centerline[0]

        # Calculate heading from first two points
        if len(self.centerline) > 1:
            dx = self.centerline[1][0] - start_x
            dy = self.centerline[1][1] - start_y
            heading = np.arctan2(dy, dx)
        else:
            heading = 0.0

        return (start_x, start_y, heading)

    def get_bounds(self) -> Tuple[float, float, float, float]:
        """
        Get bounding box of track.

        Returns:
            (min_x, max_x, min_y, max_y)
        """
        all_points = self.centerline + self.inner_boundary + self.outer_boundary

        if not all_points:
            return (-50, 50, -50, 50)

        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]

        margin = 20  # Add margin around track
        return (
            min(xs) - margin,
            max(xs) + margin,
            min(ys) - margin,
            max(ys) + margin
        )