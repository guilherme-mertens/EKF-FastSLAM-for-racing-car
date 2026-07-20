"""
Environment simulation and visualization using PyGame.

Provides:
- PyGameInterface: Main simulation interface
- Track: Racing circuit with landmarks
- Camera, Renderers: Visualization utilities
"""

from .pygame_interface import PyGameInterface, Config
from .track import Track
from .renderer import Camera, VehicleRenderer, TrackRenderer, HUD, Colors

__all__ = [
    'PyGameInterface',
    'Config',
    'Track',
    'Camera',
    'VehicleRenderer',
    'TrackRenderer',
    'HUD',
    'Colors'
]