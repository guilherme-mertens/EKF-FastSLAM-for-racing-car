"""
Vehicle parameters for multi-body vehicle dynamics model.

Consolidated parameter classes for the vehicle, tire, steering, and longitudinal dynamics.
"""

from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
from omegaconf import OmegaConf


@dataclass
class TireParameters:
    """Pacejka Magic Formula tire parameters."""

    # Longitudinal coefficients
    p_cx1: float = 1.55  # Shape factor Cfx for longitudinal force
    p_dx1: float = 2.40  # Longitudinal friction Mux at Fznom
    p_dx3: float = 0.0  # Variation of friction Mux with camber
    p_ex1: float = 0.46403  # Longitudinal curvature Efx at Fznom
    p_kx1: float = 35.0  # Longitudinal slip stiffness Kfx/Fz at Fznom
    p_hx1: float = 0.0012297  # Horizontal shift Shx at Fznom
    p_vx1: float = -8.8098e-06  # Vertical shift Svx/Fz at Fznom
    r_bx1: float = 13.276  # Slope factor for combined slip Fx reduction
    r_bx2: float = -13.778  # Variation of slope Fx reduction with kappa
    r_cx1: float = 1.2568  # Shape factor for combined slip Fx reduction
    r_ex1: float = 0.65225  # Curvature factor of combined Fx
    r_hx1: float = 0.0050722  # Shift factor for combined slip Fx reduction

    # Lateral coefficients
    p_cy1: float = 1.30  # Shape factor Cfy for lateral forces
    p_dy1: float = 2.35  # Lateral friction Muy
    p_dy3: float = -2.8821  # Variation of friction Muy with squared camber
    p_ey1: float = -0.0074722  # Lateral curvature Efy at Fznom
    p_ky1: float = -30.00  # Maximum value of stiffness Kfy/Fznom
    p_hy1: float = 0.0026747  # Horizontal shift Shy at Fznom
    p_hy3: float = 0.031415  # Variation of shift Shy with camber
    p_vy1: float = 0.037318  # Vertical shift in Svy/Fz at Fznom
    p_vy3: float = -0.32931  # Variation of shift Svy/Fz with camber
    r_by1: float = 7.1433  # Slope factor for combined Fy reduction
    r_by2: float = 9.1916  # Variation of slope Fy reduction with alpha
    r_by3: float = -0.027856  # Shift term for alpha in slope Fy reduction
    r_cy1: float = 1.0719  # Shape factor for combined Fy reduction
    r_ey1: float = -0.27572  # Curvature factor of combined Fy
    r_hy1: float = 5.7448e-06  # Shift factor for combined Fy reduction
    r_vy1: float = -0.027825  # Kappa induced side force Svyk/Muy*Fz at Fznom
    r_vy3: float = -0.27568  # Variation of Svyk/Muy*Fz with camber
    r_vy4: float = 12.12  # Variation of Svyk/Muy*Fz with alpha
    r_vy5: float = 1.9  # Variation of Svyk/Muy*Fz with kappa
    r_vy6: float = -10.704  # Variation of Svyk/Muy*Fz with atan(kappa)


@dataclass
class SteeringParameters:
    """Steering constraints and parameters."""

    min: float = -0.523  # Minimum steering angle [rad]
    max: float = 0.523  # Maximum steering angle [rad]
    v_min: float = -3.0  # Minimum steering velocity [rad/s]
    v_max: float = 3.0  # Maximum steering velocity [rad/s]
    kappa_dot_max: float = 1.5  # Maximum curvature rate
    kappa_dot_dot_max: float = 50.0  # Maximum curvature rate rate


@dataclass
class LongitudinalParameters:
    """Longitudinal dynamics constraints."""

    v_min: float = 0.0  # Minimum velocity [m/s]
    v_max: float = 33.3  # Maximum velocity [m/s]
    v_switch: float = 5.0  # Switching velocity [m/s]
    a_max: float = 15.0  # Maximum absolute acceleration [m/s^2]
    j_max: float = 50.0  # Maximum longitudinal jerk [m/s^3]
    j_dot_max: float = 10.0e3  # Maximum change of longitudinal jerk [m/s^4]


@dataclass
class VehicleParameters:
    """
    Complete vehicle parameters for multi-body dynamics model.
    Based on BMW 320i parameters from CommonRoad Vehicle Models.
    """

    # Vehicle body dimensions
    l: float = 2.95  # Vehicle length [m]
    w: float = 1.45  # Vehicle width [m]

    # Masses
    m: float = 230.0  # Total vehicle mass [kg]
    m_s: float = 190.0  # Sprung mass [kg]
    m_uf: float = 20.0  # Unsprung mass front axle, both wheels [kg]
    m_ur: float = 20.0  # Unsprung mass rear axle, both wheels [kg]

    # Axle distances from center of gravity
    a: float = 0.775  # Distance to front axle [m]
    b: float = 0.775  # Distance to rear axle [m]

    # Moments of inertia - sprung mass
    I_Phi_s: float = 25.0  # Roll moment of inertia [kg m^2]
    I_y_s: float = 90.0  # Pitch moment of inertia [kg m^2]
    I_z: float = 100.0  # Yaw moment of inertia [kg m^2]
    I_xz_s: float = 0.0  # Cross product of inertia [kg m^2]

    # Suspension parameters
    K_sf: float = 45000.0    # Front spring rate [N/m]
    K_sdf: float = 2500.0    # Front damping [N s/m]
    K_sr: float = 50000.0    # Rear spring rate [N/m]
    K_sdr: float = 2800.0    # Rear damping [N s/m]

    # Geometric parameters
    T_f: float = 1.25        # Front track width [m]
    T_r: float = 1.20        # Rear track width [m]
    K_zt: float = 120000.0   # Vertical tire rate (Racing tires are stiff)
    K_ras: float = 175186.65943700788  # Lateral spring rate at pin joint [N/m]
    K_tsf: float = -6914.881688272133  # Front auxiliary torsion roll stiffness [N m/rad]
    K_tsr: float = -2643.6009520155308  # Rear auxiliary torsion roll stiffness [N m/rad]
    K_rad: float = 10215.732056044453  # Damping at pin joint [N s/m]

    # Height parameters
    h_cg: float = 0.28  # Center of gravity height [m]
    h_raf: float = 0.0  # Front roll axis height [m]
    h_rar: float = 0.0  # Rear roll axis height [m]
    h_s: float = 0.30  # Sprung mass CG height [m]

    # Unsprung mass inertias
    I_uf: float = 30.673279563178017  # Front unsprung mass roll inertia [kg m^2]
    I_ur: float = 29.670408143156248  # Rear unsprung mass roll inertia [kg m^2]
    I_y_w: float = 0.3  # Wheel inertia [kg m^2]

    # Tire parameters
    K_lt: float = 1.6430724599974725e-05  # Lateral compliance per tire [m/N]
    R_w: float = 0.230  # Effective wheel radius [m]

    # Torque split
    T_sb: float = 0.60  # Brake torque split front/rear
    T_se: float = 0.5  # Engine torque split front/rear

    # Suspension geometry
    D_f: float = -0.39370078740157477  # Front camber change [rad/m]
    D_r: float = -0.905511811023622  # Rear camber change [rad/m]
    E_f: float = 0.0  # Front camber squared coefficient
    E_r: float = 0.0  # Rear camber squared coefficient

    # Sub-parameters
    steering: SteeringParameters = field(default_factory=SteeringParameters)
    longitudinal: LongitudinalParameters = field(default_factory=LongitudinalParameters)
    tire: TireParameters = field(default_factory=TireParameters)


def load_parameters_from_yaml(vehicle_yaml: str = None, tire_yaml: str = None) -> VehicleParameters:
    """
    Load vehicle parameters from YAML files.

    Args:
        vehicle_yaml: Path to vehicle parameters YAML file
        tire_yaml: Path to tire parameters YAML file

    Returns:
        VehicleParameters object with loaded parameters
    """
    # Create default structured config
    structured_conf = OmegaConf.structured(VehicleParameters)

    configs = [structured_conf]

    # Load vehicle YAML if provided
    if vehicle_yaml and Path(vehicle_yaml).exists():
        configs.append(OmegaConf.load(vehicle_yaml))

    # Load tire YAML if provided
    if tire_yaml and Path(tire_yaml).exists():
        configs.append(OmegaConf.load(tire_yaml))

    # Merge configurations
    merged = OmegaConf.merge(*configs)

    return OmegaConf.to_object(merged)