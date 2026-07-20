"""
Multi-body vehicle dynamics model with Magic Formula tire model.

Based on DOT (Department of Transportation) vehicle dynamics.
Reference: Althoff, M. and Würsching, G. "CommonRoad: Vehicle Models", 2020

State vector (29 states):
    x[0-5]:   Basic dynamics (x, y, steering, vx, yaw, yaw_rate)
    x[6-12]:  Sprung mass (roll, roll_rate, pitch, pitch_rate, vy, z, vz)
    x[13-17]: Front unsprung mass (roll_f, roll_rate_f, vy_f, z_f, vz_f)
    x[18-22]: Rear unsprung mass (roll_r, roll_rate_r, vy_r, z_r, vz_r)
    x[23-26]: Wheel angular speeds (LF, RF, LR, RR)
    x[27-28]: Compliant joint deflections (delta_y_f, delta_y_r)

Control inputs:
    u[0]: Steering angle velocity [rad/s]
    u[1]: Acceleration [m/s^2]
"""

import numpy as np
import math
import threading
import logging
from typing import List, Tuple
from .vehicle_parameters import VehicleParameters, load_parameters_from_yaml

logger = logging.getLogger(__name__)


class VehicleModelMB:
    """
    Multi-body vehicle dynamics model with full suspension and tire dynamics.
    """

    # Constants
    GRAVITY = 9.81  # m/s^2
    LOW_VELOCITY_THRESHOLD = 0.1  # m/s - threshold for kinematic model switch

    def __init__(self, parameters: VehicleParameters = None, initial_state: List[float] = None):
        """
        Initialize vehicle model.

        Args:
            parameters: VehicleParameters object. If None, uses defaults.
            initial_state: Initial state [x, y, delta, vx, yaw, yaw_rate, beta]
                          If None, starts at origin with zero velocity.
        """
        self._lock = threading.Lock()

        # Load parameters
        self.params = parameters if parameters else VehicleParameters()

        # Initialize state (29 states)
        if initial_state is None:
            initial_state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # [x, y, delta, vx, yaw, yaw_rate, beta]

        self.state = np.array(self._initialize_state(initial_state), dtype=float)
        self._sim_time = 0.0

        # Control inputs [steering_velocity, acceleration]
        self.control = np.array([0.0, 0.0], dtype=float)

        # Last computed body-frame specific force (ax, ay, az) — updated every step
        self._body_accelerations = np.array([0.0, 0.0, self.GRAVITY])

        logger.info("Multi-body vehicle model initialized")

    def _initialize_state(self, init_state: List[float]) -> List[float]:
        """
        Initialize full 29-state vector from basic initial conditions.

        Args:
            init_state: [x, y, delta, vel, yaw, yaw_rate, beta]

        Returns:
            Full 29-state vector
        """
        sx0, sy0, delta0, vel0, psi0, dot_psi0, beta0 = init_state

        # Auxiliary initial states for vertical forces
        F0_z_f = self.params.m_s * self.GRAVITY * self.params.b / (self.params.a + self.params.b) + \
                 self.params.m_uf * self.GRAVITY
        F0_z_r = self.params.m_s * self.GRAVITY * self.params.a / (self.params.a + self.params.b) + \
                 self.params.m_ur * self.GRAVITY

        # Build initial state vector
        x0 = [
            # Basic states [0-5]
            sx0,  # x-position
            sy0,  # y-position
            delta0,  # steering angle
            math.cos(beta0) * vel0,  # velocity in x-direction
            psi0,  # yaw angle
            dot_psi0,  # yaw rate

            # Sprung mass states [6-12]
            0.0,  # roll angle
            0.0,  # roll rate
            0.0,  # pitch angle
            0.0,  # pitch rate
            math.sin(beta0) * vel0,  # velocity in y-direction
            0.0,  # z-position (zero = steady state)
            0.0,  # velocity in z-direction

            # Front unsprung mass states [13-17]
            0.0,  # roll angle front
            0.0,  # roll rate front
            math.sin(beta0) * vel0 + self.params.a * dot_psi0,  # vy front
            F0_z_f / (2 * self.params.K_zt),  # z-position front
            0.0,  # vz front

            # Rear unsprung mass states [18-22]
            0.0,  # roll angle rear
            0.0,  # roll rate rear
            math.sin(beta0) * vel0 - self.params.b * dot_psi0,  # vy rear
            F0_z_r / (2 * self.params.K_zt),  # z-position rear
            0.0,  # vz rear

            # Wheel angular speeds [23-26]
            math.cos(beta0) * vel0 / self.params.R_w,  # left front
            math.cos(beta0) * vel0 / self.params.R_w,  # right front
            math.cos(beta0) * vel0 / self.params.R_w,  # left rear
            math.cos(beta0) * vel0 / self.params.R_w,  # right rear

            # Compliant joint deflections [27-28]
            0.0,  # delta_y_f
            0.0,  # delta_y_r
        ]

        return x0

    def update(self, dt: float):
        """
        Update vehicle state using explicit Euler integration.

        Args:
            dt: Time step [s]
        """
        with self._lock:
            # Compute state derivatives
            f = self._dynamics(self.state, self.control)

            # Cache body-frame specific force (what an IMU measures) before integration.
            # From Newton-Euler in rotating body frame:
            #   dvx/dt = Fx/m + wz*vy  →  ax = Fx/m = f[3] - wz*vy
            #   dvy/dt = Fy/m - wz*vx  →  ay = Fy/m = f[10] + wz*vx
            #   dvz/dt = g - Fz/m      →  az = Fz/m = g - f[12]  (reads +g when stationary)
            wz = self.state[5]
            vx = self.state[3]
            vy = self.state[10]
            self._body_accelerations = np.array([
                f[3] - wz * vy,
                f[10] + wz * vx,
                self.GRAVITY - f[12],
            ])

            # Euler integration
            self.state = self.state + np.array(f) * dt
            self._sim_time += dt

            # Enforce constraints
            self._enforce_constraints()

    def _dynamics(self, x: np.ndarray, u_init: np.ndarray) -> List[float]:
        """
        Compute state derivatives (right-hand side of ODEs).

        Args:
            x: Current state vector (29 elements)
            u_init: Control inputs [steering_velocity, acceleration]

        Returns:
            State derivatives (29 elements)
        """
        p = self.params

        # Apply constraints to control inputs
        u = [
            self._apply_steering_constraints(x[2], u_init[0]),
            self._apply_acceleration_constraints(x[3], u_init[1])
        ]

        # Compute slip angle and velocity at CG
        if abs(x[3]) < self.LOW_VELOCITY_THRESHOLD:
            beta = 0.0
        else:
            beta = math.atan2(x[10], x[3])
        vel = math.sqrt(x[3]**2 + x[10]**2)

        # Vertical tire forces
        F_z_LF, F_z_RF, F_z_LR, F_z_RR = self._compute_vertical_forces(x)

        # Individual tire speeds
        # Left wheels at +b/2 in ISO body frame (y=left): v_x = vx - r*(b/2)
        # Right wheels at -b/2 in ISO body frame:          v_x = vx + r*(b/2)
        u_w_lf = max(0.0, (x[3] - 0.5*p.T_f*x[5])*math.cos(x[2]) + (x[10] + p.a*x[5])*math.sin(x[2]))
        u_w_rf = max(0.0, (x[3] + 0.5*p.T_f*x[5])*math.cos(x[2]) + (x[10] + p.a*x[5])*math.sin(x[2]))
        u_w_lr = max(0.0, x[3] - 0.5*p.T_r*x[5])
        u_w_rr = max(0.0, x[3] + 0.5*p.T_r*x[5])

        # Longitudinal slip ratios
        s_lf, s_rf, s_lr, s_rr = self._compute_longitudinal_slip(x, u_w_lf, u_w_rf, u_w_lr, u_w_rr)

        # Lateral slip angles
        alpha_LF, alpha_RF, alpha_LR, alpha_RR = self._compute_lateral_slip_angles(x)

        # Auxiliary suspension movements and camber angles
        z_SLF, z_SRF, z_SLR, z_SRR = self._compute_suspension_deflections(x)
        dz_SLF, dz_SRF, dz_SLR, dz_SRR = self._compute_suspension_velocities(x)
        gamma_LF, gamma_RF, gamma_LR, gamma_RR = self._compute_camber_angles(x, z_SLF, z_SRF, z_SLR, z_SRR)

        # Tire forces using Magic Formula
        tire_forces = self._compute_tire_forces(
            s_lf, s_rf, s_lr, s_rr,
            alpha_LF, alpha_RF, alpha_LR, alpha_RR,
            gamma_LF, gamma_RF, gamma_LR, gamma_RR,
            F_z_LF, F_z_RF, F_z_LR, F_z_RR
        )
        F_x_LF, F_x_RF, F_x_LR, F_x_RR = tire_forces['longitudinal']
        F_y_LF, F_y_RF, F_y_LR, F_y_RR = tire_forces['lateral']

        # Suspension forces
        F_SLF, F_SRF, F_SLR, F_SRR, F_RAF, F_RAR = self._compute_suspension_forces(
            x, z_SLF, z_SRF, z_SLR, z_SRR, dz_SLF, dz_SRF, dz_SLR, dz_SRR
        )

        # Aggregate forces for equations of motion
        forces = self._aggregate_forces(
            x, F_x_LF, F_x_RF, F_x_LR, F_x_RR,
            F_y_LF, F_y_RF, F_y_LR, F_y_RR,
            F_SLF, F_SRF, F_SLR, F_SRR,
            F_RAF, F_RAR, F_z_LF, F_z_RF, F_z_LR, F_z_RR
        )

        # Compute state derivatives
        f = self._compute_state_derivatives(x, u, beta, vel, forces, F_x_LF, F_x_RF, F_x_LR, F_x_RR)

        return f

    def _compute_vertical_forces(self, x: np.ndarray) -> Tuple[float, float, float, float]:
        """Compute vertical forces on each tire."""
        p = self.params

        F_z_LF = (x[16] + p.R_w*(math.cos(x[13]) - 1) - 0.5*p.T_f*math.sin(x[13])) * p.K_zt
        F_z_RF = (x[16] + p.R_w*(math.cos(x[13]) - 1) + 0.5*p.T_f*math.sin(x[13])) * p.K_zt
        F_z_LR = (x[21] + p.R_w*(math.cos(x[18]) - 1) - 0.5*p.T_r*math.sin(x[18])) * p.K_zt
        F_z_RR = (x[21] + p.R_w*(math.cos(x[18]) - 1) + 0.5*p.T_r*math.sin(x[18])) * p.K_zt

        return F_z_LF, F_z_RF, F_z_LR, F_z_RR

    def _compute_longitudinal_slip(self, x: np.ndarray, u_w_lf: float, u_w_rf: float,
                                   u_w_lr: float, u_w_rr: float) -> Tuple[float, float, float, float]:
        """Compute longitudinal slip ratios for each tire."""
        if abs(x[3]) < self.LOW_VELOCITY_THRESHOLD:
            return 0.0, 0.0, 0.0, 0.0

        p = self.params
        V_MIN = 0.1 # Minimum safe velocity to prevent singularity
        s_lf = (p.R_w * x[23] - u_w_lf) / max(u_w_lf, V_MIN)
        s_rf = (p.R_w * x[24] - u_w_rf) / max(u_w_rf, V_MIN)
        s_lr = (p.R_w * x[25] - u_w_lr) / max(u_w_lr, V_MIN)
        s_rr = (p.R_w * x[26] - u_w_rr) / max(u_w_rr, V_MIN)

        return s_lf, s_rf, s_lr, s_rr

    def _compute_lateral_slip_angles(self, x: np.ndarray) -> Tuple[float, float, float, float]:
        """Compute lateral slip angles for each tire."""
        if abs(x[3]) < self.LOW_VELOCITY_THRESHOLD:
            return 0.0, 0.0, 0.0, 0.0

        p = self.params
        alpha_LF = math.atan2(x[10] + p.a*x[5] - x[14]*(p.R_w - x[16]), x[3] - 0.5*p.T_f*x[5]) - x[2]
        alpha_RF = math.atan2(x[10] + p.a*x[5] - x[14]*(p.R_w - x[16]), x[3] + 0.5*p.T_f*x[5]) - x[2]
        alpha_LR = math.atan2(x[10] - p.b*x[5] - x[19]*(p.R_w - x[21]), x[3] - 0.5*p.T_r*x[5])
        alpha_RR = math.atan2(x[10] - p.b*x[5] - x[19]*(p.R_w - x[21]), x[3] + 0.5*p.T_r*x[5])

        return alpha_LF, alpha_RF, alpha_LR, alpha_RR

    def _compute_suspension_deflections(self, x: np.ndarray) -> Tuple[float, float, float, float]:
        """Compute suspension deflections."""
        p = self.params

        z_SLF = (p.h_s - p.R_w + x[16] - x[11])/math.cos(x[6]) - p.h_s + p.R_w + p.a*x[8] + 0.5*(x[6] - x[13])*p.T_f
        z_SRF = (p.h_s - p.R_w + x[16] - x[11])/math.cos(x[6]) - p.h_s + p.R_w + p.a*x[8] - 0.5*(x[6] - x[13])*p.T_f
        z_SLR = (p.h_s - p.R_w + x[21] - x[11])/math.cos(x[6]) - p.h_s + p.R_w - p.b*x[8] + 0.5*(x[6] - x[18])*p.T_r
        z_SRR = (p.h_s - p.R_w + x[21] - x[11])/math.cos(x[6]) - p.h_s + p.R_w - p.b*x[8] - 0.5*(x[6] - x[18])*p.T_r

        return z_SLF, z_SRF, z_SLR, z_SRR

    def _compute_suspension_velocities(self, x: np.ndarray) -> Tuple[float, float, float, float]:
        """Compute suspension velocities."""
        p = self.params

        dz_SLF = x[17] - x[12] + p.a*x[9] + 0.5*(x[7] - x[14])*p.T_f
        dz_SRF = x[17] - x[12] + p.a*x[9] - 0.5*(x[7] - x[14])*p.T_f
        dz_SLR = x[22] - x[12] - p.b*x[9] + 0.5*(x[7] - x[19])*p.T_r
        dz_SRR = x[22] - x[12] - p.b*x[9] - 0.5*(x[7] - x[19])*p.T_r

        return dz_SLF, dz_SRF, dz_SLR, dz_SRR

    def _compute_camber_angles(self, x: np.ndarray, z_SLF: float, z_SRF: float,
                               z_SLR: float, z_SRR: float) -> Tuple[float, float, float, float]:
        """Compute camber angles for each tire."""
        p = self.params

        gamma_LF = x[6] + p.D_f*z_SLF + p.E_f*(z_SLF)**2
        gamma_RF = x[6] - p.D_f*z_SRF - p.E_f*(z_SRF)**2
        gamma_LR = x[6] + p.D_r*z_SLR + p.E_r*(z_SLR)**2
        gamma_RR = x[6] - p.D_r*z_SRR - p.E_r*(z_SRR)**2

        return gamma_LF, gamma_RF, gamma_LR, gamma_RR

    def _compute_tire_forces(self, s_lf: float, s_rf: float, s_lr: float, s_rr: float,
                            alpha_LF: float, alpha_RF: float, alpha_LR: float, alpha_RR: float,
                            gamma_LF: float, gamma_RF: float, gamma_LR: float, gamma_RR: float,
                            F_z_LF: float, F_z_RF: float, F_z_LR: float, F_z_RR: float) -> dict:
        """
        Compute tire forces using Pacejka Magic Formula.
        Includes pure slip and combined slip calculations.
        """
        # Pure slip forces
        F0_x_LF = self._tire_longitudinal_force(s_lf, gamma_LF, F_z_LF)
        F0_x_RF = self._tire_longitudinal_force(s_rf, gamma_RF, F_z_RF)
        F0_x_LR = self._tire_longitudinal_force(s_lr, gamma_LR, F_z_LR)
        F0_x_RR = self._tire_longitudinal_force(s_rr, gamma_RR, F_z_RR)

        F0_y_LF, mu_y_LF = self._tire_lateral_force(alpha_LF, gamma_LF, F_z_LF)
        F0_y_RF, mu_y_RF = self._tire_lateral_force(alpha_RF, gamma_RF, F_z_RF)
        F0_y_LR, mu_y_LR = self._tire_lateral_force(alpha_LR, gamma_LR, F_z_LR)
        F0_y_RR, mu_y_RR = self._tire_lateral_force(alpha_RR, gamma_RR, F_z_RR)

        # Combined slip forces
        F_x_LF = self._tire_longitudinal_combined(s_lf, alpha_LF, F0_x_LF)
        F_x_RF = self._tire_longitudinal_combined(s_rf, alpha_RF, F0_x_RF)
        F_x_LR = self._tire_longitudinal_combined(s_lr, alpha_LR, F0_x_LR)
        F_x_RR = self._tire_longitudinal_combined(s_rr, alpha_RR, F0_x_RR)

        F_y_LF = self._tire_lateral_combined(s_lf, alpha_LF, gamma_LF, mu_y_LF, F_z_LF, F0_y_LF)
        F_y_RF = self._tire_lateral_combined(s_rf, alpha_RF, gamma_RF, mu_y_RF, F_z_RF, F0_y_RF)
        F_y_LR = self._tire_lateral_combined(s_lr, alpha_LR, gamma_LR, mu_y_LR, F_z_LR, F0_y_LR)
        F_y_RR = self._tire_lateral_combined(s_rr, alpha_RR, gamma_RR, mu_y_RR, F_z_RR, F0_y_RR)

        return {
            'longitudinal': (F_x_LF, F_x_RF, F_x_LR, F_x_RR),
            'lateral': (F_y_LF, F_y_RF, F_y_LR, F_y_RR)
        }

    def _tire_longitudinal_force(self, kappa: float, gamma: float, F_z: float) -> float:
        """Pacejka Magic Formula for longitudinal tire force (pure slip)."""
        p = self.params.tire

        S_hx = p.p_hx1
        S_vx = F_z * p.p_vx1
        kappa_x = kappa + S_hx
        mu_x = p.p_dx1 * (1 - p.p_dx3 * gamma**2)

        C_x = p.p_cx1
        D_x = mu_x * F_z
        E_x = p.p_ex1
        K_x = F_z * p.p_kx1
        B_x = K_x / (C_x * D_x) if (C_x * D_x) != 0 else 0

        # Magic formula
        return D_x * math.sin(C_x * math.atan(B_x * kappa_x - E_x * (B_x * kappa_x - math.atan(B_x * kappa_x)))) + S_vx

    def _tire_lateral_force(self, alpha: float, gamma: float, F_z: float) -> Tuple[float, float]:
        """Pacejka Magic Formula for lateral tire force (pure slip)."""
        p = self.params.tire

        def sign(x):
            return 1 if x > 0 else (-1 if x < 0 else 0)

        S_hy = sign(gamma) * (p.p_hy1 + p.p_hy3 * abs(gamma))
        S_vy = sign(gamma) * F_z * (p.p_vy1 + p.p_vy3 * abs(gamma))
        alpha_y = alpha + S_hy
        mu_y = p.p_dy1 * (1 - p.p_dy3 * gamma**2)

        C_y = p.p_cy1
        D_y = mu_y * F_z
        E_y = p.p_ey1
        K_y = F_z * p.p_ky1
        B_y = K_y / (C_y * D_y) if (C_y * D_y) != 0 else 0

        # Magic formula
        F_y = D_y * math.sin(C_y * math.atan(B_y * alpha_y - E_y * (B_y * alpha_y - math.atan(B_y * alpha_y)))) + S_vy

        return F_y, mu_y

    def _tire_longitudinal_combined(self, kappa: float, alpha: float, F0_x: float) -> float:
        """Longitudinal force with combined slip."""
        p = self.params.tire

        S_hxalpha = p.r_hx1
        alpha_s = alpha + S_hxalpha
        B_xalpha = p.r_bx1 * math.cos(math.atan(p.r_bx2 * kappa))
        C_xalpha = p.r_cx1
        E_xalpha = p.r_ex1

        denominator = math.cos(C_xalpha * math.atan(
            B_xalpha * S_hxalpha - E_xalpha * (B_xalpha * S_hxalpha - math.atan(B_xalpha * S_hxalpha))))
        safe_denominator = max(denominator, 1e-3)
        D_xalpha = F0_x / safe_denominator

        return D_xalpha * math.cos(
            C_xalpha * math.atan(B_xalpha * alpha_s - E_xalpha * (B_xalpha * alpha_s - math.atan(B_xalpha * alpha_s))))

    def _tire_lateral_combined(self, kappa: float, alpha: float, gamma: float,
                               mu_y: float, F_z: float, F0_y: float) -> float:
        """Lateral force with combined slip."""
        p = self.params.tire

        S_hykappa = p.r_hy1
        kappa_s = kappa + S_hykappa
        B_ykappa = p.r_by1 * math.cos(math.atan(p.r_by2 * (alpha - p.r_by3)))
        C_ykappa = p.r_cy1
        E_ykappa = p.r_ey1

        denominator = math.cos(C_ykappa * math.atan(
            B_ykappa * S_hykappa - E_ykappa * (B_ykappa * S_hykappa - math.atan(B_ykappa * S_hykappa))))
        safe_denominator = max(denominator, 1e-3)
        D_ykappa = F0_y / safe_denominator

        D_vykappa = mu_y * F_z * (p.r_vy1 + p.r_vy3 * gamma) * math.cos(math.atan(p.r_vy4 * alpha))
        S_vykappa = D_vykappa * math.sin(p.r_vy5 * math.atan(p.r_vy6 * kappa))

        return D_ykappa * math.cos(C_ykappa * math.atan(
            B_ykappa * kappa_s - E_ykappa * (B_ykappa * kappa_s - math.atan(B_ykappa * kappa_s)))) + S_vykappa

    def _compute_suspension_forces(self, x: np.ndarray, z_SLF: float, z_SRF: float,
                                   z_SLR: float, z_SRR: float,
                                   dz_SLF: float, dz_SRF: float, dz_SLR: float, dz_SRR: float
                                   ) -> Tuple[float, float, float, float, float, float]:
        """Compute suspension and compliant joint forces."""
        p = self.params

        # Compliant joint deflections
        delta_z_f = p.h_s - p.R_w + x[16] - x[11]
        delta_z_r = p.h_s - p.R_w + x[21] - x[11]
        delta_phi_f = x[6] - x[13]
        delta_phi_r = x[6] - x[18]
        dot_delta_phi_f = x[7] - x[14]
        dot_delta_phi_r = x[7] - x[19]
        dot_delta_z_f = x[17] - x[12]
        dot_delta_z_r = x[22] - x[12]
        dot_delta_y_f = x[10] + p.a*x[5] - x[15]
        dot_delta_y_r = x[10] - p.b*x[5] - x[20]

        delta_f = delta_z_f*math.sin(x[6]) - x[27]*math.cos(x[6]) - (p.h_raf - p.R_w)*math.sin(delta_phi_f)
        delta_r = delta_z_r*math.sin(x[6]) - x[28]*math.cos(x[6]) - (p.h_rar - p.R_w)*math.sin(delta_phi_r)

        dot_delta_f = (delta_z_f*math.cos(x[6]) + x[27]*math.sin(x[6]))*x[7] + \
                      dot_delta_z_f*math.sin(x[6]) - dot_delta_y_f*math.cos(x[6]) - \
                      (p.h_raf - p.R_w)*math.cos(delta_phi_f)*dot_delta_phi_f
        dot_delta_r = (delta_z_r*math.cos(x[6]) + x[28]*math.sin(x[6]))*x[7] + \
                      dot_delta_z_r*math.sin(x[6]) - dot_delta_y_r*math.cos(x[6]) - \
                      (p.h_rar - p.R_w)*math.cos(delta_phi_r)*dot_delta_phi_r

        # Compliant joint forces
        F_RAF = delta_f * p.K_ras + dot_delta_f * p.K_rad
        F_RAR = delta_r * p.K_ras + dot_delta_r * p.K_rad

        # Suspension forces
        F_SLF = p.m_s*self.GRAVITY*p.b/(2*(p.a+p.b)) - z_SLF*p.K_sf - dz_SLF*p.K_sdf + (x[6] - x[13])*p.K_tsf/p.T_f
        F_SRF = p.m_s*self.GRAVITY*p.b/(2*(p.a+p.b)) - z_SRF*p.K_sf - dz_SRF*p.K_sdf - (x[6] - x[13])*p.K_tsf/p.T_f
        F_SLR = p.m_s*self.GRAVITY*p.a/(2*(p.a+p.b)) - z_SLR*p.K_sr - dz_SLR*p.K_sdr + (x[6] - x[18])*p.K_tsr/p.T_r
        F_SRR = p.m_s*self.GRAVITY*p.a/(2*(p.a+p.b)) - z_SRR*p.K_sr - dz_SRR*p.K_sdr - (x[6] - x[18])*p.K_tsr/p.T_r

        return F_SLF, F_SRF, F_SLR, F_SRR, F_RAF, F_RAR

    def _aggregate_forces(self, x: np.ndarray,
                         F_x_LF: float, F_x_RF: float, F_x_LR: float, F_x_RR: float,
                         F_y_LF: float, F_y_RF: float, F_y_LR: float, F_y_RR: float,
                         F_SLF: float, F_SRF: float, F_SLR: float, F_SRR: float,
                         F_RAF: float, F_RAR: float,
                         F_z_LF: float, F_z_RF: float, F_z_LR: float, F_z_RR: float) -> dict:
        """Aggregate forces for equations of motion."""
        p = self.params

        # Sprung mass forces
        sumX = F_x_LR + F_x_RR + (F_x_LF + F_x_RF)*math.cos(x[2]) - (F_y_LF + F_y_RF)*math.sin(x[2])

        sumN = (F_y_LF + F_y_RF)*p.a*math.cos(x[2]) + (F_x_LF + F_x_RF)*p.a*math.sin(x[2]) + \
               (F_y_RF - F_y_LF)*0.5*p.T_f*math.sin(x[2]) + (F_x_LF - F_x_RF)*0.5*p.T_f*math.cos(x[2]) + \
               (F_x_LR - F_x_RR)*0.5*p.T_r - (F_y_LR + F_y_RR)*p.b

        sumY_s = (F_RAF + F_RAR)*math.cos(x[6]) + (F_SLF + F_SLR + F_SRF + F_SRR)*math.sin(x[6])

        sumL = 0.5*F_SLF*p.T_f + 0.5*F_SLR*p.T_r - 0.5*F_SRF*p.T_f - 0.5*F_SRR*p.T_r - \
               F_RAF/math.cos(x[6])*(p.h_s - x[11] - p.R_w + x[16] - (p.h_raf - p.R_w)*math.cos(x[13])) - \
               F_RAR/math.cos(x[6])*(p.h_s - x[11] - p.R_w + x[21] - (p.h_rar - p.R_w)*math.cos(x[18]))

        sumZ_s = (F_SLF + F_SLR + F_SRF + F_SRR)*math.cos(x[6]) - (F_RAF + F_RAR)*math.sin(x[6])

        sumM_s = p.a*(F_SLF + F_SRF) - p.b*(F_SLR + F_SRR) + \
                 ((F_x_LF + F_x_RF)*math.cos(x[2]) - (F_y_LF + F_y_RF)*math.sin(x[2]) + F_x_LR + F_x_RR)*(p.h_s - x[11])

        # Unsprung mass forces
        sumL_uf = 0.5*F_SRF*p.T_f - 0.5*F_SLF*p.T_f - F_RAF*(p.h_raf - p.R_w) + \
                  F_z_LF*(p.R_w*math.sin(x[13]) + 0.5*p.T_f*math.cos(x[13]) - p.K_lt*F_y_LF) - \
                  F_z_RF*(-p.R_w*math.sin(x[13]) + 0.5*p.T_f*math.cos(x[13]) + p.K_lt*F_y_RF) - \
                  ((F_y_LF + F_y_RF)*math.cos(x[2]) + (F_x_LF + F_x_RF)*math.sin(x[2]))*(p.R_w - x[16])

        sumL_ur = 0.5*F_SRR*p.T_r - 0.5*F_SLR*p.T_r - F_RAR*(p.h_rar - p.R_w) + \
                  F_z_LR*(p.R_w*math.sin(x[18]) + 0.5*p.T_r*math.cos(x[18]) - p.K_lt*F_y_LR) - \
                  F_z_RR*(-p.R_w*math.sin(x[18]) + 0.5*p.T_r*math.cos(x[18]) + p.K_lt*F_y_RR) - \
                  (F_y_LR + F_y_RR)*(p.R_w - x[21])

        sumZ_uf = F_z_LF + F_z_RF + F_RAF*math.sin(x[6]) - (F_SLF + F_SRF)*math.cos(x[6])
        sumZ_ur = F_z_LR + F_z_RR + F_RAR*math.sin(x[6]) - (F_SLR + F_SRR)*math.cos(x[6])

        sumY_uf = (F_y_LF + F_y_RF)*math.cos(x[2]) + (F_x_LF + F_x_RF)*math.sin(x[2]) - \
                  F_RAF*math.cos(x[6]) - (F_SLF + F_SRF)*math.sin(x[6])
        sumY_ur = (F_y_LR + F_y_RR) - F_RAR*math.cos(x[6]) - (F_SLR + F_SRR)*math.sin(x[6])

        return {
            'sumX': sumX, 'sumN': sumN, 'sumY_s': sumY_s, 'sumL': sumL, 'sumZ_s': sumZ_s, 'sumM_s': sumM_s,
            'sumL_uf': sumL_uf, 'sumL_ur': sumL_ur, 'sumZ_uf': sumZ_uf, 'sumZ_ur': sumZ_ur,
            'sumY_uf': sumY_uf, 'sumY_ur': sumY_ur
        }

    def _compute_state_derivatives(self, x: np.ndarray, u: List[float], beta: float,
                                   vel: float, forces: dict,
                                   F_x_LF: float, F_x_RF: float, F_x_LR: float, F_x_RR: float) -> List[float]:
        """Compute state derivatives from aggregated forces."""
        p = self.params
        f = []

        # Check if we need kinematic model (low velocity)
        if abs(x[3]) < self.LOW_VELOCITY_THRESHOLD:
            # Kinematic model
            lwb = p.a + p.b
            x_ks = [x[0], x[1], x[2], x[3], x[4]]
            f_ks = self._kinematic_model(x_ks, u)
            f.extend(f_ks)

            # Yaw acceleration for kinematic model
            d_beta = (p.b * u[0]) / (lwb * math.cos(x[2])**2 * (1 + (math.tan(x[2])**2 * p.b / lwb)**2))
            dd_psi = 1 / lwb * (u[1] * math.cos(x[6]) * math.tan(x[2]) -
                                x[3] * math.sin(x[6]) * d_beta * math.tan(x[2]) +
                                x[3] * math.cos(x[6]) * u[0] / math.cos(x[2])**2)
            f.append(dd_psi)
        else:
            # Dynamic model
            f.append(math.cos(beta + x[4]) * vel)
            f.append(math.sin(beta + x[4]) * vel)
            f.append(u[0])
            f.append(1/p.m * forces['sumX'] + x[5]*x[10])
            f.append(x[5])
            f.append(1/(p.I_z - (p.I_xz_s)**2/p.I_Phi_s) * (forces['sumN'] + p.I_xz_s/p.I_Phi_s*forces['sumL']))

        # Sprung mass dynamics
        f.append(x[7])
        f.append(1/(p.I_Phi_s - (p.I_xz_s)**2/p.I_z) * (p.I_xz_s/p.I_z*forces['sumN'] + forces['sumL']))
        f.append(x[9])
        f.append(1/p.I_y_s * forces['sumM_s'])
        f.append(1/p.m_s * forces['sumY_s'] - x[5]*x[3])
        f.append(x[12])
        f.append(self.GRAVITY - 1/p.m_s * forces['sumZ_s'])

        # Unsprung mass dynamics (front)
        f.append(x[14])
        f.append(1/p.I_uf * forces['sumL_uf'])
        f.append(1/p.m_uf * forces['sumY_uf'] - x[5]*x[3])
        f.append(x[17])
        f.append(self.GRAVITY - 1/p.m_uf * forces['sumZ_uf'])

        # Unsprung mass dynamics (rear)
        f.append(x[19])
        f.append(1/p.I_ur * forces['sumL_ur'])
        f.append(1/p.m_ur * forces['sumY_ur'] - x[5]*x[3])
        f.append(x[22])
        f.append(self.GRAVITY - 1/p.m_ur * forces['sumZ_ur'])

        T_LF, T_RF, T_LR, T_RR = self._compute_wheel_torques_from_accel(u[1])

        f.append(1 / p.I_y_w * (-p.R_w * F_x_LF + T_LF))
        f.append(1 / p.I_y_w * (-p.R_w * F_x_RF + T_RF))
        f.append(1 / p.I_y_w * (-p.R_w * F_x_LR + T_LR))
        f.append(1 / p.I_y_w * (-p.R_w * F_x_RR + T_RR))

        # Compliant joint deflections
        dot_delta_y_f = x[10] + p.a*x[5] - x[15]
        dot_delta_y_r = x[10] - p.b*x[5] - x[20]
        f.append(dot_delta_y_f)
        f.append(dot_delta_y_r)

        return f

    def _kinematic_model(self, x_ks: List[float], u: List[float]) -> List[float]:
        """Kinematic single-track model for low velocities."""
        p = self.params
        lwb = p.a + p.b

        # Kinematic slip angle
        beta = math.atan2(math.tan(x_ks[2]) * p.b, lwb)

        f = [
            x_ks[3] * math.cos(beta + x_ks[4]),
            x_ks[3] * math.sin(beta + x_ks[4]),
            u[0],
            u[1],
            x_ks[3] * math.cos(beta) * math.tan(x_ks[2]) / lwb
        ]

        return f

    def _apply_steering_constraints(self, steering_angle: float, steering_velocity: float) -> float:
        """Apply steering constraints."""
        p = self.params.steering

        if (steering_angle <= p.min and steering_velocity <= 0) or \
           (steering_angle >= p.max and steering_velocity >= 0):
            return 0.0
        elif steering_velocity <= p.v_min:
            return p.v_min
        elif steering_velocity >= p.v_max:
            return p.v_max
        return steering_velocity

    def _apply_acceleration_constraints(self, velocity: float, acceleration: float) -> float:
        """Apply acceleration constraints."""
        p = self.params.longitudinal

        # Positive acceleration limit
        if velocity > p.v_switch:
            pos_limit = p.a_max * p.v_switch / velocity
        else:
            pos_limit = p.a_max

        # Apply limits
        if (velocity <= p.v_min and acceleration <= 0) or \
           (velocity >= p.v_max and acceleration >= 0):
            return 0.0
        elif acceleration <= -p.a_max:
            return -p.a_max
        elif acceleration >= pos_limit:
            return pos_limit
        return acceleration

    def _enforce_constraints(self):
        """Enforce state constraints (e.g., no negative wheel speeds)."""
        # Prevent negative wheel spin
        for i in range(23, 27):
            if self.state[i] < 0.0:
                self.state[i] = 0.0

    def set_control(self, steering_velocity: float, acceleration: float):
        """
        Set control inputs.

        Args:
            steering_velocity: Steering angle velocity [rad/s]
            acceleration: Longitudinal acceleration [m/s^2]
        """
        with self._lock:
            self.control = np.array([steering_velocity, acceleration])

    def reset(self, initial_state: List[float] = None):
        """
        Reset vehicle to initial state.

        Args:
            initial_state: Initial state [x, y, delta, vx, yaw, yaw_rate, beta]
                          If None, resets to origin with zero velocity.
        """
        with self._lock:
            if initial_state is None:
                initial_state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

            self.state = np.array(self._initialize_state(initial_state), dtype=float)
            self.control = np.array([0.0, 0.0], dtype=float)
            self._sim_time = 0.0

        logger.info(f"Vehicle reset to position ({initial_state[0]:.1f}, {initial_state[1]:.1f})")

    def get_state(self) -> np.ndarray:
        """Get current full state vector (29 elements)."""
        with self._lock:
            return self.state.copy()

    def get_state_with_time(self) -> Tuple[np.ndarray, float]:
        """Get current full state vector and fixed-step simulation time."""
        with self._lock:
            return self.state.copy(), float(self._sim_time)

    def get_sim_time(self) -> float:
        """Get fixed-step simulation time in seconds."""
        with self._lock:
            return float(self._sim_time)

    def get_body_accelerations(self) -> np.ndarray:
        """
        Get body-frame specific force [ax, ay, az] in m/s^2, as an IMU would measure.

        Derived from the last dynamics evaluation — no numerical differentiation.
        Reads [0, 0, +9.81] when stationary (gravity along +z body axis).
        """
        with self._lock:
            return self._body_accelerations.copy()

    def get_position(self) -> Tuple[float, float]:
        """Get current position (x, y)."""
        with self._lock:
            return (self.state[0], self.state[1])

    def get_heading(self) -> float:
        """Get current yaw angle [rad]."""
        with self._lock:
            return self.state[4]

    def get_velocity(self) -> float:
        """Get current velocity magnitude [m/s]."""
        with self._lock:
            return math.sqrt(self.state[3]**2 + self.state[10]**2)

    def get_steering_angle(self) -> float:
        """Get current steering angle [rad]."""
        with self._lock:
            return self.state[2]
        
    
    def _compute_wheel_torques_from_accel(self, acceleration: float) -> np.ndarray:
        """
        Convert requested longitudinal acceleration into commanded wheel torques
        [FL, FR, RL, RR].

        Positive acceleration uses engine/motor torque split T_se.
        Negative acceleration uses brake torque split T_sb.
        """
        p = self.params

        effective_mass = p.m + (4.0 * p.I_y_w) / (p.R_w ** 2)
        total_torque = effective_mass * p.R_w * acceleration

        if acceleration > 0.0:
            front_total = p.T_se * total_torque
            rear_total = (1.0 - p.T_se) * total_torque
        else:
            front_total = p.T_sb * total_torque
            rear_total = (1.0 - p.T_sb) * total_torque

        return np.array([
            0.5 * front_total,  # FL
            0.5 * front_total,  # FR
            0.5 * rear_total,   # RL
            0.5 * rear_total,   # RR
        ])

    def get_motor_torques(self) -> np.ndarray:
        """
        Get commanded wheel torques [FL, FR, RL, RR] in N·m.

        Positive values are drive/motor torque.
        Negative values are braking or regenerative torque depending on model interpretation.
        """
        with self._lock:
            p = self.params
            u1 = self._apply_acceleration_constraints(self.state[3], self.control[1])
            return self._compute_wheel_torques_from_accel(u1)
