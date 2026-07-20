"""
Extended Kalman Filter for vehicle state estimation.

State Vector (9 states):
- Vx, Vy: Linear velocities (m/s)
- W: Angular velocity / yaw rate (rad/s)
- Ax, Ay: Linear accelerations (m/s2)
- SR_FL, SR_FR, SR_RL, SR_RR: Slip ratios for each wheel

Sensors:
- IMU: Provides angular velocity (W) and linear accelerations (Ax, Ay)
- GPS: Provides velocities (Vx, Vy)
- Wheel Encoders (4x): Provide wheel angular velocities -> slip ratios
- Virtual Sensor: Computes Ax, Ay via Pacejka Tire Model

Process Model: Runs at 500-1000 Hz
- Input: Motor torques (4) + steering angle
- Predicts state evolution using linear vehicle dynamics
"""

import numpy as np
import threading
import logging
from typing import Tuple, Optional, Dict

logger = logging.getLogger(__name__)

WHEELS = ('FL', 'FR', 'RL', 'RR')


class StateVector:
    """State vector indices."""
    Vx = 0      # Longitudinal velocity (m/s)
    Vy = 1      # Lateral velocity (m/s)
    W = 2       # Yaw rate (rad/s)
    Ax = 3      # Longitudinal acceleration (m/s2)
    Ay = 4      # Lateral acceleration (m/s2)
    SR_FL = 5   # Slip ratio front left
    SR_FR = 6   # Slip ratio front right
    SR_RL = 7   # Slip ratio rear left
    SR_RR = 8   # Slip ratio rear right
    SR = {'FL': 5, 'FR': 6, 'RL': 7, 'RR': 8}  # Wheel -> slip-ratio state index


class ExtendedKalmanFilter:
    """
    Extended Kalman Filter for vehicle state estimation.
    """

    def __init__(self, vehicle_params: Optional[Dict] = None):
        """
        Initialize Extended Kalman Filter.

        Args:
            dt: Time step for process model (s). Default: 0.005s (200 Hz)
            vehicle_params: Vehicle parameters (mass, inertia, wheel radius, etc.)
                            Requires 'C_sigma' for longitudinal stiffness and 
                            'C_alpha' for cornering stiffness (linear model).
        """
        self.current_time: Optional[float] = None
        self.vehicle_params = vehicle_params or {}

        # State dimension
        self.n_states = 9

        # State vector and covariance
        self._lock = threading.Lock()
        self.x = np.zeros(self.n_states)  # State estimate
        self.P = np.eye(self.n_states) * 1.0  # State covariance

        # Initialize with reasonable values
        self.x[StateVector.Vx] = 5.0
        self.x[StateVector.Vy] = 0.0
        self.x[StateVector.W] = 0.0
        self.x[StateVector.Ax] = 0.0
        self.x[StateVector.Ay] = 0.0
        self.x[StateVector.SR_FL] = 0.0
        self.x[StateVector.SR_FR] = 0.0
        self.x[StateVector.SR_RL] = 0.0
        self.x[StateVector.SR_RR] = 0.0

        # Initialize covariance with finite uncertainty so early measurements
        # can correct the nominal starting state.
        self.P[StateVector.Vx, StateVector.Vx] = 0.25
        self.P[StateVector.Vy, StateVector.Vy] = 0.25
        self.P[StateVector.W, StateVector.W] = 0.01
        self.P[StateVector.Ax, StateVector.Ax] = 0.2**2
        self.P[StateVector.Ay, StateVector.Ay] = 0.2**2
        for i in range(StateVector.SR_FL, StateVector.SR_RR + 1):
            self.P[i, i] = 0.01

        # Process noise covariance Q
        self.Q = self._initialize_process_noise()

        # Measurement noise covariances (one for each sensor type)
        self.R_imu_accel = self._initialize_imu_accel_noise()
        self.R_imu_gyro = self._initialize_imu_gyro_noise()
        self.R_gps = self._initialize_gps_noise()
        self.R_wheel_encoder = self._initialize_wheel_encoder_noise()
        self.virtual_accel_noise_scale = 10.0
        self.reported_vx_sigma_floor = 0.075
        self.reported_vx_sigma_yaw_gain = 0.08
        self.reported_vy_sigma_floor = 0.018
        self.reported_wz_sigma_floor = 0.015

        # Control inputs (updated externally)
        self.motor_torques = np.zeros(4)  # [FL, FR, RL, RR]
        self.steering_angle = 0.0

        # Statistics
        self.prediction_count = 0
        self.update_count = {
            'imu_accel': 0,
            'imu_gyro': 0,
            'gps': 0,
            'wheel_encoder': 0
        }

        self._log = []

    def _stabilize_covariance(self):
        """Keep covariance finite and symmetric after aggressive nonlinear updates."""
        max_var = np.array([25.0, 25.0, 10.0, 100.0, 100.0, 4.0, 4.0, 4.0, 4.0])
        min_var = 1e-12

        self.P = np.nan_to_num(self.P, nan=0.0, posinf=0.0, neginf=0.0)
        self.P = 0.5 * (self.P + self.P.T)

        diag = np.clip(np.diag(self.P), min_var, max_var)
        self.P[np.diag_indices(self.n_states)] = diag

        corr_limit = np.sqrt(np.outer(diag, diag))
        self.P = np.clip(self.P, -corr_limit, corr_limit)
        self.P[np.diag_indices(self.n_states)] = diag

    def _initialize_process_noise(self) -> np.ndarray:
        Q = np.diag([
            5e-5,    # Vx
            5e-5,    # Vy
            8e-2,    # W
            1e2,      # Ax
            1e2,      # Ay
            1e0,        # SR_FL
            1e0,        # SR_FR
            1e0,        # SR_RL
            1e0,        # SR_RR
        ])
        return Q

    def _initialize_imu_accel_noise(self) -> np.ndarray:
        return np.diag([0.2**2, 0.2**2])

    def _initialize_imu_gyro_noise(self) -> np.ndarray:
        return np.array([[0.012**2]])

    def _initialize_gps_noise(self) -> np.ndarray:
        return np.diag([0.05**2, 0.18**2])

    def _initialize_wheel_encoder_noise(self) -> np.ndarray:
        return np.array([[0.15**2]])

    # ========================================================================
    # Control Input
    # ========================================================================

    def set_control_input(
        self,
        motor_torques: np.ndarray,
        steering_angle: float,
        t: Optional[float] = None,
    ):
        self.predict(t)

        with self._lock:
            self.motor_torques = motor_torques.copy()
            self.steering_angle = steering_angle

    # ========================================================================
    # Wheel Kinematics & EKF Primitives
    # ========================================================================

    def _wheel_vwx(self, vx: float, vy: float, r: float, delta: float, wheel: str) -> float:
        """
        Longitudinal velocity at wheel contact point in wheel frame.
        Matches the provided standard image equations:
        FL: (vx - r*E/2)*cos(delta) + (vy + r*lf)*sin(delta)
        FR: (vx + r*E/2)*cos(delta) + (vy + r*lf)*sin(delta)
        RL: (vx - r*E/2)
        RR: (vx + r*E/2)
        """
        E = self.vehicle_params.get('track_width')
        lf = self.vehicle_params.get('lf')
        cos_d, sin_d = np.cos(delta), np.sin(delta)
        
        if wheel == 'FL':
            return (vx - r * E / 2) * cos_d + (vy + r * lf) * sin_d
        elif wheel == 'FR':
            return (vx + r * E / 2) * cos_d + (vy + r * lf) * sin_d
        elif wheel == 'RL':
            return vx - r * E / 2
        else:  # RR
            return vx + r * E / 2

    def _all_wheel_vwx(self, vx: float, vy: float, r: float, delta: float) -> Dict[str, float]:
        return {w: self._wheel_vwx(vx, vy, r, delta, w) for w in WHEELS}

    def _dvwx_dstate(self, delta: float, wheel: str) -> Tuple[float, float, float]:
        """
        Partial derivatives of wheel contact-point velocity w.r.t. (vx, vy, r).
        """
        E = self.vehicle_params.get('track_width')
        lf = self.vehicle_params.get('lf')
        cos_d, sin_d = np.cos(delta), np.sin(delta)
        
        if wheel == 'FL':
            return cos_d, sin_d, -(E / 2) * cos_d + lf * sin_d
        elif wheel == 'FR':
            return cos_d, sin_d, (E / 2) * cos_d + lf * sin_d
        elif wheel == 'RL':
            return 1.0, 0.0, -E / 2
        else:  # RR
            return 1.0, 0.0, E / 2

    def _ekf_update_step(self, H: np.ndarray, R_noise: np.ndarray, innovation: np.ndarray):
        S = H @ self.P @ H.T + R_noise
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        I_KH = np.eye(self.n_states) - K @ H
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            self.P = I_KH @ self.P @ I_KH.T + K @ R_noise @ K.T
        self._stabilize_covariance()

    # ========================================================================
    # Prediction Step (Process Model)
    # ========================================================================

    def predict(self, t: Optional[float] = None):
        with self._lock:
            target_time = float(t)

            if self.current_time is None:
                self.current_time = target_time
                return

            step_dt = target_time - self.current_time
            if step_dt <= 0.0:
                return

            x = self.x.copy()
            x_next = self._process_model(x, step_dt)
            F = self._compute_process_jacobian(x, step_dt)

            self.x = x_next
            q_scale = step_dt
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                self.P = F @ self.P @ F.T + self.Q * q_scale
            self._stabilize_covariance()
            self.current_time = target_time

            self.prediction_count += 1
            _log_torques = self.motor_torques.tolist()
            _log_steering = float(self.steering_angle)
            _log_time = self.current_time
            _log_dt = step_dt

        self.update_virtual_acceleration()

        self._log.append({
            't': _log_time,
            'type': 'predict',
            'dt': _log_dt,
            'motor_torques': _log_torques,
            'steering_angle': _log_steering,
        })

    def _process_model(self, x: np.ndarray, dt: float) -> np.ndarray:
        """
        Process model using linear tire physics (C_alpha) for prediction.
        """
        x_next = x.copy()

        Vx = x[StateVector.Vx]
        Vy = x[StateVector.Vy]
        W = x[StateVector.W]
        Ax = x[StateVector.Ax]
        Ay = x[StateVector.Ay]
        SR_FL = x[StateVector.SR_FL]
        SR_FR = x[StateVector.SR_FR]
        SR_RL = x[StateVector.SR_RL]
        SR_RR = x[StateVector.SR_RR]

        delta = self.steering_angle

        # Velocity evolution
        x_next[StateVector.Vx] = Vx + (Ax + W * Vy) * dt
        x_next[StateVector.Vy] = Vy + (Ay - W * Vx) * dt

        # Linear Tire Forces
        slip_angles = self._compute_slip_angles(Vx, Vy, W, delta)
        slip_ratios = {'FL': SR_FL, 'FR': SR_FR, 'RL': SR_RL, 'RR': SR_RR}
        
        Fx = self._compute_longitudinal_forces(slip_ratios)
        Fy = self._compute_linear_lateral_forces(slip_angles)
        Fx, Fy = self._clamp_tire_forces(Fx, Fy)

        # # Yaw dynamics
        W_dot = self._compute_yaw_acceleration(Fx, Fy, delta)
        x_next[StateVector.W] = W + W_dot * dt

        # # Slip ratio dynamics (Exact model)
        sr_dot = self._compute_slip_ratio_dynamics(
            Vx, Vy, W, Ax, slip_ratios, self.motor_torques, delta, dt
        )

        x_next[StateVector.SR_FL] = SR_FL + sr_dot['FL'] * dt
        x_next[StateVector.SR_FR] = SR_FR + sr_dot['FR'] * dt
        x_next[StateVector.SR_RL] = SR_RL + sr_dot['RL'] * dt
        x_next[StateVector.SR_RR] = SR_RR + sr_dot['RR'] * dt

        return x_next

    def _compute_process_jacobian(self, x: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute Jacobian of process model: F = d(f)/dx
        """
        vx, vy, r = x[0], x[1], x[2]
        ax = x[3]
        sr_FL, sr_FR, sr_RL, sr_RR = x[5], x[6], x[7], x[8]

        delta = self.steering_angle
        F = np.eye(self.n_states, self.n_states)

        # Row 0: dVx_{k+1}/dx
        F[StateVector.Vx, StateVector.Vx] = 1
        F[StateVector.Vx, StateVector.Vy] = dt * r
        F[StateVector.Vx, StateVector.W] = dt * vy
        F[StateVector.Vx, StateVector.Ax] = dt

        # Row 1: dVy_{k+1}/dx
        F[StateVector.Vy, StateVector.Vx] = -dt * r
        F[StateVector.Vy, StateVector.Vy] = 1
        F[StateVector.Vy, StateVector.W] = -dt * vx
        F[StateVector.Vy, StateVector.Ay] = dt

        # Row 2: dW_{k+1}/dx
        dr_dvx, dr_dvy, dr_dr = self._compute_yaw_rate_derivatives(vx, vy, r, delta, dt)
        dr_dsr = self._compute_yaw_rate_derivatives_wrt_slip_ratios(delta, dt)

        F[StateVector.W, StateVector.Vx] = dr_dvx
        F[StateVector.W, StateVector.Vy] = dr_dvy
        F[StateVector.W, StateVector.W] = 1 + dr_dr
        F[StateVector.W, StateVector.SR_FL] = dr_dsr['FL']
        F[StateVector.W, StateVector.SR_FR] = dr_dsr['FR']
        F[StateVector.W, StateVector.SR_RL] = dr_dsr['RL']
        F[StateVector.W, StateVector.SR_RR] = dr_dsr['RR']

        # Row 3 & 4: Acceleration logic (assumed constant model)
        F[StateVector.Ax, StateVector.Ax] = 1
        F[StateVector.Ay, StateVector.Ay] = 1

        # # Rows 5-8: dSR_{k+1}/dx
        sr_jacobian = self._compute_slip_ratio_jacobian(
            vx, vy, r, ax, sr_FL, sr_FR, sr_RL, sr_RR, delta, dt
        )

        for wheel in WHEELS:
            row = StateVector.SR[wheel]
            F[row, StateVector.Vx]        = sr_jacobian[wheel]['dvx']
            F[row, StateVector.Vy]        = sr_jacobian[wheel]['dvy']
            F[row, StateVector.W]         = sr_jacobian[wheel]['dr']
            F[row, StateVector.Ax]        = sr_jacobian[wheel]['dax']
            F[row, StateVector.SR[wheel]] = sr_jacobian[wheel]['dsr_self']
        
        return F

    def _compute_yaw_rate_derivatives(
        self, vx: float, vy: float, r: float, delta: float, dt: float
    ) -> Tuple[float, float, float]:
        """
        Compute derivatives of yaw rate w.r.t vx, vy, and r.
        Uses linear tire model derivative (C_alpha).
        """
        Iz  = self.vehicle_params.get('Iz')
        lf  = self.vehicle_params.get('lf')
        lr  = self.vehicle_params.get('lr')
        E   = self.vehicle_params.get('track_width')
        C_alpha = self.vehicle_params.get('C_alpha')
        
        cos_d, sin_d = np.cos(delta), np.sin(delta)

        # Moment arm of each wheel's lateral force contribution to yaw
        yaw_arm = {
            'FL':  lf * cos_d + E/2 * sin_d,
            'FR':  lf * cos_d - E/2 * sin_d,
            'RL': -lr,
            'RR': -lr,
        }

        # Vehicle-frame velocity at each wheel: (vwx, vwy, dvwx/dr, dvwy/dr)
        wheel_kin = {
            'FL': (vx - E/2 * r, vy + lf * r, -E/2,  lf),
            'FR': (vx + E/2 * r, vy + lf * r,  E/2,  lf),
            'RL': (vx - E/2 * r, vy - lr * r, -E/2, -lr),
            'RR': (vx + E/2 * r, vy - lr * r,  E/2, -lr),
        }

        dr_dvx = dr_dvy = dr_dr = 0.0
        for wheel in WHEELS:
            vwx_w, vwy_w, dvwx_dr_w, dvwy_dr_w = wheel_kin[wheel]
            vel_sq = vwx_w**2 + vwy_w**2
            arm    = yaw_arm[wheel]
            
            # Linear model: dFy/d_alpha is simply C_alpha
            dr_dvx += arm * C_alpha * (vwy_w) / vel_sq
            dr_dvy += arm * C_alpha * (-vwx_w) / vel_sq
            dr_dr  += arm * C_alpha * (vwy_w * dvwx_dr_w - vwx_w * dvwy_dr_w) / vel_sq

        scale = dt / Iz
        return scale * dr_dvx, scale * dr_dvy, scale * dr_dr

    def _compute_yaw_rate_derivatives_wrt_slip_ratios(self, delta: float, dt: float) -> Dict[str, float]:
        """
        Compute derivatives of yaw rate w.r.t slip ratios.
        """
        Iz      = self.vehicle_params.get('Iz')
        lf      = self.vehicle_params.get('lf')
        E       = self.vehicle_params.get('track_width')
        C_sigma = self.vehicle_params.get('C_sigma')

        cos_d, sin_d = np.cos(delta), np.sin(delta)
        coef = dt * C_sigma / Iz

        return {
            'FL': coef * (lf * sin_d - E/2 * cos_d),
            'FR': coef * (lf * sin_d + E/2 * cos_d),
            'RL': coef * (-E/2),
            'RR': coef * (E/2),
        }

    def _compute_slip_ratio_jacobian(
        self,
        vx: float, vy: float, r: float, ax: float,
        sr_FL: float, sr_FR: float, sr_RL: float, sr_RR: float,
        delta: float, dt: float
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute analytical Jacobian of slip ratio dynamics w.r.t state variables.

        Exact update:

            sr_next = sr_inf + decay * (sr - sr_inf)

        where:

            decay = exp(-a * dt)
            a = B / vwx
            B = C_sigma * R^2 / Iw + ax
            C = R * tM / Iw - ax
            sr_inf = C / B

        """
        
        R       = self.vehicle_params.get('wheel_radius')
        Iw      = self.vehicle_params.get('wheel_inertia')
        C_sigma = self.vehicle_params.get('C_sigma')

        k = C_sigma * R**2 / Iw

        sr = {'FL': sr_FL, 'FR': sr_FR, 'RL': sr_RL, 'RR': sr_RR}
        jacobian = {}

        for i, wheel in enumerate(WHEELS):
            vwx_i = self._wheel_vwx(vx, vy, r, delta, wheel)
            sr_i  = sr[wheel]
            tM_i  = self.motor_torques[i]

            B_i = k + ax
            C_i = R * tM_i / Iw - ax

            a_i = B_i / vwx_i
            sr_inf_i = C_i / B_i

            decay_i = np.exp(-a_i * dt)

            dvwx_dvx, dvwx_dvy, dvwx_dr = self._dvwx_dstate(delta, wheel)

            # sr_next = sr_inf + decay * (sr - sr_inf)
            sr_error_i = sr_i - sr_inf_i

            # d(sr_next) / d(sr)
            dsr_dsr_self = decay_i

            # d(decay) / d(vwx)
            ddecay_dvwx = decay_i * dt * B_i / (vwx_i**2)

            # d(sr_next) / d(vwx)
            dsr_dvwx = sr_error_i * ddecay_dvwx

            # sr_inf = C / B
            # B = k + ax
            # C = R * tM / Iw - ax
            dsr_inf_dax = -(B_i + C_i) / (B_i**2)

            # d(decay) / d(ax)
            ddecay_dax = -decay_i * dt / vwx_i

            # d(sr_next) / d(ax)
            dsr_dax = (
                (1.0 - decay_i) * dsr_inf_dax
                + sr_error_i * ddecay_dax
            )

            jacobian[wheel] = {
                'dvx':      dsr_dvwx * dvwx_dvx,
                'dvy':      dsr_dvwx * dvwx_dvy,
                'dr':       dsr_dvwx * dvwx_dr,
                'dax':      dsr_dax,
                'dsr_self': dsr_dsr_self,
            }

        return jacobian

    # ========================================================================
    # Process Model Components
    # ========================================================================

    def _compute_slip_angles(
        self, Vx: float, Vy: float, W: float, delta: float
    ) -> Dict[str, float]:
        """
        Compute slip angles for all 4 wheels based on standard image logic:
        alpha_11 = delta - arctan[(Vy + lf*W) / (Vx - E*W/2)]
        alpha_12 = delta - arctan[(Vy + lf*W) / (Vx + E*W/2)]
        alpha_21 = -arctan[(Vy - lr*W) / (Vx - E*W/2)]
        alpha_22 = -arctan[(Vy - lr*W) / (Vx + E*W/2)]
        """
        lf  = self.vehicle_params.get('lf')
        lr  = self.vehicle_params.get('lr')
        E   = self.vehicle_params.get('track_width')
        eps = 1e-6

        return {
            'FL': delta - np.arctan2(Vy + lf * W, Vx - E/2 * W + eps),
            'FR': delta - np.arctan2(Vy + lf * W, Vx + E/2 * W + eps),
            'RL': -np.arctan2(Vy - lr * W, Vx - E/2 * W + eps),
            'RR': -np.arctan2(Vy - lr * W, Vx + E/2 * W + eps),
        }

    def _compute_longitudinal_forces(self, slip_ratios: Dict[str, float]) -> Dict[str, float]:
        C_sigma = self.vehicle_params.get('C_sigma')
        return {w: C_sigma * slip_ratios[w] for w in WHEELS}

    def _compute_linear_lateral_forces(self, slip_angles: Dict[str, float]) -> Dict[str, float]:
        """
        Compute lateral tire forces using linear tire model (for Prediction Step).
        Fy = C_alpha * alpha
        """
        C_alpha = self.vehicle_params.get('C_alpha')
        return {w: C_alpha * slip_angles[w] for w in WHEELS}


    def _compute_pacejka_lateral_forces(self, slip_angles: Dict[str, float]) -> Dict[str, float]:
        """
        Compute lateral tire forces using Pacejka model (for Virtual Sensor Update).
        Fy = Dy * sin(Cy * arctan(By * alpha))
        """
        B = self.vehicle_params.get('pacejka_By')
        C = self.vehicle_params.get('pacejka_Cy')
        D = self.vehicle_params.get('pacejka_Dy')
        return {w: D * np.sin(C * np.arctan(B * slip_angles[w])) for w in WHEELS}

    def _compute_pacejka_longitudinal_forces(self, slip_ratios: Dict[str, float]) -> Dict[str, float]:
        """
        Compute longitudinal tire forces using Pacejka model (for Virtual Sensor Update).
        Fx = Dx * sin(Cx * arctan(Bx * sr))
        """
        Bx = self.vehicle_params.get('pacejka_Bx')
        Cx = self.vehicle_params.get('pacejka_Cx')
        Dx = self.vehicle_params.get('pacejka_Dx')
        return {w: Dx * np.sin(Cx * np.arctan(Bx * slip_ratios[w])) for w in WHEELS}

    def _compute_yaw_acceleration(self, Fx: Dict[str, float], Fy: Dict[str, float], delta: float) -> float:
        """
        Compute yaw acceleration from tire forces using track_width E.
        """
        Iz  = self.vehicle_params.get('Iz')
        lf  = self.vehicle_params.get('lf')
        lr  = self.vehicle_params.get('lr')
        E   = self.vehicle_params.get('track_width')

        Fx11, Fx12 = Fx['FL'], Fx['FR']
        Fx21, Fx22 = Fx['RL'], Fx['RR']
        Fy11, Fy12 = Fy['FL'], Fy['FR']
        Fy21, Fy22 = Fy['RL'], Fy['RR']

        cos_d, sin_d = np.cos(delta), np.sin(delta)

        front_term = lf * (Fy11 * cos_d + Fy12 * cos_d + Fx11 * sin_d + Fx12 * sin_d)
        rear_term  = -lr * (Fy21 + Fy22)
        width_term = (
            (E / 2) * (Fy11 * sin_d - Fy12 * sin_d + Fx12 * cos_d - Fx11 * cos_d)
            + (E / 2) * (Fx22 - Fx21)
        )

        return (front_term + rear_term + width_term) / Iz

    def _compute_slip_ratio_dynamics(
        self,
        Vx: float, Vy: float, W: float, Ax: float,
        slip_ratios: Dict[str, float],
        motor_torques: np.ndarray,
        delta: float,
        dt: float,
    ) -> Dict[str, float]:
        """
        Compute slip ratio dynamics for all wheels.
        sr_dot = (1 / vwx) * [ (R * tM / Iw) - (C_sigma * R^2 / Iw)*sr - ax*(sr + 1) ]

        Continuous form:

            sr_dot = b - a * sr

        Exact discrete update:

            sr_next = sr_inf + exp(-a * dt) * (sr - sr_inf)

        """
        
        R       = self.vehicle_params.get('wheel_radius')
        Iw      = self.vehicle_params.get('wheel_inertia')
        C_sigma = self.vehicle_params.get('C_sigma')

        k = C_sigma * R**2 / Iw

        sr_dot = {}

        for i, wheel in enumerate(WHEELS):
            vwx_i = self._wheel_vwx(Vx, Vy, W, delta, wheel)
            sr_i  = slip_ratios[wheel]
            tM_i  = motor_torques[i]

            B_i = k + Ax
            C_i = R * tM_i / Iw - Ax

            a_i = B_i / vwx_i

            sr_inf_i = C_i / B_i
            decay_i = np.exp(-a_i * dt)

            sr_next_i = sr_inf_i + decay_i * (sr_i - sr_inf_i)

            sr_dot[wheel] = (sr_next_i - sr_i) / dt

        return sr_dot

    # ========================================================================
    # Measurement Jacobian Helpers
    # ========================================================================

    def _compute_wheel_encoder_jacobian(self, wheel: str) -> np.ndarray:
        vx    = self.x[StateVector.Vx]
        vy    = self.x[StateVector.Vy]
        r     = self.x[StateVector.W]
        sr    = self.x[StateVector.SR[wheel]]
        R     = self.vehicle_params.get('wheel_radius')
        delta = self.steering_angle

        vwx = self._wheel_vwx(vx, vy, r, delta, wheel)
        dvwx_dvx, dvwx_dvy, dvwx_dr = self._dvwx_dstate(delta, wheel)

        H = np.zeros((1, self.n_states))
        H[0, StateVector.Vx]        = (sr + 1) / R * dvwx_dvx
        H[0, StateVector.Vy]        = (sr + 1) / R * dvwx_dvy
        H[0, StateVector.W]         = (sr + 1) / R * dvwx_dr
        H[0, StateVector.SR[wheel]] = vwx / R

        return H

    # ========================================================================
    # Update Steps (Measurement Models)
    # ========================================================================

    def update_virtual_acceleration(self, R_virtual: Optional[np.ndarray] = None):
        """
        Virtual sensor update for Ax and Ay using the full Pacejka tire model.
        """
        with self._lock:
            Vx = self.x[StateVector.Vx]
            Vy = self.x[StateVector.Vy]
            W = self.x[StateVector.W]
            delta = self.steering_angle

            slip_ratios = {
                'FL': self.x[StateVector.SR_FL],
                'FR': self.x[StateVector.SR_FR],
                'RL': self.x[StateVector.SR_RL],
                'RR': self.x[StateVector.SR_RR]
            }

            # Pacejka model is intentionally retained here for measurement update
            slip_angles = self._compute_slip_angles(Vx, Vy, W, delta)
            Fx = self._compute_pacejka_longitudinal_forces(slip_ratios)
            Fy = self._compute_pacejka_lateral_forces(slip_angles)

            cos_d = np.cos(delta)
            sin_d = np.sin(delta)

            Fx_total = ((Fx['FL'] + Fx['FR']) * cos_d - (Fy['FL'] + Fy['FR']) * sin_d + Fx['RL'] + Fx['RR'])
            Fy_total = ((Fx['FL'] + Fx['FR']) * sin_d + (Fy['FL'] + Fy['FR']) * cos_d + Fy['RL'] + Fy['RR'])

            mass = self.vehicle_params.get('mass', 230.0) 
            Ax_virtual = Fx_total / mass
            Ay_virtual = Fy_total / mass

            measurement = np.array([Ax_virtual, Ay_virtual])
            
            H = np.zeros((2, self.n_states))
            H[0, StateVector.Ax] = 1.0
            H[1, StateVector.Ay] = 1.0
            
            if R_virtual is None:
                R_noise = self.R_imu_accel * self.virtual_accel_noise_scale
            else:
                R_noise = R_virtual
                
            innovation = measurement - (H @ self.x)
            self._ekf_update_step(H, R_noise, innovation)
            
            if 'virtual_accel' not in self.update_count:
                self.update_count['virtual_accel'] = 0
            self.update_count['virtual_accel'] += 1

    def update_imu_accel(self, measurement: np.ndarray, t: Optional[float] = None):
        self.predict(t)

        with self._lock:
            H = np.zeros((2, self.n_states))
            H[0, StateVector.Ax] = 1.0
            H[1, StateVector.Ay] = 1.0
            self._ekf_update_step(H, self.R_imu_accel, measurement - H @ self.x)
            self.update_count['imu_accel'] += 1
            _log_time = self.current_time
        self._log.append({'t': _log_time, 'type': 'update_imu_accel', 'z': measurement.tolist()})

    def update_imu_gyro(self, measurement: float, t: Optional[float] = None):
        self.predict(t)

        with self._lock:
            H = np.zeros((1, self.n_states))
            H[0, StateVector.W] = 1.0
            self._ekf_update_step(H, self.R_imu_gyro, np.array([measurement]) - H @ self.x)
            self.update_count['imu_gyro'] += 1
            _log_time = self.current_time
        self._log.append({'t': _log_time, 'type': 'update_imu_gyro', 'z': float(measurement)})

    def update_gps(self, measurement: np.ndarray, t: Optional[float] = None):
        self.predict(t)

        with self._lock:
            H = np.zeros((2, self.n_states))
            H[0, StateVector.Vx] = 1.0
            H[1, StateVector.Vy] = 1.0
            self._ekf_update_step(H, self.R_gps, measurement - H @ self.x)
            self.update_count['gps'] += 1
            _log_time = self.current_time
        self._log.append({'t': _log_time, 'type': 'update_gps', 'z': measurement.tolist()})


    def update_wheel_encoders(
        self,
        measurements: Dict[str, float],
        t: Optional[float] = None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        self.predict(t)

        with self._lock:
            vx    = self.x[StateVector.Vx]
            vy    = self.x[StateVector.Vy]
            r     = self.x[StateVector.W]
            R_w   = self.vehicle_params.get('wheel_radius')
            delta = self.steering_angle

            sr  = {w: self.x[StateVector.SR[w]] for w in WHEELS}
            vwx = self._all_wheel_vwx(vx, vy, r, delta)

            H       = np.vstack([self._compute_wheel_encoder_jacobian(w) for w in WHEELS])
            omega_predicted = {
                w: float((1 + sr[w]) * vwx[w] / R_w)
                for w in WHEELS
            }
            y = np.array([measurements[w] - omega_predicted[w] for w in WHEELS])
            innovation = {w: float(y[i]) for i, w in enumerate(WHEELS)}
            R_joint = np.eye(4) * self.R_wheel_encoder[0, 0]

            self._ekf_update_step(H, R_joint, y)
            self.update_count['wheel_encoder'] += 1
            _log_time = self.current_time
        self._log.append({'t': _log_time, 'type': 'update_wheel_encoders', 'z': measurements})
        return omega_predicted, innovation
    
    def _clamp_tire_forces(self, Fx: Dict[str, float], Fy: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Clamp tire forces using a friction ellipse based on Pacejka D parameters.
        The D parameter represents the absolute peak force the tire can produce.
        """
        # Peak forces the tire can sustain
        Fx_max = self.vehicle_params.get('pacejka_Dx')
        Fy_max = self.vehicle_params.get('pacejka_Dy')

        Fx_clamped = {}
        Fy_clamped = {}

        for wheel in WHEELS:
            fx = Fx[wheel]
            fy = Fy[wheel]

            # Calculate how much of the friction ellipse is being used
            # rho <= 1.0 means we are within the physical limits of the tire
            rho = np.sqrt((fx / Fx_max)**2 + (fy / Fy_max)**2)

            if rho > 1.0:
                # Scale the forces down so they sit exactly on the boundary of the ellipse
                Fx_clamped[wheel] = fx / rho
                Fy_clamped[wheel] = fy / rho
            else:
                # Forces are within physical limits
                Fx_clamped[wheel] = fx
                Fy_clamped[wheel] = fy

        return Fx_clamped, Fy_clamped

    # ========================================================================
    # State Getters (Properties)
    # ========================================================================

    def get_state(self) -> np.ndarray:
        with self._lock:
            return self.x.copy()

    def get_covariance(self) -> np.ndarray:
        with self._lock:
            P = self.P.copy()
            vx_sigma = self.reported_vx_sigma_floor + self.reported_vx_sigma_yaw_gain * abs(self.x[StateVector.W])
            floors = {
                StateVector.Vx: vx_sigma**2,
                StateVector.Vy: self.reported_vy_sigma_floor**2,
                StateVector.W: self.reported_wz_sigma_floor**2,
            }
            for idx, floor in floors.items():
                if P[idx, idx] < floor:
                    P[idx, idx] = floor
            return P

    def get_time(self) -> Optional[float]:
        with self._lock:
            return self.current_time

    def get_velocity(self) -> Tuple[float, float]:
        with self._lock:
            return (self.x[StateVector.Vx], self.x[StateVector.Vy])

    def get_angular_velocity(self) -> float:
        with self._lock:
            return self.x[StateVector.W]

    def get_acceleration(self) -> Tuple[float, float]:
        with self._lock:
            return (self.x[StateVector.Ax], self.x[StateVector.Ay])

    def get_slip_ratios(self) -> Dict[str, float]:
        with self._lock:
            return {w: self.x[StateVector.SR[w]] for w in WHEELS}

    def get_statistics(self) -> Dict:
        return {
            'prediction_count': self.prediction_count,
            'update_count': self.update_count.copy(),
            'current_time': self.current_time,
        }

    def get_log(self) -> list:
        return list(self._log)

    def save_log(self, path: str):
        import json

        def _jsonable(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if hasattr(v, 'item'):
                return v.item()
            return v

        data = {
            'meta': {
                'vehicle_params': {k: _jsonable(v) for k, v in self.vehicle_params.items()},
            },
            'events': self._log,
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    def reset(self, initial_state: Optional[np.ndarray] = None):
        with self._lock:
            if initial_state is not None:
                self.x = initial_state.copy()
            else:
                self.x = np.zeros(self.n_states)
                self.x[StateVector.Vx] = 5.0

            self.P = np.eye(self.n_states) * 1.0
            self.current_time = None
            self.prediction_count = 0
            self.update_count = {
                'imu_accel': 0, 'imu_gyro': 0, 'gps': 0, 'wheel_encoder': 0
            }

        logger.info("EKF reset")
