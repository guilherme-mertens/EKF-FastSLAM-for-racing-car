"""
FastSLAM 2.0 with known data association (landmark IDs).

Incorporates ALL previously seen measurements into the pose proposal distribution 
using an EKF-style linearization. It accumulates the information matrices and vectors 
for multiple landmarks to build a highly accurate Gaussian proposal.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class SLAMResult:
    pose: np.ndarray                      # [x, y, theta]
    pose_cov: np.ndarray                  # 3×3 covariance (from particle spread)
    landmark_means: Dict[int, np.ndarray] # id -> [x, y]
    landmark_covs: Dict[int, np.ndarray]  # id -> 2×2 covariance
    landmark_ids: Set[int]


class FastSLAM:
    """
    FastSLAM 2.0 — known-correspondence variant (Multi-Landmark Proposal).

    update() signature: update(u, observations, dt, apply_missed_detection=True)
      u            : (vx, vy, wz)  body-frame velocities  [m/s, m/s, rad/s]
      observations : list of [landmark_id, range_m, bearing_rad]
      dt           : seconds since last call
      apply_missed_detection : false for motion-only replay steps without a sensor frame
    """

    def __init__(
        self,
        n_landmarks: int,
        n_particles: int = 1000,
        initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        motion_noise: Tuple[float, float, float] = (0.2, 0.2, 0.02), # (0.036, 0.013, 0.008),
        range_noise_std: float = 0.1,
        bearing_noise_std: float = 0.005,
        sensor_max_range: Optional[float] = 15.0,
        sensor_fov: Optional[float] = np.pi,
        missed_detection_prob: float = 0.1,
        resample_neff_fraction: float = 0.01,
        pose_covariance_floor: float = 1e-8,
        pose_covariance_ceiling: float = 25.0,
        proposal_covariance_retention: float = 0.0,
        proposal_regularization: float = 1e-9,
        landmark_covariance_floor: float = 0.0,
        landmark_covariance_inflation: float = 0.0,
        seed: Optional[int] = None,
    ):
        self._rng = np.random.default_rng(seed)
        self.n_particles = n_particles
        self.n_landmarks = n_landmarks
        self._motion_noise = np.array(motion_noise, dtype=float)
        self.sensor_max_range = (
            None if sensor_max_range is None else float(sensor_max_range)
        )
        self.sensor_fov = None if sensor_fov is None else float(sensor_fov)
        self._missed_detection_log_prob = float(np.log(missed_detection_prob))
        self._uniform_log_weight = -float(np.log(n_particles))
        self._resample_neff_fraction = float(resample_neff_fraction)
        self._pose_covariance_floor = float(pose_covariance_floor)
        self._pose_covariance_ceiling = float(pose_covariance_ceiling)
        self._proposal_covariance_retention = float(proposal_covariance_retention)
        self._proposal_regularization = float(proposal_regularization)
        self._landmark_covariance_floor = float(landmark_covariance_floor)
        self._landmark_covariance_inflation = float(landmark_covariance_inflation)

        # Measurement noise covariance [2×2] (Rt in the paper)
        self.Qt = np.diag([range_noise_std**2, bearing_noise_std**2])
        self.particles_pose_cov = np.zeros((self.n_particles, 3, 3))

        # Particle poses  [N, 3]
        self.particles_pose = np.tile(initial_pose, (n_particles, 1)).astype(float)

        # Normalized log-space weights  [N]
        self.particles_weight = np.full(n_particles, self._uniform_log_weight)

        # Landmark EKF state: pre-allocated for all landmark IDs
        self.particles_landmarks_mu    = np.zeros((n_particles, n_landmarks, 2))
        self.particles_landmarks_gamma = np.tile(
            np.eye(2) * 1e8, (n_particles, n_landmarks, 1, 1)
        )

        self.seen_landmarks: Set[int] = set()

        self.current_best_idx = 0
        self.n_resamples = 0

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def update(
        self,
        u: Tuple[float, float, float],
        observations: List[List],
        dt: float,
        apply_missed_detection: bool = True,
    ) -> None:
        observed_ids = {int(obs[0]) for obs in observations}

        # Separate observations that belong to already initialized landmarks
        seen_obs = [obs for obs in observations if int(obs[0]) in self.seen_landmarks]
        
        # 1. Prediction & Multi-Landmark FastSLAM 2.0 Pose Proposal
        proposal_weights = self._sample_motion_model(u, seen_obs, dt)
        if not observations:
            return 

        # 2. Correction
        step_log_weights = np.zeros(self.n_particles)
        step_log_weights += proposal_weights

        # Process ALL observations to update the EKF landmarks based on the newly sampled pose.
        # Skip weight computation for seen_obs, as they were handled during the proposal.
        for obs in observations:
            self._process_observation(obs)

        if apply_missed_detection:
            step_log_weights += self._missed_detection_log_weights(observed_ids)

        self.particles_weight += step_log_weights

        self._normalize_log_weights_in_place()

        # 3. Best particle index
        best_idx = int(np.argmax(self.particles_weight))

        # 4. Resampling
        w_norm = np.exp(self.particles_weight)
        n_eff  = 1.0 / np.sum(w_norm ** 2)
        if n_eff < self.n_particles * self._resample_neff_fraction:
            self._resample(elite_idx=best_idx)
            self.n_resamples += 1
            self.current_best_idx = 0
        else:
            self.current_best_idx = best_idx

    def get_estimation(self) -> SLAMResult:
        idx = self.current_best_idx
        w = np.exp(self.particles_weight)

        pose_est = self.particles_pose[idx].copy()

        diffs = self.particles_pose.copy()
        diffs[:, 0] -= pose_est[0]
        diffs[:, 1] -= pose_est[1]
        diffs[:, 2] = self._normalize_angle(diffs[:, 2] - pose_est[2])
        pose_cov = diffs.T @ (w[:, np.newaxis] * diffs)

        l_means = {i: self.particles_landmarks_mu[idx, i].copy()
                   for i in self.seen_landmarks}
        l_covs  = {i: self.particles_landmarks_gamma[idx, i].copy()
                   for i in self.seen_landmarks}

        return SLAMResult(
            pose          = pose_est,
            pose_cov      = pose_cov,
            landmark_means= l_means,
            landmark_covs = l_covs,
            landmark_ids  = set(self.seen_landmarks),
        )

    def get_particle_pose_cloud(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """Return copies of all particle poses, normalized weights, and best index."""
        return (
            self.particles_pose.copy(),
            np.exp(self.particles_weight).copy(),
            int(self.current_best_idx),
        )

    # ------------------------------------------------------------------ #
    # Motion model & Pose Proposal (FastSLAM 2.0)                          #
    # ------------------------------------------------------------------ #

    def _sample_motion_model(self, u: Tuple[float, float, float], proposal_obs_list: List[List], dt: float) -> np.ndarray:
        vx, vy, wz = float(u[0]), float(u[1]), float(u[2])
        theta = self.particles_pose[:, 2]
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        s_hat = self.particles_pose.copy()
        s_hat[:, 0] += (vx * cos_t - vy * sin_t) * dt
        s_hat[:, 1] += (vx * sin_t + vy * cos_t) * dt
        s_hat[:, 2]  = self._normalize_angle(theta + wz * dt)

        Fs = np.zeros((self.n_particles, 3, 3))
        Fs[:, 0, 0] = 1.0; Fs[:, 0, 1] = 0.0; Fs[:, 0, 2] = (-vx * sin_t - vy * cos_t) * dt
        Fs[:, 1, 0] = 0.0; Fs[:, 1, 1] = 1.0; Fs[:, 1, 2] = (vx * cos_t - vy * sin_t) * dt
        Fs[:, 2, 0] = 0.0; Fs[:, 2, 1] = 0.0; Fs[:, 2, 2] = 1.0

        R = np.zeros((self.n_particles, 3, 3))
        R[:, 0, 0] = cos_t*dt; R[:, 0, 1] = -sin_t*dt; R[:, 0, 2] = 0
        R[:, 1, 0] = sin_t*dt; R[:, 1, 1] = cos_t*dt;  R[:, 1, 2] = 0
        R[:, 2, 0] = 0;     R[:, 2, 1] = 0;      R[:, 2, 2] = dt

        Vu = np.diag([self._motion_noise[0]**2, 
                      self._motion_noise[1]**2, 
                      self._motion_noise[2]**2])
        
        process_noise = R @ Vu @ R.transpose(0, 2, 1)
        self.particles_pose_cov = Fs @ self.particles_pose_cov @ Fs.transpose(0, 2, 1) + process_noise
        self._stabilize_pose_covariances()
        if not proposal_obs_list:
            self.particles_pose = s_hat
            return np.zeros(self.n_particles)

        Pt = self.particles_pose_cov + np.eye(3) * self._proposal_regularization
        Pt_inv = np.linalg.inv(Pt)

        info_matrix = Pt_inv.copy()
        info_vector = np.zeros((self.n_particles, 3, 1))

        G_s_list = []
        Qt_j_list = []
        innovation_list = []

        for obs in proposal_obs_list:
            lm_id = int(obs[0])
            r     = float(obs[1])
            phi   = float(obs[2])

            mu = self.particles_landmarks_mu[:, lm_id]
            gamma = self.particles_landmarks_gamma[:, lm_id]

            delta = mu - s_hat[:, :2]
            q = np.maximum(np.sum(delta ** 2, axis=1, keepdims=True), 1e-6)
            sqrt_q = np.sqrt(q)
            dx = delta[:, 0:1]
            dy = delta[:, 1:2]

            angle = self._normalize_angle(np.arctan2(dy, dx).flatten() - s_hat[:, 2])
            z_hat = np.column_stack([sqrt_q.flatten(), angle])[..., np.newaxis]

            G_theta = np.concatenate(
                [dx / sqrt_q, dy / sqrt_q, -dy / q, dx / q], axis=1
            ).reshape(self.n_particles, 2, 2)

            G_s = np.zeros((self.n_particles, 2, 3))
            G_s[:, 0, 0] = -G_theta[:, 0, 0]
            G_s[:, 0, 1] = -G_theta[:, 0, 1]
            G_s[:, 0, 2] = 0.0
            G_s[:, 1, 0] = -G_theta[:, 1, 0]
            G_s[:, 1, 1] = -G_theta[:, 1, 1]
            G_s[:, 1, 2] = -1.0

            Qt_j = G_theta @ gamma @ G_theta.transpose(0, 2, 1) + self.Qt
            Qt_j_inv = np.linalg.inv(Qt_j)

            z = np.tile([r, phi], (self.n_particles, 1))[..., np.newaxis]
            innovation = z - z_hat
            innovation[:, 1, 0] = self._normalize_angle(innovation[:, 1, 0])

            info_matrix += G_s.transpose(0, 2, 1) @ Qt_j_inv @ G_s
            info_vector += G_s.transpose(0, 2, 1) @ Qt_j_inv @ innovation

            G_s_list.append(G_s)
            Qt_j_list.append(Qt_j)
            innovation_list.append(innovation)

        M = len(G_s_list)
        H_stacked = np.concatenate(G_s_list, axis=1)          # (N, 2M, 3)
        v_stacked = np.concatenate(innovation_list, axis=1)    # (N, 2M, 1)
        Q_block = np.zeros((self.n_particles, 2 * M, 2 * M))
        for i, Qt_j in enumerate(Qt_j_list):
            Q_block[:, 2*i:2*i+2, 2*i:2*i+2] = Qt_j

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            L = H_stacked @ Pt @ H_stacked.transpose(0, 2, 1) + Q_block   # (N, 2M, 2M)
        D = v_stacked.shape[1]
        L = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)
        L = L + np.eye(D)[None, :, :] * self._proposal_regularization
        
        L_chol = np.linalg.cholesky(L)

        # L_inv = np.linalg.inv(L)
        # det_L = np.linalg.det(L)
        # mahala = (v_stacked.transpose(0, 2, 1) @ L_inv @ v_stacked).flatten()
        y = np.linalg.solve(L_chol, v_stacked)
        mahala = np.sum(y * y, axis=(1, 2))

        logdet_L = 2.0 * np.sum(
            np.log(np.diagonal(L_chol, axis1=1, axis2=2)),
            axis=1
        )
        proposal_weight = -0.5 * (logdet_L + D * np.log(2.0 * np.pi) + mahala)

        Sigma_s = np.linalg.inv(info_matrix)
        Sigma_s = self._stabilize_covariance_batch(Sigma_s, 3)
        s_hat_col = s_hat[..., np.newaxis]
        mu_s = s_hat_col + Sigma_s @ info_vector

        L = np.linalg.cholesky(Sigma_s)
        noise = L @ self._rng.standard_normal((self.n_particles, 3, 1))
        sampled_pose = mu_s + noise
        
        self.particles_pose[:, 0] = sampled_pose[:, 0, 0]
        self.particles_pose[:, 1] = sampled_pose[:, 1, 0]
        self.particles_pose[:, 2] = self._normalize_angle(sampled_pose[:, 2, 0])

        if self._proposal_covariance_retention > 0.0:
            self.particles_pose_cov = Sigma_s * self._proposal_covariance_retention
            self._stabilize_pose_covariances()
        else:
            self.particles_pose_cov.fill(0.0)

        return proposal_weight

    # ------------------------------------------------------------------ #
    # EKF landmark update                                                  #
    # ------------------------------------------------------------------ #

    def _process_observation(self, obs) -> Optional[np.ndarray]:
        lm_id = int(obs[0])
        r     = float(obs[1])
        phi   = float(obs[2])

        if lm_id not in self.seen_landmarks:
            self._initialize_new_landmark(lm_id, r, phi)
            self.seen_landmarks.add(lm_id)
            return

        mu    = self.particles_landmarks_mu[:, lm_id]       
        delta = mu - self.particles_pose[:, :2]             

        q      = np.maximum(np.sum(delta ** 2, axis=1, keepdims=True), 1e-6)
        sqrt_q = np.sqrt(q)
        dx     = delta[:, 0:1]
        dy     = delta[:, 1:2]

        angle = self._normalize_angle(
            np.arctan2(dy, dx).flatten() - self.particles_pose[:, 2]
        )
        z_hat = np.column_stack([sqrt_q.flatten(), angle])[..., np.newaxis]

        H = np.concatenate(
            [dx / sqrt_q, dy / sqrt_q, -dy / q, dx / q], axis=1
        ).reshape(self.n_particles, 2, 2)                                      

        gamma = self.particles_landmarks_gamma[:, lm_id]                       
        Q     = H @ gamma @ H.transpose(0, 2, 1) + self.Qt
        Q_inv = np.linalg.inv(Q)
        K     = gamma @ H.transpose(0, 2, 1) @ Q_inv                          

        z          = np.tile([r, phi], (self.n_particles, 1))[..., np.newaxis] 
        innovation = z - z_hat
        innovation[:, 1] = self._normalize_angle(innovation[:, 1])

        # Update mean and covariance for each particle
        self.particles_landmarks_mu[:, lm_id]    += (K @ innovation).squeeze(-1)
        self.particles_landmarks_gamma[:, lm_id]  = (np.eye(2) - K @ H) @ gamma
        if self._landmark_covariance_inflation > 0.0:
            self.particles_landmarks_gamma[:, lm_id] += (
                np.eye(2)[None, :, :] * self._landmark_covariance_inflation
            )
        self.particles_landmarks_gamma[:, lm_id] = self._stabilize_covariance_batch(
            self.particles_landmarks_gamma[:, lm_id],
            2,
            floor=self._landmark_covariance_floor,
        )

    def _missed_detection_log_weights(self, observed_ids: Set[int]) -> np.ndarray:

        candidate_ids = np.array(
            sorted(lm_id for lm_id in self.seen_landmarks if lm_id not in observed_ids),
            dtype=int,
        )
        if candidate_ids.size == 0:
            return np.zeros(self.n_particles)

        mu = self.particles_landmarks_mu[:, candidate_ids, :]
        delta = mu - self.particles_pose[:, np.newaxis, :2]
        dist = np.linalg.norm(delta, axis=2)
        expected_visible = np.isfinite(dist) & (dist <= self.sensor_max_range)

        if self.sensor_fov is not None:
            bearings = self._normalize_angle(
                np.arctan2(delta[:, :, 1], delta[:, :, 0])
                - self.particles_pose[:, 2:3]
            )
            expected_visible &= np.abs(bearings) <= self.sensor_fov / 2.0

        missed_counts = expected_visible.sum(axis=1)
        return missed_counts * self._missed_detection_log_prob


    def _initialize_new_landmark(self, lm_id: int, r: float, phi: float) -> None:
        theta = self.particles_pose[:, 2:3]
        px    = self.particles_pose[:, 0:1]
        py    = self.particles_pose[:, 1:2]

        self.particles_landmarks_mu[:, lm_id, 0:1] = px + r * np.cos(phi + theta)
        self.particles_landmarks_mu[:, lm_id, 1:2] = py + r * np.sin(phi + theta)

        delta  = self.particles_landmarks_mu[:, lm_id] - self.particles_pose[:, :2]
        q      = np.maximum(np.sum(delta ** 2, axis=1, keepdims=True), 1e-6)
        sqrt_q = np.sqrt(q)
        dx     = delta[:, 0:1]
        dy     = delta[:, 1:2]

        H     = np.concatenate(
            [dx / sqrt_q, dy / sqrt_q, -dy / q, dx / q], axis=1
        ).reshape(self.n_particles, 2, 2)
        H_inv = np.linalg.inv(H)

        Qt_b  = np.broadcast_to(self.Qt, (self.n_particles, 2, 2)).copy()
        self.particles_landmarks_gamma[:, lm_id] = H_inv @ Qt_b @ H_inv.transpose(0, 2, 1)
        self.particles_landmarks_gamma[:, lm_id] = self._stabilize_covariance_batch(
            self.particles_landmarks_gamma[:, lm_id],
            2,
            floor=self._landmark_covariance_floor,
        )

    # ------------------------------------------------------------------ #
    # Resampling                                                           #
    # ------------------------------------------------------------------ #


    def _normalize_log_weights_in_place(self) -> None:
        max_log_w = np.max(self.particles_weight)
        if not np.isfinite(max_log_w):
            self.particles_weight.fill(self._uniform_log_weight)
            return

        shifted = np.exp(self.particles_weight - max_log_w)
        total = shifted.sum()
        if total <= 0.0 or not np.isfinite(total):
            self.particles_weight.fill(self._uniform_log_weight)
            return

        self.particles_weight -= max_log_w + np.log(total)

    def _resample(self, elite_idx: Optional[int] = None) -> None:
        probs = np.exp(self.particles_weight)
        probs /= probs.sum()
        idx   = self._rng.choice(self.n_particles, size=self.n_particles,
                                 replace=True, p=probs)

        if elite_idx is not None:
            idx[0] = elite_idx

        self.particles_pose            = self.particles_pose[idx].copy()
        self.particles_landmarks_mu    = self.particles_landmarks_mu[idx].copy()
        self.particles_landmarks_gamma = self.particles_landmarks_gamma[idx].copy()
        self.particles_weight.fill(self._uniform_log_weight)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _stabilize_covariance_batch(
        self,
        cov: np.ndarray,
        dim: int,
        floor: Optional[float] = None,
        ceiling: Optional[float] = None,
    ) -> np.ndarray:
        floor = self._pose_covariance_floor if floor is None else float(floor)
        ceiling = self._pose_covariance_ceiling if ceiling is None else float(ceiling)
        out = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
        out = 0.5 * (out + out.transpose(0, 2, 1))
        diag_idx = np.arange(dim)
        diag = np.clip(out[:, diag_idx, diag_idx], floor, ceiling)
        out[:, diag_idx, diag_idx] = diag
        corr_limit = np.sqrt(diag[:, :, None] * diag[:, None, :])
        out = np.clip(out, -corr_limit, corr_limit)
        out[:, diag_idx, diag_idx] = diag
        return out

    def _stabilize_pose_covariances(self) -> None:
        self.particles_pose_cov = self._stabilize_covariance_batch(
            self.particles_pose_cov,
            3,
            floor=self._pose_covariance_floor,
            ceiling=self._pose_covariance_ceiling,
        )

    @staticmethod
    def _normalize_angle(angle: np.ndarray) -> np.ndarray:
        return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi
