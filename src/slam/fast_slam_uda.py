"""
FastSLAM 2.0 with unknown data association.

Landmark IDs are assigned internally with a per-particle Mahalanobis gate.  The
rest of the FastSLAM 2.0 math is kept as close as possible to the
known-correspondence version: after association, observations are processed as
[ids_per_particle, range, bearing].
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class SLAMResult:
    pose: np.ndarray                      # [x, y, theta]
    pose_cov: np.ndarray                  # 3x3 covariance (from particle spread)
    landmark_means: Dict[int, np.ndarray] # id -> [x, y]
    landmark_covs: Dict[int, np.ndarray]  # id -> 2x2 covariance
    landmark_ids: Set[int]

    @property
    def robot_pose(self) -> np.ndarray:
        return self.pose

    @property
    def robot_cov(self) -> np.ndarray:
        return self.pose_cov

    @property
    def viewed_ids(self) -> Set[int]:
        return self.landmark_ids


class FastSLAMUDA:
    """
    FastSLAM 2.0 -- unknown-correspondence variant (Multi-Landmark Proposal).

    update() signature: update(u, observations, dt, apply_missed_detection=True)
      u            : (vx, vy, wz)  body-frame velocities  [m/s, m/s, rad/s]
      observations : list of [range_m, bearing_rad]
                     If an observation has 3 values, the first one is ignored and
                     the measurement is read as [_, range_m, bearing_rad].
      dt           : seconds since last call
      apply_missed_detection : false for motion-only replay steps without a sensor frame
    """

    def __init__(
        self,
        motion_noise: Tuple[float, float, float] = (0.1, 0.1, 0.02),
        range_noise_std: float = 0.1,
        bearing_noise_std: float = 0.005,
        sensor_max_range: Optional[float] = 15,
        sensor_fov: Optional[float] = np.pi,
        n_particles: int = 1000,
        missed_detection_prob: float = 0.01,
        mahalanobis_gate: float = 9,
        association_covariance_floor: float = 0.0,
        resample_neff_fraction: float = 0.2,
        pose_covariance_floor: float = 1e-8,
        pose_covariance_ceiling: float = 25.0,
        proposal_covariance_retention: float = 0.0,
        proposal_regularization: float = 1e-9,
        landmark_covariance_floor: float = 0.0,
        landmark_covariance_inflation: float = 0.0,
        initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        seed: Optional[int] = None,
    ):
        self._rng = np.random.default_rng(seed)
        self.n_particles = n_particles
        self.n_landmarks = 0
        self.mahalanobis_gate = float(mahalanobis_gate)
        self._association_covariance_floor = float(association_covariance_floor)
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

        # Measurement noise covariance [2x2] (Rt in the paper)
        self.Qt = np.diag([range_noise_std**2, bearing_noise_std**2])
        self.particles_pose_cov = np.zeros((self.n_particles, 3, 3))

        # Particle poses  [N, 3]
        self.particles_pose = np.tile(initial_pose, (n_particles, 1)).astype(float)

        # Normalized log-space weights  [N]
        self.particles_weight = np.full(n_particles, self._uniform_log_weight)

        # Landmark EKF state: grows dynamically as new landmarks are created.
        # A landmark slot can exist globally, but each particle has its own seen mask.
        self.particles_landmarks_mu = np.zeros((n_particles, 0, 2))
        self.particles_landmarks_gamma = np.zeros((n_particles, 0, 2, 2))
        self.particles_landmarks_seen = np.zeros((n_particles, 0), dtype=bool)

        self.seen_landmarks: Set[int] = set()

        self.current_best_idx = 0
        self.n_resamples = 0

        self.initial_pose = initial_pose
        self.loop_closed = False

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
        # Data association is per particle: each observation receives an array of
        # landmark IDs, one ID per particle.  -1 means reject/skip for that particle.
        self.detect_loop_cluser()
        association_poses = self._predict_motion_mean(u, dt)
        associated_observations = self._associate_observations(observations, association_poses)

        # 1. Prediction & Multi-Landmark FastSLAM 2.0 Pose Proposal
        # _sample_motion_model ignores new/rejected associations per particle.
        proposal_weights = self._sample_motion_model(u, associated_observations, dt)
        if not observations:
            return

        # 2. Correction
        step_log_weights = np.zeros(self.n_particles)
        step_log_weights += proposal_weights

        # Process ALL associated observations to update/initialize landmarks.
        if not self.loop_closed:
            for obs in associated_observations:
                self._process_observation(obs)

        if apply_missed_detection:
            step_log_weights += self._missed_detection_log_weights(associated_observations)

        self.particles_weight += step_log_weights

        self._normalize_log_weights_in_place()

        # 3. Best particle index
        best_idx = int(np.argmax(self.particles_weight))

        # 4. Resampling
        w_norm = np.exp(self.particles_weight)
        n_eff = 1.0 / np.sum(w_norm ** 2)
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

        ids = np.where(self.particles_landmarks_seen[idx])[0]
        l_means = {int(i): self.particles_landmarks_mu[idx, i].copy() for i in ids}
        l_covs = {int(i): self.particles_landmarks_gamma[idx, i].copy() for i in ids}

        return SLAMResult(
            pose=pose_est,
            pose_cov=pose_cov,
            landmark_means=l_means,
            landmark_covs=l_covs,
            landmark_ids=set(int(i) for i in ids),
        )
    
    def get_particle_pose_cloud(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """Return copies of all particle poses, normalized weights, and best index."""
        return (
            self.particles_pose.copy(),
            np.exp(self.particles_weight).copy(),
            int(self.current_best_idx),
        )

    # ------------------------------------------------------------------ #
    # Data association helpers                                             #
    # ------------------------------------------------------------------ #

    def _predict_motion_mean(self, u: Tuple[float, float, float], dt: float) -> np.ndarray:
        vx, vy, wz = float(u[0]), float(u[1]), float(u[2])
        theta = self.particles_pose[:, 2]
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        s_hat = self.particles_pose.copy()
        s_hat[:, 0] += (vx * cos_t - vy * sin_t) * dt
        s_hat[:, 1] += (vx * sin_t + vy * cos_t) * dt
        s_hat[:, 2] = self._normalize_angle(theta + wz * dt)
        return s_hat

    def _associate_observations(self, observations: List[List], association_poses: np.ndarray) -> List[List]:
        return [self._associate_observation(obs, association_poses) for obs in observations]

    def _associate_observation(self, obs, association_poses: np.ndarray) -> List:
        r, phi = self._measurement_from_observation(obs)

        lm_ids = np.full(self.n_particles, -1, dtype=int)

        if not self.seen_landmarks:
            lm_id = self._add_landmark_slot()
            lm_ids.fill(lm_id)
            return [lm_ids, r, phi]

        best_ids = np.full(self.n_particles, -1, dtype=int)
        best_d2 = np.full(self.n_particles, np.inf)
        best_score = np.full(self.n_particles, np.inf)

        # Per-particle maximum-likelihood nearest-neighbor association.
        for lm_id in sorted(self.seen_landmarks):
            d2, score = self._association_distance_to_landmark(lm_id, r, phi, association_poses)
            better = score < best_score
            best_score[better] = score[better]
            best_d2[better] = d2[better]
            best_ids[better] = lm_id

        matched = best_d2 <= self.mahalanobis_gate
        lm_ids[matched] = best_ids[matched]

        unmatched = ~matched
        if np.any(unmatched):
            new_id = self._add_landmark_slot()
            lm_ids[unmatched] = new_id
            # Particles that are unmatched and fail the distance prior remain -1.

        return [lm_ids, r, phi]

    def _measurement_from_observation(self, obs) -> Tuple[float, float]:
        if len(obs) == 2:
            return float(obs[0]), float(obs[1])
        if len(obs) >= 3:
            # Unknown-correspondence mode: ignore any external ID if one is present.
            return float(obs[1]), float(obs[2])
        raise ValueError("Observation must be [range, bearing] or [ignored_id, range, bearing]")

    def _landmark_ids_from_associated_observation(self, obs) -> np.ndarray:
        raw_ids = obs[0]
        if isinstance(raw_ids, np.ndarray):
            return raw_ids.astype(int, copy=False)
        return np.full(self.n_particles, int(raw_ids), dtype=int)

    def _association_distance_to_landmark(
        self,
        lm_id: int,
        r: float,
        phi: float,
        poses: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mu = self.particles_landmarks_mu[:, lm_id]
        delta = mu - poses[:, :2]

        q = np.maximum(np.sum(delta ** 2, axis=1, keepdims=True), 1e-6)
        sqrt_q = np.sqrt(q)
        dx = delta[:, 0:1]
        dy = delta[:, 1:2]

        angle = self._normalize_angle(
            np.arctan2(dy, dx).flatten() - poses[:, 2]
        )
        z_hat = np.column_stack([sqrt_q.flatten(), angle])[..., np.newaxis]

        H = np.concatenate(
            [dx / sqrt_q, dy / sqrt_q, -dy / q, dx / q], axis=1
        ).reshape(self.n_particles, 2, 2)

        gamma = self.particles_landmarks_gamma[:, lm_id]
        if self._association_covariance_floor > 0.0:
            gamma = self._stabilize_covariance_batch(
                gamma,
                2,
                floor=self._association_covariance_floor,
            )
        Q = H @ gamma @ H.transpose(0, 2, 1) + self.Qt

        z = np.tile([r, phi], (self.n_particles, 1))[..., np.newaxis]
        innovation = z - z_hat
        innovation[:, 1, 0] = self._normalize_angle(innovation[:, 1, 0])

        Q = self._stabilize_covariance_batch(Q, 2)
        Q = Q + np.eye(2)[None, :, :] * self._proposal_regularization
        L = np.linalg.cholesky(Q)
        y = np.linalg.solve(L, innovation)
        d2 = np.sum(y * y, axis=(1, 2))
        score = d2.copy()

        # Critical: a landmark may exist in one particle but not another.
        d2[~self.particles_landmarks_seen[:, lm_id]] = np.inf
        score[~self.particles_landmarks_seen[:, lm_id]] = np.inf
        return d2, score

    def _add_landmark_slot(self) -> int:
        lm_id = self.n_landmarks
        self.n_landmarks += 1

        new_mu = np.zeros((self.n_particles, 1, 2))
        new_gamma = np.tile(
            np.eye(2) * 1e8, (self.n_particles, 1, 1, 1)
        )
        new_seen = np.zeros((self.n_particles, 1), dtype=bool)

        self.particles_landmarks_mu = np.concatenate(
            [self.particles_landmarks_mu, new_mu], axis=1
        )
        self.particles_landmarks_gamma = np.concatenate(
            [self.particles_landmarks_gamma, new_gamma], axis=1
        )
        self.particles_landmarks_seen = np.concatenate(
            [self.particles_landmarks_seen, new_seen], axis=1
        )
        return lm_id

    def _ensure_landmark_slot(self, lm_id: int) -> None:
        while lm_id >= self.n_landmarks:
            self._add_landmark_slot()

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
        s_hat[:, 2] = self._normalize_angle(theta + wz * dt)

        Fs = np.zeros((self.n_particles, 3, 3))
        Fs[:, 0, 0] = 1.0; Fs[:, 0, 1] = 0.0; Fs[:, 0, 2] = (-vx * sin_t - vy * cos_t) * dt
        Fs[:, 1, 0] = 0.0; Fs[:, 1, 1] = 1.0; Fs[:, 1, 2] = (vx * cos_t - vy * sin_t) * dt
        Fs[:, 2, 0] = 0.0; Fs[:, 2, 1] = 0.0; Fs[:, 2, 2] = 1.0

        R = np.zeros((self.n_particles, 3, 3))
        R[:, 0, 0] = cos_t * dt; R[:, 0, 1] = -sin_t * dt; R[:, 0, 2] = 0
        R[:, 1, 0] = sin_t * dt; R[:, 1, 1] = cos_t * dt;  R[:, 1, 2] = 0
        R[:, 2, 0] = 0;          R[:, 2, 1] = 0;           R[:, 2, 2] = dt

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
        invalid_obs_count = np.zeros(self.n_particles, dtype=float)

        for obs in proposal_obs_list:
            lm_ids = self._landmark_ids_from_associated_observation(obs)
            r = float(obs[1])
            phi = float(obs[2])

            valid = lm_ids >= 0
            valid[valid] &= self.particles_landmarks_seen[np.where(valid)[0], lm_ids[valid]]
            invalid_obs_count += (~valid).astype(float)

            safe_ids = np.where(valid, lm_ids, 0)
            mu = self.particles_landmarks_mu[np.arange(self.n_particles), safe_ids]
            gamma = self.particles_landmarks_gamma[np.arange(self.n_particles), safe_ids]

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
            z = np.tile([r, phi], (self.n_particles, 1))[..., np.newaxis]
            innovation = z - z_hat
            innovation[:, 1, 0] = self._normalize_angle(innovation[:, 1, 0])

            # Invalid means: this particle either creates a new landmark from this
            # measurement or rejects it by the distance prior.  It should not affect
            # the FastSLAM 2.0 proposal for that particle.
            G_s[~valid] = 0.0
            innovation[~valid] = 0.0
            Qt_j[~valid] = np.eye(2)

            Qt_j_inv = np.linalg.inv(Qt_j)
            info_matrix += G_s.transpose(0, 2, 1) @ Qt_j_inv @ G_s
            info_vector += G_s.transpose(0, 2, 1) @ Qt_j_inv @ innovation

            G_s_list.append(G_s)
            Qt_j_list.append(Qt_j)
            innovation_list.append(innovation)

        M = len(G_s_list)
        H_stacked = np.concatenate(G_s_list, axis=1)          # (N, 2M, 3)
        v_stacked = np.concatenate(innovation_list, axis=1)   # (N, 2M, 1)
        Q_block = np.zeros((self.n_particles, 2 * M, 2 * M))
        for i, Qt_j in enumerate(Qt_j_list):
            Q_block[:, 2*i:2*i+2, 2*i:2*i+2] = Qt_j

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            L = H_stacked @ Pt @ H_stacked.transpose(0, 2, 1) + Q_block
        D = v_stacked.shape[1]
        L = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)
        L = L + np.eye(D)[None, :, :] * self._proposal_regularization

        L_chol = np.linalg.cholesky(L)
        y = np.linalg.solve(L_chol, v_stacked)
        mahala = np.sum(y * y, axis=(1, 2))

        logdet_L = 2.0 * np.sum(
            np.log(np.diagonal(L_chol, axis1=1, axis2=2)),
            axis=1
        )
        proposal_weight = -0.5 * (logdet_L + D * np.log(2.0 * np.pi) + mahala)

        # For invalid per-particle observations we inserted dummy N(0, I) blocks
        # only to keep the vectorized stacked math.  Remove their constant logpdf.
        # proposal_weight += invalid_obs_count * np.log(2.0 * np.pi)
        new_landmark_log_prob = np.log(1e-4) 
        proposal_weight += invalid_obs_count * new_landmark_log_prob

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

    def detect_loop_cluser(self):
        position_threshold = 0.5
        if (
            ((self.particles_pose[0, 0] - self.initial_pose[0])**2 + (self.particles_pose[0, 1] - self.initial_pose[1])**2 < position_threshold**2)
                and
                (self.particles_pose[0, 2] - self.initial_pose[2] < 0.1)
                and
                (self.particles_landmarks_mu[0].shape[0] > 20)
            ):
            self.loop_closed = True

    def _process_observation(self, obs) -> Optional[np.ndarray]:
        lm_ids = self._landmark_ids_from_associated_observation(obs)
        r = float(obs[1])
        phi = float(obs[2])

        valid = lm_ids >= 0
        if not np.any(valid):
            return None

        pidx_valid = np.where(valid)[0]
        seen_before = np.zeros(self.n_particles, dtype=bool)
        seen_before[pidx_valid] = self.particles_landmarks_seen[pidx_valid, lm_ids[pidx_valid]]

        new_mask = valid & ~seen_before
        if np.any(new_mask):
            self._initialize_new_landmark(lm_ids, r, phi, particle_mask=new_mask)

        update_mask = valid & seen_before
        if not np.any(update_mask):
            return None

        pidx = np.where(update_mask)[0]
        ids = lm_ids[pidx]

        mu = self.particles_landmarks_mu[pidx, ids]
        delta = mu - self.particles_pose[pidx, :2]

        q = np.maximum(np.sum(delta ** 2, axis=1, keepdims=True), 1e-6)
        sqrt_q = np.sqrt(q)
        dx = delta[:, 0:1]
        dy = delta[:, 1:2]

        angle = self._normalize_angle(
            np.arctan2(dy, dx).flatten() - self.particles_pose[pidx, 2]
        )
        z_hat = np.column_stack([sqrt_q.flatten(), angle])[..., np.newaxis]

        n_update = pidx.size
        H = np.concatenate(
            [dx / sqrt_q, dy / sqrt_q, -dy / q, dx / q], axis=1
        ).reshape(n_update, 2, 2)

        gamma = self.particles_landmarks_gamma[pidx, ids]
        Q = H @ gamma @ H.transpose(0, 2, 1) + self.Qt
        Q_inv = np.linalg.inv(Q)
        K = gamma @ H.transpose(0, 2, 1) @ Q_inv

        z = np.tile([r, phi], (n_update, 1))[..., np.newaxis]
        innovation = z - z_hat
        innovation[:, 1] = self._normalize_angle(innovation[:, 1])

        self.particles_landmarks_mu[pidx, ids] += (K @ innovation).squeeze(-1)
        self.particles_landmarks_gamma[pidx, ids] = (np.eye(2) - K @ H) @ gamma
        if self._landmark_covariance_inflation > 0.0:
            self.particles_landmarks_gamma[pidx, ids] += (
                np.eye(2)[None, :, :] * self._landmark_covariance_inflation
            )
        self.particles_landmarks_gamma[pidx, ids] = self._stabilize_covariance_batch(
            self.particles_landmarks_gamma[pidx, ids],
            2,
            floor=self._landmark_covariance_floor,
        )
        return None

    def _missed_detection_log_weights(self, associated_observations: List[List]) -> np.ndarray:
        if self.n_landmarks == 0:
            return np.zeros(self.n_particles)

        observed = np.zeros((self.n_particles, self.n_landmarks), dtype=bool)
        for obs in associated_observations:
            lm_ids = self._landmark_ids_from_associated_observation(obs)
            valid = lm_ids >= 0
            if np.any(valid):
                pidx = np.where(valid)[0]
                observed[pidx, lm_ids[pidx]] = True

        candidate = self.particles_landmarks_seen & ~observed
        if not np.any(candidate):
            return np.zeros(self.n_particles)

        mu = self.particles_landmarks_mu
        delta = mu - self.particles_pose[:, np.newaxis, :2]
        dist = np.linalg.norm(delta, axis=2)
        expected_visible = candidate & np.isfinite(dist)
        if self.sensor_max_range is not None:
            expected_visible &= dist <= self.sensor_max_range

        if self.sensor_fov is not None:
            bearings = self._normalize_angle(
                np.arctan2(delta[:, :, 1], delta[:, :, 0])
                - self.particles_pose[:, 2:3]
            )
            expected_visible &= np.abs(bearings) <= self.sensor_fov / 2.0

        missed_counts = expected_visible.sum(axis=1)
        return missed_counts * self._missed_detection_log_prob

    def _initialize_new_landmark(self, lm_id, r: float, phi: float, particle_mask: Optional[np.ndarray] = None) -> None:
        lm_ids = np.asarray(lm_id, dtype=int)
        if lm_ids.ndim == 0:
            lm_ids = np.full(self.n_particles, int(lm_ids), dtype=int)

        if particle_mask is None:
            particle_mask = np.ones(self.n_particles, dtype=bool)
        else:
            particle_mask = np.asarray(particle_mask, dtype=bool)

        valid = particle_mask & (lm_ids >= 0)
        if not np.any(valid):
            return

        max_id = int(np.max(lm_ids[valid]))
        self._ensure_landmark_slot(max_id)

        pidx = np.where(valid)[0]
        ids = lm_ids[pidx]

        theta = self.particles_pose[pidx, 2:3]
        px = self.particles_pose[pidx, 0:1]
        py = self.particles_pose[pidx, 1:2]

        new_mu = np.empty((pidx.size, 2))
        new_mu[:, 0:1] = px + r * np.cos(phi + theta)
        new_mu[:, 1:2] = py + r * np.sin(phi + theta)
        self.particles_landmarks_mu[pidx, ids] = new_mu

        delta = new_mu - self.particles_pose[pidx, :2]
        q = np.maximum(np.sum(delta ** 2, axis=1, keepdims=True), 1e-6)
        sqrt_q = np.sqrt(q)
        dx = delta[:, 0:1]
        dy = delta[:, 1:2]

        H = np.concatenate(
            [dx / sqrt_q, dy / sqrt_q, -dy / q, dx / q], axis=1
        ).reshape(pidx.size, 2, 2)
        H_inv = np.linalg.inv(H)

        Qt_b = np.broadcast_to(self.Qt, (pidx.size, 2, 2)).copy()
        self.particles_landmarks_gamma[pidx, ids] = H_inv @ Qt_b @ H_inv.transpose(0, 2, 1)
        self.particles_landmarks_gamma[pidx, ids] = self._stabilize_covariance_batch(
            self.particles_landmarks_gamma[pidx, ids],
            2,
            floor=self._landmark_covariance_floor,
        )
        self.particles_landmarks_seen[pidx, ids] = True
        self.seen_landmarks.update(int(i) for i in np.unique(ids))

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
        idx = self._rng.choice(self.n_particles, size=self.n_particles,
                               replace=True, p=probs)

        if elite_idx is not None:
            idx[0] = elite_idx

        self.particles_pose = self.particles_pose[idx].copy()
        self.particles_landmarks_mu = self.particles_landmarks_mu[idx].copy()
        self.particles_landmarks_gamma = self.particles_landmarks_gamma[idx].copy()
        self.particles_landmarks_seen = self.particles_landmarks_seen[idx].copy()
        self.seen_landmarks = set(int(i) for i in np.where(self.particles_landmarks_seen.any(axis=0))[0])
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
