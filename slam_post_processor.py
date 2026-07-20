"""
SLAM post-processor: run FastSLAM offline from a saved simulation session.

Reads:
  session.json       - landmark observations
  ekf_result.csv     - EKF velocity estimates used as motion input
  groundtruth.csv    - initial pose

Writes:
  slam_result.csv
  slam_landmarks.csv
  slam_resamples.csv
  slam_particle_poses.csv

Usage:
    python slam_post_processor.py
    python slam_post_processor.py data/slam_20240101_120000
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.slam import FastSLAM, FastSLAMUDA
from src.supervisor import get_latest_run_dir


class SlamBackend(str, Enum):
    KNOWN = "known"
    UDA = "uda"

    @classmethod
    def choices(cls) -> list[str]:
        return [backend.value for backend in cls]


@dataclass(frozen=True)
class SLAMConfig:
    backend: SlamBackend = SlamBackend.UDA
    n_particles: int = 300
    particle_pose_interval_s: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", SlamBackend(self.backend))

    def validate(self) -> None:
        if self.n_particles <= 0:
            raise ValueError("n_particles must be positive")
        if not np.isfinite(self.particle_pose_interval_s):
            raise ValueError("particle_pose_interval_s must be finite")


@dataclass
class SLAMRunResult:
    trajectory: list[dict[str, Any]]
    landmark_map: dict[int, dict[str, float]]
    resample_events: list[dict[str, Any]]
    particle_pose_snapshots: list[dict[str, Any]]


DEFAULT_CONFIG = SLAMConfig()

FAST_SLAM_PARAMS: dict[str, Any] = {
    "motion_noise": (0.35, 0.35, 0.04),
    "range_noise_std": 0.1,
    "bearing_noise_std": 0.005,
    "missed_detection_prob": 0.01,
    "resample_neff_fraction": 0.1,
    "pose_covariance_floor": 0.0,
    "pose_covariance_ceiling": 1e6,
    "proposal_covariance_retention": 0.0,
    "proposal_regularization": 1e-9,
    "landmark_covariance_floor": 0.0,
    "landmark_covariance_inflation": 0.0,
    "seed": 0,
}

FAST_SLAM_UDA_PARAMS: dict[str, Any] = {
    **FAST_SLAM_PARAMS,
    "missed_detection_prob": 0.01,
    "mahalanobis_gate": 9.0,
    "association_covariance_floor": 0.0,
    "landmark_covariance_floor": 0.09,
    "motion_noise": (0.35, 0.35, 0.04),
    "range_noise_std": 0.3,
    "bearing_noise_std": 0.02,
}

SLAM_PARAMS_BY_BACKEND: dict[SlamBackend, dict[str, Any]] = {
    SlamBackend.KNOWN: FAST_SLAM_PARAMS,
    SlamBackend.UDA: FAST_SLAM_UDA_PARAMS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SLAM post-processor")
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="Path to run directory (default: latest run in data/)",
    )
    parser.add_argument(
        "--backend",
        choices=SlamBackend.choices(),
        default=DEFAULT_CONFIG.backend.value,
        help=f"SLAM backend to run (default: {DEFAULT_CONFIG.backend.value})",
    )
    return parser.parse_args()


def resolve_run_dir(run_dir_arg: str | None) -> Path:
    if run_dir_arg is not None:
        run_dir = Path(run_dir_arg)
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        return run_dir

    latest = get_latest_run_dir()
    if latest is None:
        raise FileNotFoundError("No run data found. Run the simulation first.")
    return latest


class SLAMPostProcessor:
    def __init__(self, run_dir: Path, config: SLAMConfig = DEFAULT_CONFIG):
        self.run_dir = run_dir
        self.config = config
        self.config.validate()

    def process(self) -> SLAMRunResult:
        session = self._load_session()
        velocities = self._load_velocities()
        initial_pose = self._load_initial_pose()

        result = self._run_slam(session, velocities, initial_pose)
        if not result.trajectory:
            raise RuntimeError("No SLAM output produced.")

        self._write_outputs(result)
        return result

    def _load_session(self) -> dict[str, Any]:
        path = self.run_dir / "session.json"
        if not path.exists():
            raise FileNotFoundError(f"session.json not found in {self.run_dir}")
        with path.open() as f:
            return json.load(f)

    def _load_velocities(self) -> pd.DataFrame:
        path = self.run_dir / "ekf_result.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"ekf_result.csv not found in {self.run_dir}. "
                "Run ekf_post_processor.py first."
            )

        df = pd.read_csv(path)
        required_cols = {"time_s", "ekf_vx", "ekf_vy", "ekf_wz"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"ekf_result.csv missing required columns: {sorted(missing)}")

        velocities = df.rename(
            columns={"ekf_vx": "vx", "ekf_vy": "vy", "ekf_wz": "wz"}
        )[["time_s", "vx", "vy", "wz"]]
        velocities = velocities.sort_values("time_s")
        velocities = velocities.drop_duplicates("time_s", keep="last")
        velocities = velocities.reset_index(drop=True)
        if velocities.empty:
            raise ValueError("ekf_result.csv has no velocity samples")
        return velocities

    def _load_initial_pose(self) -> tuple[float, float, float]:
        path = self.run_dir / "groundtruth.csv"
        if not path.exists():
            raise FileNotFoundError(f"groundtruth.csv not found in {self.run_dir}")

        df = pd.read_csv(path)
        required_cols = {"true_x", "true_y", "true_theta"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"groundtruth.csv missing required columns: {sorted(missing)}")
        if df.empty:
            raise ValueError("groundtruth.csv is empty")

        row = df.iloc[0]
        return (
            float(row["true_x"]),
            float(row["true_y"]),
            float(row["true_theta"]),
        )

    def _run_slam(
        self,
        session: dict[str, Any],
        velocities: pd.DataFrame,
        initial_pose: tuple[float, float, float],
    ) -> SLAMRunResult:
        landmark_frames = self._landmark_frames(session)
        slam = self._create_slam(session, initial_pose)

        vel_times = velocities["time_s"].values
        vel_vx = velocities["vx"].values
        vel_vy = velocities["vy"].values
        vel_wz = velocities["wz"].values

        landmark_idx = 0
        trajectory: list[dict[str, Any]] = []
        resample_events: list[dict[str, Any]] = []
        particle_pose_snapshots: list[dict[str, Any]] = []
        previous_t = None
        previous_u = None
        snapshot_id = 0
        next_particle_pose_t = self._first_particle_snapshot_time(vel_times)

        def collect_observations_until(t: float) -> tuple[list[Any], bool]:
            nonlocal landmark_idx
            observations = []
            has_landmark_frame = False
            while (
                landmark_idx < len(landmark_frames)
                and float(landmark_frames[landmark_idx]["t"]) <= t
            ):
                has_landmark_frame = True
                observations.extend(landmark_frames[landmark_idx].get("observations", []))
                landmark_idx += 1
            return observations, has_landmark_frame

        for i, t_raw in enumerate(vel_times):
            t = float(t_raw)
            current_u = (float(vel_vx[i]), float(vel_vy[i]), float(vel_wz[i]))

            if previous_t is None:
                dt = 0.0
                u = (0.0, 0.0, 0.0)
            else:
                dt = t - previous_t
                if dt <= 0.0:
                    previous_u = current_u
                    continue
                u = previous_u

            observations, has_landmark_frame = collect_observations_until(t)
            n_resamples_before = slam.n_resamples
            slam.update(
                u,
                observations,
                dt,
                apply_missed_detection=has_landmark_frame,
            )
            did_resample = slam.n_resamples > n_resamples_before

            est = slam.get_estimation()
            pose_cov = est.pose_cov
            trajectory.append({
                "t": round(t, 4),
                "slam_x": round(float(est.pose[0]), 4),
                "slam_y": round(float(est.pose[1]), 4),
                "slam_theta": round(float(est.pose[2]), 6),
                "pose_cov_xx": round(float(pose_cov[0, 0]), 8),
                "pose_cov_xy": round(float(pose_cov[0, 1]), 8),
                "pose_cov_yy": round(float(pose_cov[1, 1]), 8),
                "n_resamples": int(slam.n_resamples),
                "resampled": int(did_resample),
            })

            if did_resample:
                resample_events.append({
                    "t": round(t, 4),
                    "slam_x": round(float(est.pose[0]), 4),
                    "slam_y": round(float(est.pose[1]), 4),
                    "slam_theta": round(float(est.pose[2]), 6),
                    "n_resamples": int(slam.n_resamples),
                })

            if next_particle_pose_t is not None and t >= next_particle_pose_t:
                particle_pose_snapshots.extend(
                    self._snapshot_particle_poses(slam, t, snapshot_id)
                )
                snapshot_id += 1
                while t >= next_particle_pose_t:
                    next_particle_pose_t += self.config.particle_pose_interval_s

            previous_t = t
            previous_u = current_u

        landmark_map = self._landmark_map(slam)
        return SLAMRunResult(
            trajectory=trajectory,
            landmark_map=landmark_map,
            resample_events=resample_events,
            particle_pose_snapshots=particle_pose_snapshots,
        )

    def _landmark_frames(self, session: dict[str, Any]) -> list[dict[str, Any]]:
        frames = session.get("sensor_logs", {}).get("landmarks", [])
        if not frames:
            raise ValueError(
                "No landmark observations found in session.json. "
                "Run the simulation with the landmark sensor active."
            )
        return sorted(frames, key=lambda frame: float(frame["t"]))

    def _create_slam(
        self,
        session: dict[str, Any],
        initial_pose: tuple[float, float, float],
    ) -> Any:
        slam_kwargs = self._landmark_sensor_config(session)
        slam_kwargs.update(SLAM_PARAMS_BY_BACKEND[self.config.backend])

        if self.config.backend is SlamBackend.KNOWN:
            return FastSLAM(
                n_landmarks=self._n_landmarks(session),
                n_particles=self.config.n_particles,
                initial_pose=initial_pose,
                **slam_kwargs,
            )

        return FastSLAMUDA(
            n_particles=self.config.n_particles,
            initial_pose=initial_pose,
            **slam_kwargs,
        )

    @staticmethod
    def _landmark_sensor_config(session: dict[str, Any]) -> dict[str, float]:
        cfg = session.get("meta", {}).get("landmark_sensor") or {}
        return {
            "sensor_max_range": float(cfg.get("max_range", 15.0)),
            "sensor_fov": float(cfg.get("fov", np.pi)),
        }

    @staticmethod
    def _n_landmarks(session: dict[str, Any]) -> int:
        n_landmarks = session.get("meta", {}).get("n_landmarks")
        if n_landmarks is not None:
            return int(n_landmarks)

        max_id = -1
        for frame in session.get("sensor_logs", {}).get("landmarks", []):
            for obs in frame.get("observations", []):
                if len(obs) >= 1:
                    max_id = max(max_id, int(obs[0]))
        if max_id >= 0:
            return max_id + 1

        raise ValueError("Could not determine n_landmarks from session.json")

    def _first_particle_snapshot_time(self, vel_times: np.ndarray) -> float | None:
        if self.config.particle_pose_interval_s <= 0.0:
            return None
        return float(vel_times[0]) + self.config.particle_pose_interval_s

    @staticmethod
    def _snapshot_particle_poses(
        slam: Any,
        t: float,
        snapshot_id: int,
    ) -> list[dict[str, Any]]:
        poses, weights, best_idx = slam.get_particle_pose_cloud()
        rows = []
        for particle_id, pose in enumerate(poses):
            rows.append({
                "t": round(t, 4),
                "snapshot_id": int(snapshot_id),
                "particle_id": int(particle_id),
                "particle_x": round(float(pose[0]), 4),
                "particle_y": round(float(pose[1]), 4),
                "particle_theta": round(float(pose[2]), 6),
                "particle_weight": round(float(weights[particle_id]), 12),
                "is_best": int(particle_id == best_idx),
            })
        return rows

    @staticmethod
    def _landmark_map(slam: Any) -> dict[int, dict[str, float]]:
        est = slam.get_estimation()
        landmark_map = {}
        for lm_id, mu in est.landmark_means.items():
            cov = est.landmark_covs[lm_id]
            landmark_map[int(lm_id)] = {
                "est_x": round(float(mu[0]), 4),
                "est_y": round(float(mu[1]), 4),
                "cov_xx": round(float(cov[0, 0]), 6),
                "cov_yy": round(float(cov[1, 1]), 6),
            }
        return landmark_map

    def _write_outputs(self, result: SLAMRunResult) -> None:
        self._write_slam_result(result.trajectory)
        self._write_slam_landmarks(result.landmark_map)
        self._write_slam_resamples(result.resample_events)
        self._write_slam_particle_poses(result.particle_pose_snapshots)

    def _write_slam_result(self, trajectory: list[dict[str, Any]]) -> Path:
        path = self.run_dir / "slam_result.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "time_s",
                "slam_x",
                "slam_y",
                "slam_theta",
                "pose_cov_xx",
                "pose_cov_xy",
                "pose_cov_yy",
                "n_resamples",
                "resampled",
            ])
            for row in trajectory:
                writer.writerow([
                    row["t"],
                    row["slam_x"],
                    row["slam_y"],
                    row["slam_theta"],
                    row["pose_cov_xx"],
                    row["pose_cov_xy"],
                    row["pose_cov_yy"],
                    row["n_resamples"],
                    row["resampled"],
                ])
        return path

    def _write_slam_landmarks(self, landmark_map: dict[int, dict[str, float]]) -> Path:
        path = self.run_dir / "slam_landmarks.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["landmark_id", "est_x", "est_y", "cov_xx", "cov_yy"])
            for lm_id, vals in sorted(landmark_map.items()):
                writer.writerow([
                    lm_id,
                    vals["est_x"],
                    vals["est_y"],
                    vals["cov_xx"],
                    vals["cov_yy"],
                ])
        return path

    def _write_slam_resamples(self, resample_events: list[dict[str, Any]]) -> Path:
        path = self.run_dir / "slam_resamples.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "slam_x", "slam_y", "slam_theta", "n_resamples"])
            for row in resample_events:
                writer.writerow([
                    row["t"],
                    row["slam_x"],
                    row["slam_y"],
                    row["slam_theta"],
                    row["n_resamples"],
                ])
        return path

    def _write_slam_particle_poses(
        self,
        particle_pose_snapshots: list[dict[str, Any]],
    ) -> Path:
        path = self.run_dir / "slam_particle_poses.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "time_s",
                "snapshot_id",
                "particle_id",
                "particle_x",
                "particle_y",
                "particle_theta",
                "particle_weight",
                "is_best",
            ])
            for row in particle_pose_snapshots:
                writer.writerow([
                    row["t"],
                    row["snapshot_id"],
                    row["particle_id"],
                    row["particle_x"],
                    row["particle_y"],
                    row["particle_theta"],
                    row["particle_weight"],
                    row["is_best"],
                ])
        return path


def print_summary(run_dir: Path) -> None:
    print("\n  View SLAM results with:")
    print(f"    streamlit run analyze_slam.py -- {run_dir}")
    print()


def main() -> None:
    args = parse_args()
    config = SLAMConfig(backend=SlamBackend(args.backend))
    run_dir = resolve_run_dir(args.run_dir)

    print(f"\n[slam_pp] Processing run: {run_dir}")
    SLAMPostProcessor(run_dir, config).process()
    print_summary(run_dir)


if __name__ == "__main__":
    main()
