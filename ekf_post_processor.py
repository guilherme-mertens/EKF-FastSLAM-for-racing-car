"""
EKF post-processor: replay the Extended Kalman Filter from a saved session.

Reads:
  session.json - sensor logs and control inputs

Writes:
  ekf_result.csv - EKF states, wheel encoder diagnostics, and covariance diagonal

Usage:
    python ekf_post_processor.py
    python ekf_post_processor.py data/slam_20240101_120000
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.estimation.extended_kalman_filter import ExtendedKalmanFilter, StateVector, WHEELS
from src.supervisor import get_latest_run_dir


EVENT_PRIORITY = {
    "imu_accel": 0,
    "imu_gyro": 0,
    "gps": 0,
    "wheel_encoder": 0,
    "control": 1,
}
P_STATE_KEYS = ("vx", "vy", "wz", "ax", "ay", "sr_fl", "sr_fr", "sr_rl", "sr_rr")
P_DIAG_COLUMNS = [f"P_{state}_{state}" for state in P_STATE_KEYS]
WHEEL_RESULT_KEYS = ("wheel_omega", "wheel_omega_pred", "wheel_innovation")
WHEEL_RESULT_COLUMNS = [
    f"{key}_{wheel.lower()}"
    for key in WHEEL_RESULT_KEYS
    for wheel in WHEELS
]

Event = dict[str, Any]
EKFRow = dict[str, Any]
WheelValues = dict[str, float]


@dataclass
class EKFRunResult:
    rows: list[EKFRow]
    output_path: Path | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EKF post-processor")
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="Path to run directory (default: latest run in data/)",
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


class EKFPostProcessor:
    """Replay saved session data through the EKF and write the CSV result."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir

    def process(self) -> EKFRunResult:
        """Load the session, replay all events through the EKF, and write output."""
        session = self._load_session()
        rows = self._run_ekf(session)
        if not rows:
            raise RuntimeError("No EKF events found to process.")

        output_path = self._write_result(rows)
        return EKFRunResult(rows=rows, output_path=output_path)

    def _load_session(self) -> dict[str, Any]:
        path = self.run_dir / "session.json"
        if not path.exists():
            raise FileNotFoundError(f"session.json not found in {self.run_dir}")

        with path.open() as f:
            return json.load(f)

    def _build_event_stream(self, session: dict[str, Any]) -> list[Event]:
        """Merge sensor and control logs into the exact replay order used by the EKF."""
        events: list[Event] = []
        events.extend(self._control_events(session))
        events.extend(self._imu_events(session))
        events.extend(self._gps_events(session))
        events.extend(self._wheel_encoder_events(session))
        events.sort(key=lambda event: (event["t"], EVENT_PRIORITY.get(event["type"], 1)))
        return events

    @staticmethod
    def _control_events(session: dict[str, Any]) -> list[Event]:
        return [
            {
                "type": "control",
                "t": entry["t"],
                "torques": entry["torques"],
                "steering": entry["steering"],
            }
            for entry in session.get("control_log", [])
        ]

    @staticmethod
    def _imu_events(session: dict[str, Any]) -> list[Event]:
        events: list[Event] = []
        for entry in session["sensor_logs"].get("imu", []):
            t = float(entry["t"])
            data = entry["data"]
            linear_acceleration = data.get("linear_acceleration", [0.0, 0.0, 0.0])
            angular_velocity = data.get("angular_velocity", [0.0, 0.0, 0.0])
            events.append({
                "type": "imu_accel",
                "t": t,
                "ax": float(linear_acceleration[0]),
                "ay": float(linear_acceleration[1]),
            })
            events.append({
                "type": "imu_gyro",
                "t": t,
                "wz": float(angular_velocity[2]),
            })
        return events

    @staticmethod
    def _gps_events(session: dict[str, Any]) -> list[Event]:
        events: list[Event] = []
        for entry in session["sensor_logs"].get("gps", []):
            t = float(entry["t"])
            velocity = entry["data"].get("velocity", [0.0, 0.0, 0.0])
            events.append({
                "type": "gps",
                "t": t,
                "vx": float(velocity[0]),
                "vy": float(velocity[1]),
            })
        return events

    @staticmethod
    def _wheel_encoder_events(session: dict[str, Any]) -> list[Event]:
        events: list[Event] = []
        for wheel in WHEELS:
            key = f"wheel_encoder_{wheel}"
            for entry in session["sensor_logs"].get(key, []):
                events.append({
                    "type": "wheel_encoder",
                    "t": float(entry["t"]),
                    "wheel": wheel,
                    "omega": float(entry["data"].get("angular_velocity", 0.0)),
                })
        return events

    def _run_ekf(self, session: dict[str, Any]) -> list[EKFRow]:
        """Apply each replay event to a fresh EKF and collect rows for the CSV."""
        vehicle_params = session.get("meta", {}).get("vehicle_params", {})
        ekf = ExtendedKalmanFilter(vehicle_params=vehicle_params)
        events = self._build_event_stream(session)
        rows: list[EKFRow] = []
        wheel_buffer: dict[str, float | None] = {wheel: None for wheel in WHEELS}
        wheel_buffer_time: dict[str, float | None] = {wheel: None for wheel in WHEELS}

        for event in events:
            event_type = event["type"]
            t = event["t"]

            if event_type == "control":
                ekf.set_control_input(
                    np.array(event["torques"]),
                    float(event["steering"]),
                    t,
                )
                self._append_row(rows, ekf, t, event_type)

            elif event_type == "imu_accel":
                ekf.update_imu_accel(np.array([event["ax"], event["ay"]]), t)
                self._append_row(rows, ekf, t, event_type)

            elif event_type == "imu_gyro":
                ekf.update_imu_gyro(float(event["wz"]), t)
                self._append_row(rows, ekf, t, event_type)

            elif event_type == "gps":
                ekf.update_gps(np.array([event["vx"], event["vy"]]), t)
                self._append_row(rows, ekf, t, event_type)

            elif event_type == "wheel_encoder":
                self._buffer_wheel_encoder(
                    rows,
                    ekf,
                    event,
                    wheel_buffer,
                    wheel_buffer_time,
                )

        rows.sort(key=lambda row: row["t"])
        return rows

    def _buffer_wheel_encoder(
        self,
        rows: list[EKFRow],
        ekf: ExtendedKalmanFilter,
        event: Event,
        wheel_buffer: dict[str, float | None],
        wheel_buffer_time: dict[str, float | None],
    ) -> None:
        wheel = event["wheel"]
        wheel_buffer[wheel] = float(event["omega"])
        wheel_buffer_time[wheel] = event["t"]

        if any(value is None for value in wheel_buffer.values()):
            return

        measurements = {wheel_id: float(wheel_buffer[wheel_id]) for wheel_id in WHEELS}
        measurement_t = max(float(wheel_buffer_time[wheel_id]) for wheel_id in WHEELS)
        for wheel_id in WHEELS:
            wheel_buffer[wheel_id] = None
            wheel_buffer_time[wheel_id] = None

        wheel_omega_preds, wheel_innovations = ekf.update_wheel_encoders(
            measurements,
            measurement_t,
        )
        self._append_row(
            rows,
            ekf,
            measurement_t,
            "wheel_encoders",
            wheel_omegas=measurements,
            wheel_omega_preds=wheel_omega_preds,
            wheel_innovations=wheel_innovations,
        )

    @staticmethod
    def _append_row(
        rows: list[EKFRow],
        ekf: ExtendedKalmanFilter,
        t: float,
        event: str,
        wheel_omegas: WheelValues | None = None,
        wheel_omega_preds: WheelValues | None = None,
        wheel_innovations: WheelValues | None = None,
    ) -> None:
        state = ekf.get_state()
        record_t = ekf.get_time()
        rows.append({
            "t": t if record_t is None else record_t,
            "event": event,
            "wheel_omegas": wheel_omegas or {},
            "wheel_omega_preds": wheel_omega_preds or {},
            "wheel_innovations": wheel_innovations or {},
            "ekf_vx": float(state[StateVector.Vx]),
            "ekf_vy": float(state[StateVector.Vy]),
            "ekf_wz": float(state[StateVector.W]),
            "ekf_ax": float(state[StateVector.Ax]),
            "ekf_ay": float(state[StateVector.Ay]),
            "ekf_sr_fl": float(state[StateVector.SR_FL]),
            "ekf_sr_fr": float(state[StateVector.SR_FR]),
            "ekf_sr_rl": float(state[StateVector.SR_RL]),
            "ekf_sr_rr": float(state[StateVector.SR_RR]),
            "covariance_diag": np.diag(ekf.get_covariance()).copy(),
        })

    def _write_result(self, rows: list[EKFRow]) -> Path:
        path = self.run_dir / "ekf_result.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "time_s",
                "event",
                *WHEEL_RESULT_COLUMNS,
                "ekf_vx",
                "ekf_vy",
                "ekf_wz",
                "ekf_ax",
                "ekf_ay",
                "ekf_sr_fl",
                "ekf_sr_fr",
                "ekf_sr_rl",
                "ekf_sr_rr",
                *P_DIAG_COLUMNS,
            ])
            for row in rows:
                writer.writerow(self._csv_row(row))
        return path

    @staticmethod
    def _csv_row(row: EKFRow) -> list[Any]:
        wheel_omegas = row.get("wheel_omegas", {})
        wheel_omega_preds = row.get("wheel_omega_preds", {})
        wheel_innovations = row.get("wheel_innovations", {})
        covariance_diag = np.asarray(row["covariance_diag"], dtype=float)

        return [
            round(row["t"], 4),
            row["event"],
            *EKFPostProcessor._wheel_columns(wheel_omegas),
            *EKFPostProcessor._wheel_columns(wheel_omega_preds),
            *EKFPostProcessor._wheel_columns(wheel_innovations),
            round(row["ekf_vx"], 4),
            round(row["ekf_vy"], 4),
            round(row["ekf_wz"], 6),
            round(row["ekf_ax"], 4),
            round(row["ekf_ay"], 4),
            round(row["ekf_sr_fl"], 6),
            round(row["ekf_sr_fr"], 6),
            round(row["ekf_sr_rl"], 6),
            round(row["ekf_sr_rr"], 6),
            *[round(float(value), 12) for value in covariance_diag],
        ]

    @staticmethod
    def _wheel_columns(values: dict[str, Any]) -> list[Any]:
        return [
            round(float(values.get(wheel, "")), 6) if wheel in values else ""
            for wheel in WHEELS
        ]


def print_summary(run_dir: Path) -> None:
    print("\n  View EKF predictions with:")
    print(f"    streamlit run analyze_ekf.py -- {run_dir}")
    print()


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args.run_dir)

    print(f"\n[post_processor] Processing run: {run_dir}")
    EKFPostProcessor(run_dir).process()
    print_summary(run_dir)


if __name__ == "__main__":
    main()
