"""
Supervisor — data recorder for the SLAM simulation.

Writes per-run data inside  data/slam_<YYYYMMDD_HHMMSS>/ :

  groundtruth.csv   — gt_hz: time, body states, slip×4,
                      wheel omega×4, wheel longitudinal speed×4, R*omega×4

Control inputs (torques + steering sampled at gt_hz) are accumulated in
self._control_log and written to session.json by main.py at shutdown.

A "latest" marker is kept so offline analyzers can find the most recent run.
"""

import csv
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import logging

logger = logging.getLogger(__name__)

# Root of the project (one level above src/)
_PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = _PROJECT_ROOT / "data"
_LATEST_FILE = DATA_DIR / "latest.txt"


# ---------- public helper ----------

def get_latest_run_dir() -> Optional[Path]:
    """Return the Path of the most recent run directory, or None."""
    if _LATEST_FILE.exists():
        candidate = Path(_LATEST_FILE.read_text().strip())
        if candidate.exists():
            return candidate
    # Fallback: newest directory matching the naming convention
    runs = sorted(DATA_DIR.glob("slam_*"), key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


# ---------- Supervisor thread ----------

class Supervisor(threading.Thread):
    """
    Collects simulation data and persists it to groundtruth.csv at gt_hz.
    """

    def __init__(
        self,
        broker,
        vehicle,
        gt_hz: float = 150.0,
    ):
        super().__init__(name="Supervisor", daemon=True)
        self._vehicle = vehicle
        self._gt_dt = 1.0 / gt_hz
        self._running = False
        self._start_time: float = 0.0

        # Control inputs collected at gt_hz — exposed via get_control_log()
        self._control_log: list = []
        self._control_lock = threading.Lock()

        # Create run directory
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_dir = DATA_DIR / f"slam_{ts}"
        self._run_dir.mkdir(parents=True, exist_ok=True)

        # Record as latest
        _LATEST_FILE.write_text(str(self._run_dir))

        # ── groundtruth.csv (gt_hz, ground-truth states only) ─────────────────
        self._gt_path = self._run_dir / "groundtruth.csv"
        self._gt_file = open(self._gt_path, "w", newline="", buffering=1)
        self._gt_writer = csv.writer(self._gt_file)
        self._gt_writer.writerow([
            "time_s",
            "true_x", "true_y", "true_theta",
            "true_vx", "true_vy", "true_wz", "true_ax", "true_ay",
            "true_sr_fl", "true_sr_fr", "true_sr_rl", "true_sr_rr",
            "true_omega_fl", "true_omega_fr", "true_omega_rl", "true_omega_rr",
            "true_vwx_fl", "true_vwx_fr", "true_vwx_rl", "true_vwx_rr",
            "true_r_omega_fl", "true_r_omega_fr", "true_r_omega_rl", "true_r_omega_rr",
        ])

        # Landmark observations log — appended by broker callback
        self._landmark_log: list = []
        self._landmark_lock = threading.Lock()

        # ── broker subscriptions ──────────────────────────────────────────────
        broker.subscribe("sensors/landmarks", self._on_landmarks)

        logger.info(f"Supervisor ready — saving to {self._run_dir}")

    # ---------- broker callbacks ----------

    def _on_landmarks(self, msg: dict) -> None:
        if not self._running:
            return
        t = self._message_time_s(msg)
        observations = msg.get("observations", [])
        with self._landmark_lock:
            self._landmark_log.append({"t": round(t, 4), "observations": observations})

    # ---------- wheel kinematics / slip-ratio helpers ----------

    def _compute_true_wheel_kinematics(self, state, true_vx, true_vy, true_wz):
        """Return true wheel omega, wheel-frame longitudinal speed, and R*omega."""
        p = self._vehicle.params
        delta = float(state[2])
        cos_d = math.cos(delta)
        sin_d = math.sin(delta)

        omega = {
            "fl": float(state[23]),
            "fr": float(state[24]),
            "rl": float(state[25]),
            "rr": float(state[26]),
        }
        vwx = {
            "fl": max(0.0, (true_vx - 0.5 * p.T_f * true_wz) * cos_d + (true_vy + p.a * true_wz) * sin_d),
            "fr": max(0.0, (true_vx + 0.5 * p.T_f * true_wz) * cos_d + (true_vy + p.a * true_wz) * sin_d),
            "rl": max(0.0, true_vx - 0.5 * p.T_r * true_wz),
            "rr": max(0.0, true_vx + 0.5 * p.T_r * true_wz),
        }
        r_omega = {wid: p.R_w * omega[wid] for wid in omega}
        return omega, vwx, r_omega

    def _compute_slip_ratios_from_wheel_kinematics(self, true_vx: float, vwx: dict, r_omega: dict):
        """Compute slip ratios from wheel-frame speed and rolling speed."""
        low_velocity_threshold = getattr(self._vehicle, "LOW_VELOCITY_THRESHOLD", 0.1)
        if abs(true_vx) < low_velocity_threshold:
            return 0.0, 0.0, 0.0, 0.0

        v_min = 0.1
        return (
            (r_omega["fl"] - vwx["fl"]) / max(vwx["fl"], v_min),
            (r_omega["fr"] - vwx["fr"]) / max(vwx["fr"], v_min),
            (r_omega["rl"] - vwx["rl"]) / max(vwx["rl"], v_min),
            (r_omega["rr"] - vwx["rr"]) / max(vwx["rr"], v_min),
        )

    def _torques_to_accel_cmd(self, torques) -> float:
        """Infer the constrained acceleration command represented by wheel torques."""
        p = self._vehicle.params
        effective_mass = p.m + (4.0 * p.I_y_w) / (p.R_w ** 2)
        return float(sum(float(t) for t in torques) / (effective_mass * p.R_w))

    def _sim_time_s(self) -> float:
        get_sim_time = getattr(self._vehicle, "get_sim_time", None)
        if callable(get_sim_time):
            return float(get_sim_time())
        return time.time() - self._start_time

    def _message_time_s(self, msg: dict) -> float:
        """Convert a sensor timestamp to session-relative simulation seconds."""
        ts = msg.get("timestamp")
        if ts is None:
            return self._sim_time_s()
        return float(ts)

    # ---------- main loop ----------

    def run(self) -> None:
        """Runs at gt_hz — writes groundtruth.csv and accumulates control_log."""
        self._running = True
        self._start_time = time.time()

        while self._running:
            loop_start = time.time()
            get_state_with_time = getattr(self._vehicle, "get_state_with_time", None)
            if callable(get_state_with_time):
                state, t = get_state_with_time()
            else:
                state = self._vehicle.get_state()
                t = self._sim_time_s()
            true_x     = float(state[0])
            true_y     = float(state[1])
            true_theta = float(state[4])
            true_vx = float(state[3])
            true_vy = float(state[10])
            true_wz = float(state[5])

            accel   = self._vehicle.get_body_accelerations()
            true_ax = float(accel[0])
            true_ay = float(accel[1])

            omega, vwx, r_omega = self._compute_true_wheel_kinematics(
                state, true_vx, true_vy, true_wz
            )
            sr_fl, sr_fr, sr_rl, sr_rr = self._compute_slip_ratios_from_wheel_kinematics(
                true_vx, vwx, r_omega
            )

            self._gt_writer.writerow([
                round(t,          4),
                round(true_x,     4), round(true_y,     4), round(true_theta, 6),
                round(true_vx,    4), round(true_vy,    4), round(true_wz,    6),
                round(true_ax,    4), round(true_ay,    4),
                round(sr_fl,      6), round(sr_fr,      6),
                round(sr_rl,      6), round(sr_rr,      6),
                round(omega["fl"], 6), round(omega["fr"], 6),
                round(omega["rl"], 6), round(omega["rr"], 6),
                round(vwx["fl"], 6), round(vwx["fr"], 6),
                round(vwx["rl"], 6), round(vwx["rr"], 6),
                round(r_omega["fl"], 6), round(r_omega["fr"], 6),
                round(r_omega["rl"], 6), round(r_omega["rr"], 6),
            ])

            # Collect control inputs for session.json
            torques  = self._vehicle.get_motor_torques()
            steering = float(self._vehicle.get_steering_angle())
            accel_cmd = self._torques_to_accel_cmd(torques)
            with self._control_lock:
                self._control_log.append({
                    't': round(t, 4),
                    'torques': [round(float(torques[i]), 4) for i in range(4)],
                    'steering': round(steering, 6),
                    'accel_cmd': round(accel_cmd, 6),
                })

            elapsed   = time.time() - loop_start
            sleep_for = self._gt_dt - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    # ---------- public accessors ----------

    def get_run_dir(self) -> Path:
        """Return the directory where this session's data is stored."""
        return self._run_dir

    def get_control_log(self) -> list:
        """Return a copy of the control inputs log (torques + steering at gt_hz)."""
        with self._control_lock:
            return list(self._control_log)

    def get_landmark_log(self) -> list:
        """Return a copy of the landmark observations log."""
        with self._landmark_lock:
            return list(self._landmark_log)

    # ---------- shutdown ----------

    def stop(self) -> None:
        self._running = False
        self._gt_file.flush()
        self._gt_file.close()
        logger.info(f"Supervisor stopped — data saved to {self._run_dir}")
        logger.info("  Run: python ekf_post_processor.py")


# ---------- factory ----------

def setup_supervisor(
    broker,
    vehicle,
    gt_hz: float = 150.0,
) -> "Supervisor":
    """Create and return a Supervisor (not yet started)."""
    return Supervisor(
        broker=broker,
        vehicle=vehicle,
        gt_hz=gt_hz,
    )
