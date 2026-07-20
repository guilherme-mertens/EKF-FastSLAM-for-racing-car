"""
SLAM run analyzer — interactive Streamlit report.

Loads per-run data from  data/slam_<YYYYMMDD_HHMMSS>/  and shows it as a
Streamlit app, split into tabs (each tab repeats the control-input row and
has independent shared x-axis zoom):

  Velocities         — Vx, Vy, Wz: true (dashed), EKF update (solid),
                        EKF prediction from the correcting sensor (dotted)
  Accelerations      — Ax, Ay: same scheme
  Slip ratios        — true, EKF update, EKF prediction (wheel encoder)  [if available]
  Wheel angular vel. — true, sensor measurement, EKF prediction         [if available]
  EKF uncertainty    — one-sigma uncertainty from the covariance diagonal [if available]

Files read:
  groundtruth.csv  — always required
  ekf_result.csv   — optional (written by ekf_post_processor.py or main when live)
  session.json     — optional (GPS positions from sensor_logs)

Usage
-----
    streamlit run analyze_ekf.py                                   # latest run
    streamlit run analyze_ekf.py -- data/slam_20240101_120000
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Make sure src/ is importable when called from the project root
sys.path.insert(0, str(Path(__file__).parent))
from src.supervisor import get_latest_run_dir


# ── constants ─────────────────────────────────────────────────────────────────

WHEEL_COLORS = {
    "FL": "#1f77b4",   # blue
    "FR": "#ff7f0e",   # orange
    "RL": "#2ca02c",   # green
    "RR": "#d62728",   # red
}
WHEELS = ["FL", "FR", "RL", "RR"]
EKF_STATE_KEYS = ("vx", "vy", "wz", "ax", "ay", "sr_fl", "sr_fr", "sr_rl", "sr_rr")
P_DIAG_COLUMNS = [f"P_{state}_{state}" for state in EKF_STATE_KEYS]
WHEEL_RESULT_KEYS = ("wheel_omega", "wheel_omega_pred", "wheel_innovation")
GT_MATCH_TOLERANCE_S = 0.05
ANALYZER_PLOT_DT_S = 0.010
AVG_ERROR_WIDTH = 2.6
AVG_ERROR_FALLBACK_COLOR = "#111827"
AVG_ERROR_COLORS = {
    "#ff7f0e": "#b45309",  # update orange -> darker amber
    "#d62728": "#be123c",  # prediction red -> darker rose
    "#2ca02c": "#047857",  # measurement green -> darker emerald
    "#17becf": "#0369a1",  # GPS slip cyan -> darker blue
    "#8c564b": "#7c2d12",  # gyro brown -> darker brown
    "#1f77b4": "#1d4ed8",  # blue -> darker blue
}


def _relative_event_time(entry: dict, start_time: float) -> float:
    """Return session-relative seconds for old wall-clock or new sim-time logs."""
    raw_t = float(entry.get("t", entry.get("data", {}).get("timestamp", 0.0)))
    if raw_t > 1e6:
        return raw_t - start_time
    return raw_t


def _downsample_by_time_bin(df: pd.DataFrame | None, dt_s: float) -> pd.DataFrame | None:
    """Keep the last row in each fixed-width time bin."""
    if df is None or df.empty or "time_s" not in df.columns or dt_s <= 0.0:
        return df

    original_rows = len(df)
    out = df.copy()
    time_s = pd.to_numeric(out["time_s"], errors="coerce")
    out = out.loc[time_s.notna()].copy()
    if out.empty:
        return out

    out["_plot_bin"] = np.floor(pd.to_numeric(out["time_s"], errors="coerce") / dt_s + 1e-9).astype(np.int64)
    out = (
        out.sort_values("time_s", kind="stable")
        .groupby("_plot_bin", sort=False, group_keys=False)
        .tail(1)
        .drop(columns="_plot_bin")
        .sort_values("time_s", kind="stable")
        .reset_index(drop=True)
    )
    out.attrs["plot_downsample"] = {
        "source_rows": original_rows,
        "plot_rows": len(out),
        "dt_s": dt_s,
    }
    return out


def _downsample_events_by_time_bin(df: pd.DataFrame | None, dt_s: float) -> pd.DataFrame | None:
    """Keep one row per event type, optional wheel, and fixed-width time bin."""
    if df is None or df.empty or "time_s" not in df.columns or dt_s <= 0.0:
        return df

    if "event" not in df.columns:
        return _downsample_by_time_bin(df, dt_s)

    original_rows = len(df)
    out = df.copy()
    time_s = pd.to_numeric(out["time_s"], errors="coerce")
    out = out.loc[time_s.notna()].copy()
    if out.empty:
        return out

    out["_plot_bin"] = np.floor(pd.to_numeric(out["time_s"], errors="coerce") / dt_s + 1e-9).astype(np.int64)
    out["_plot_event"] = out["event"].fillna("").astype(str)
    group_cols = ["_plot_event", "_plot_bin"]
    if "wheel" in out.columns:
        out["_plot_wheel"] = out["wheel"].fillna("").astype(str)
        group_cols.insert(1, "_plot_wheel")

    helper_cols = [c for c in ("_plot_event", "_plot_wheel", "_plot_bin") if c in out.columns]
    out = (
        out.sort_values("time_s", kind="stable")
        .groupby(group_cols, sort=False, group_keys=False)
        .tail(1)
        .drop(columns=helper_cols)
        .sort_values("time_s", kind="stable")
        .reset_index(drop=True)
    )
    out.attrs["plot_downsample"] = {
        "source_rows": original_rows,
        "plot_rows": len(out),
        "dt_s": dt_s,
    }
    return out


# ── locate run directory ──────────────────────────────────────────────────────

def resolve_run_dir() -> Path:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if not p.exists():
            sys.exit(f"[analyze] Path not found: {p}")
        return p

    run_dir = get_latest_run_dir()
    if run_dir is None:
        sys.exit(
            "[analyze] No run data found.\n"
            "         Run the simulation first (python main.py)."
        )
    return run_dir


# ── load data ─────────────────────────────────────────────────────────────────

def load(run_dir: Path):
    gt_path  = run_dir / "groundtruth.csv"
    ekf_path = run_dir / "ekf_result.csv"
    ses_path = run_dir / "session.json"

    if not gt_path.exists():
        sys.exit(f"[analyze] groundtruth.csv not found in {run_dir}")

    gt = _downsample_by_time_bin(pd.read_csv(gt_path), ANALYZER_PLOT_DT_S)

    ekf = None
    if ekf_path.exists() and ekf_path.stat().st_size > 50:
        ekf = pd.read_csv(ekf_path)
        ekf = ekf.sort_values("time_s", kind="stable").reset_index(drop=True)
        # Only consider EKF present if it has any non-zero vx
        if ekf["ekf_vx"].abs().max() == 0:
            ekf = None
        else:
            ekf = _downsample_events_by_time_bin(ekf, ANALYZER_PLOT_DT_S)

    gps = None
    imu_wz = None
    control = None
    vehicle_params = {}
    if ses_path.exists():
        with open(ses_path) as f:
            session = json.load(f)
        start_t = session.get("meta", {}).get("start_time", 0.0)
        vehicle_params = session.get("meta", {}).get("vehicle_params", {})

        gps_log = session.get("sensor_logs", {}).get("gps", [])
        if gps_log:
            gps = pd.DataFrame([{
                "time_s": _relative_event_time(e, start_t),
                "gps_vx": float(e["data"]["velocity"][0]),
                "gps_vy": float(e["data"]["velocity"][1]),
                "gps_x":  float(e["data"]["position"][0]),
                "gps_y":  float(e["data"]["position"][1]),
            } for e in gps_log]).sort_values("time_s", kind="stable").reset_index(drop=True)
            gps = _downsample_by_time_bin(gps, ANALYZER_PLOT_DT_S)

        imu_log = session.get("sensor_logs", {}).get("imu", [])
        if imu_log:
            imu_wz = pd.DataFrame([{
                "time_s": _relative_event_time(e, start_t),
                "imu_wz": float(e["data"]["angular_velocity"][2]),
                "imu_ax": float(e["data"]["linear_acceleration"][0]),
                "imu_ay": float(e["data"]["linear_acceleration"][1]),
            } for e in imu_log]).sort_values("time_s", kind="stable").reset_index(drop=True)
            imu_wz = _downsample_by_time_bin(imu_wz, ANALYZER_PLOT_DT_S)

        control_log = session.get("control_log", [])
        if control_log:
            mass = float(vehicle_params.get("mass", 0.0) or 0.0)
            wheel_radius = float(vehicle_params.get("wheel_radius", 0.0) or 0.0)
            wheel_inertia = float(vehicle_params.get("wheel_inertia", 0.0) or 0.0)
            denom = None
            if mass > 0.0 and wheel_radius > 0.0:
                effective_mass = mass + (4.0 * wheel_inertia) / (wheel_radius ** 2)
                denom = effective_mass * wheel_radius

            rows = []
            for entry in control_log:
                torques = [float(v) for v in entry.get("torques", [0.0, 0.0, 0.0, 0.0])]
                torque_total = sum(torques)
                if "accel_cmd" in entry:
                    accel_cmd = float(entry["accel_cmd"])
                elif denom:
                    accel_cmd = torque_total / denom
                else:
                    accel_cmd = 0.0
                rows.append({
                    "time_s": _relative_event_time(entry, start_t),
                    "steering": float(entry.get("steering", 0.0)),
                    "accel_cmd": accel_cmd,
                    "torque_fl": torques[0],
                    "torque_fr": torques[1],
                    "torque_rl": torques[2],
                    "torque_rr": torques[3],
                    "torque_total": torque_total,
                })
            control = pd.DataFrame(rows).sort_values("time_s", kind="stable").reset_index(drop=True)
            control = _downsample_by_time_bin(control, ANALYZER_PLOT_DT_S)

    return gt, ekf, gps, imu_wz, control, vehicle_params


# ── plot ──────────────────────────────────────────────────────────────────────

def _scatter(x, y, name, color, dash=None, mode="lines", marker_size=4,
             legendgroup=None, legendgrouptitle=None, width=1.8,
             visible=True, opacity=None, showlegend=None):
    """Convenience wrapper for go.Scatter."""
    line = dict(color=color, width=width)
    if dash:
        line["dash"] = dash
    kwargs = dict(
        x=x, y=y, name=name,
        mode=mode,
        line=line if mode == "lines" else None,
        marker=dict(color=color, size=marker_size) if "markers" in mode else None,
        legendgroup=legendgroup,
        visible=visible,
        opacity=opacity,
        showlegend=showlegend,
    )
    if legendgrouptitle is not None:
        kwargs["legendgrouptitle"] = dict(text=legendgrouptitle)
    return go.Scatter(**{k: v for k, v in kwargs.items() if v is not None})


def _pred_trace(ekf, col, name, color, legendgroup, showlegend=None):
    """EKF prediction trace — state recorded at 'control' events, i.e. the
    propagated-forward state before any sensor correction is applied."""
    sub = ekf[ekf["event"] == "control"]
    if sub.empty or col not in sub.columns:
        return None
    return _scatter(sub["time_s"], sub[col], name, color,
                     dash="dot", width=1.0, legendgroup=legendgroup,
                     showlegend=showlegend)


def _event_rows(ekf, event):
    """EKF rows recorded right after a specific sensor's correction ran."""
    sub = ekf[ekf["event"] == event]
    return sub if not sub.empty else None


def _aligned_abs_error(source, gt, value_col, true_col):
    """Absolute error for a plotted series, aligned to nearest ground truth."""
    if source is None or source.empty or value_col not in source.columns or true_col not in gt.columns:
        return None

    values = source[["time_s", value_col]].copy()
    values[value_col] = pd.to_numeric(values[value_col], errors="coerce")
    values = values.dropna(subset=["time_s", value_col]).sort_values("time_s")

    truth = gt[["time_s", true_col]].copy()
    truth[true_col] = pd.to_numeric(truth[true_col], errors="coerce")
    truth = truth.dropna(subset=["time_s", true_col]).sort_values("time_s")

    if values.empty or truth.empty:
        return None

    merged = pd.merge_asof(
        values,
        truth,
        on="time_s",
        direction="nearest",
        tolerance=GT_MATCH_TOLERANCE_S,
    ).dropna(subset=[value_col, true_col])
    if merged.empty:
        return None

    return pd.DataFrame({
        "time_s": merged["time_s"],
        "abs_error": (merged[value_col] - merged[true_col]).abs(),
    })


def _mean_abs_error(err):
    """Mean absolute error for finite samples."""
    finite = pd.to_numeric(err, errors="coerce")
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return None
    return float(finite.mean())


def _avg_label(name, mean_err, unit):
    suffix = f" {unit}" if unit else ""
    if mean_err is None:
        return f"Avg {name} (n/a)"
    return f"Avg {name} ({mean_err:.4f}{suffix})"


def _time_span(gt, fallback):
    """X span for horizontal average lines."""
    if gt is not None and not gt.empty and "time_s" in gt.columns:
        span = pd.to_numeric(gt["time_s"], errors="coerce").dropna()
        if not span.empty:
            return float(span.min()), float(span.max())
    span = pd.to_numeric(fallback, errors="coerce").dropna()
    if span.empty:
        return None
    return float(span.min()), float(span.max())


def _average_error_color(color):
    return AVG_ERROR_COLORS.get(str(color).lower(), color or AVG_ERROR_FALLBACK_COLOR)


def _add_average_error_line(fig, row, gt, err, name, color, legendgroup, unit,
                            legendgrouptitle=None, showlegend=None):
    mean_err = _mean_abs_error(err["abs_error"])
    span = _time_span(gt, err["time_s"])
    if mean_err is None or span is None:
        return

    fig.add_trace(_scatter(
        list(span), [mean_err, mean_err], _avg_label(name, mean_err, unit),
        _average_error_color(color), dash="dash", width=AVG_ERROR_WIDTH,
        legendgroup=legendgroup, legendgrouptitle=legendgrouptitle, opacity=1.0,
        showlegend=showlegend,
    ), row=row, col=2)


def _add_error_trace(fig, row, source, gt, value_col, true_col, name, color,
                     legendgroup, unit, dash=None, mode="lines", marker_size=4,
                     legendgrouptitle=None, width=1.2, opacity=None,
                     showlegend=None, avg_showlegend=None):
    err = _aligned_abs_error(source, gt, value_col, true_col)
    if err is None:
        return False

    fig.add_trace(_scatter(
        err["time_s"], err["abs_error"], name,
        color, dash=dash, mode="lines", marker_size=marker_size,
        legendgroup=legendgroup, legendgrouptitle=legendgrouptitle,
        width=width, opacity=opacity, showlegend=showlegend,
    ), row=row, col=2)
    _add_average_error_line(
        fig, row, gt, err, name, color, legendgroup, unit,
        legendgrouptitle=legendgrouptitle, showlegend=avg_showlegend,
    )
    return True


def _build_tab(sections, run_dir: Path, tab_name: str, has_error_col: bool, has_control: bool):
    """Build one Plotly figure (one row per section) for a single tab."""
    n_cols = 2 if (has_error_col or has_control) else 1
    n_rows = len(sections)
    shared_wheel_legend = tab_name in ("Slip Ratios", "Wheel Angular Velocity")
    specs = [[{}, {}] if n_cols == 2 else [{}]] * n_rows

    subplot_titles = []
    row_heights = []
    for title, err_title, height, *_ in sections:
        subplot_titles.append(title)
        if n_cols == 2:
            subplot_titles.append(err_title or "")
        row_heights.append(height)

    fig = make_subplots(
        rows=n_rows, cols=n_cols, shared_xaxes="all", specs=specs,
        subplot_titles=subplot_titles, vertical_spacing=0.05,
        horizontal_spacing=0.06, row_heights=row_heights,
        column_widths=[0.68, 0.32] if n_cols == 2 else None,
    )

    # One legend per row, vertically aligned with that row's own subplot —
    # otherwise Plotly puts a single legend at the top of the whole figure,
    # far from the traces it describes for every row but the first.
    per_row_legends = {}
    for i, (_, _, _, adder, ylabel, err_ylabel) in enumerate(sections, start=1):
        legend_key = "legend" if shared_wheel_legend or i == 1 else f"legend{i}"
        start_idx = len(fig.data)
        adder(fig, i)
        for tr in fig.data[start_idx:]:
            tr.legend = legend_key

        fig.update_yaxes(title_text=ylabel, row=i, col=1)
        if n_cols == 2 and err_ylabel:
            fig.update_yaxes(title_text=err_ylabel, row=i, col=2)

        if not shared_wheel_legend:
            domain = fig.get_subplot(row=i, col=1).yaxis.domain
            per_row_legends[legend_key] = dict(
                orientation="v", x=1.01, xanchor="left",
                y=domain[1], yanchor="top",
                tracegroupgap=4, font=dict(size=11), groupclick="toggleitem",
            )

    if shared_wheel_legend:
        per_row_legends["legend"] = dict(
            orientation="v", x=1.01, xanchor="left",
            y=1.0, yanchor="top",
            tracegroupgap=4, font=dict(size=11), groupclick="togglegroup",
        )

    for i in range(1, n_rows + 1):
        fig.update_xaxes(title_text="Time [s]", showticklabels=True, row=i, col=1)
        if n_cols == 2:
            fig.update_xaxes(title_text="Time [s]", showticklabels=True, row=i, col=2)

    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12))

    # Double the previous per-row scale (220 → 440) for taller graphs.
    total_height = int(sum(row_heights) / len(row_heights) * 440 * n_rows)
    total_height = max(total_height, 700)

    fig.update_layout(
        title=dict(text=f"{run_dir.name} — {tab_name}", font=dict(size=15)),
        height=total_height,
        hovermode="x unified",
        template="plotly_white",
        margin=dict(l=70, r=220, t=60, b=60),
        **per_row_legends,
    )
    return fig


def _wheel_vwx(vx, vy, r, delta, wheel: str, track_width: float, lf: float):
    """Longitudinal velocity at a wheel's contact point (wheel frame).
    Mirrors ExtendedKalmanFilter._wheel_vwx — same formula, sensor inputs."""
    cos_d, sin_d = np.cos(delta), np.sin(delta)
    if wheel == "FL":
        return (vx - r * track_width / 2) * cos_d + (vy + r * lf) * sin_d
    elif wheel == "FR":
        return (vx + r * track_width / 2) * cos_d + (vy + r * lf) * sin_d
    elif wheel == "RL":
        return vx - r * track_width / 2
    else:  # RR
        return vx + r * track_width / 2


def _wheel_result_column(key: str, wheel: str) -> str:
    return f"{key}_{wheel.lower()}"


def _wheel_encoder_rows(ekf: pd.DataFrame | None, wheel: str) -> pd.DataFrame | None:
    """Per-wheel encoder rows, supporting legacy single-wheel and new joint rows."""
    if ekf is None or "event" not in ekf.columns:
        return None

    frames = []
    if {"wheel", "wheel_omega"}.issubset(ekf.columns):
        legacy = ekf.loc[
            (ekf["event"] == "wheel_encoder") & (ekf["wheel"].astype(str) == wheel)
        ].copy()
        if not legacy.empty:
            frames.append(legacy)

    joint_cols = {
        key: _wheel_result_column(key, wheel)
        for key in WHEEL_RESULT_KEYS
        if _wheel_result_column(key, wheel) in ekf.columns
    }
    if joint_cols:
        joint = ekf.loc[ekf["event"] == "wheel_encoders"].copy()
        if not joint.empty:
            joint["wheel"] = wheel
            for key, col in joint_cols.items():
                joint[key] = joint[col]
            frames.append(joint)

    if not frames:
        return None

    out = pd.concat(frames, ignore_index=True, sort=False)
    for col in ("time_s", *WHEEL_RESULT_KEYS):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["time_s"]).sort_values("time_s", kind="stable").reset_index(drop=True)
    if out.empty:
        return None

    result_cols = [col for col in WHEEL_RESULT_KEYS if col in out.columns]
    if result_cols:
        out = out.dropna(subset=result_cols, how="all")
    return out if not out.empty else None


def _covariance_diag_rows(ekf: pd.DataFrame | None) -> pd.DataFrame | None:
    """Rows with EKF covariance diagonal terms."""
    if ekf is None:
        return None

    diag_cols = [col for col in P_DIAG_COLUMNS if col in ekf.columns]
    if not diag_cols:
        return None

    cov = ekf[["time_s", *diag_cols]].copy()
    cov["time_s"] = pd.to_numeric(cov["time_s"], errors="coerce")
    for col in diag_cols:
        cov[col] = pd.to_numeric(cov[col], errors="coerce")

    cov = cov.dropna(subset=["time_s"])
    cov = cov.dropna(subset=diag_cols, how="all")
    if cov.empty:
        return None
    return cov.sort_values("time_s", kind="stable").reset_index(drop=True)


def _sigma_from_variance(values) -> np.ndarray:
    variance = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return np.sqrt(np.clip(variance, 0.0, None))


def _build_uncertainty_tab(ekf: pd.DataFrame | None, run_dir: Path):
    cov = _covariance_diag_rows(ekf)
    if cov is None:
        return None

    groups = [
        ("Velocity and yaw", "1-sigma", [
            ("vx", "Vx [m/s]", "#1f77b4"),
            ("vy", "Vy [m/s]", "#ff7f0e"),
            ("wz", "Wz [rad/s]", "#2ca02c"),
        ]),
        ("Acceleration", "1-sigma", [
            ("ax", "Ax [m/s²]", "#1f77b4"),
            ("ay", "Ay [m/s²]", "#ff7f0e"),
        ]),
        ("Slip ratios", "1-sigma", [
            ("sr_fl", "SR_FL [-]", WHEEL_COLORS["FL"]),
            ("sr_fr", "SR_FR [-]", WHEEL_COLORS["FR"]),
            ("sr_rl", "SR_RL [-]", WHEEL_COLORS["RL"]),
            ("sr_rr", "SR_RR [-]", WHEEL_COLORS["RR"]),
        ]),
    ]
    groups = [
        (title, ylabel, series)
        for title, ylabel, series in groups
        if any(f"P_{state}_{state}" in cov.columns for state, _, _ in series)
    ]
    if not groups:
        return None

    fig = make_subplots(
        rows=len(groups), cols=1, shared_xaxes="all",
        subplot_titles=[title for title, _, _ in groups],
        vertical_spacing=0.07,
    )

    trace_count = 0
    for row, (_, ylabel, series) in enumerate(groups, start=1):
        for state, label, color in series:
            col = f"P_{state}_{state}"
            if col not in cov.columns:
                continue
            sigma = _sigma_from_variance(cov[col])
            if not np.isfinite(sigma).any():
                continue
            fig.add_trace(_scatter(
                cov["time_s"], sigma, label, color, width=1.6,
                legendgroup=state,
            ), row=row, col=1)
            trace_count += 1
        fig.update_yaxes(title_text=ylabel, row=row, col=1)
        fig.update_xaxes(title_text="Time [s]", showticklabels=True, row=row, col=1)

    if trace_count == 0:
        return None

    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12))

    fig.update_layout(
        title=dict(text=f"{run_dir.name} — EKF covariance diagonal", font=dict(size=15)),
        height=max(680, 280 * len(groups)),
        hovermode="x unified",
        template="plotly_white",
        margin=dict(l=70, r=180, t=70, b=60),
        legend=dict(
            orientation="v", x=1.01, xanchor="left", y=1.0, yanchor="top",
            font=dict(size=11), groupclick="toggleitem",
        ),
    )

    return "EKF Uncertainty", fig


def build_tabs(gt: pd.DataFrame, ekf: pd.DataFrame | None,
               gps: pd.DataFrame | None, imu_wz: pd.DataFrame | None,
               control: pd.DataFrame | None, run_dir: Path,
               vehicle_params: dict | None = None):
    """Return an ordered list of (tab_name, plotly Figure)."""
    vehicle_params = vehicle_params or {}
    has_ekf       = ekf is not None
    has_slip      = "true_sr_fl" in gt.columns
    has_error_col = has_ekf or gps is not None or imu_wz is not None
    has_control   = control is not None and not control.empty
    wheel_encoder_rows = {
        wid: _wheel_encoder_rows(ekf, wid) if has_ekf else None
        for wid in WHEELS
    }
    has_wheel_omega = (
        has_ekf and any(
            rows is not None
            and "wheel_omega" in rows.columns
            and rows["wheel_omega"].notna().any()
            for rows in wheel_encoder_rows.values()
        )
    )

    # Slip ratio computed straight from raw sensors (wheel encoder omega, GPS
    # vx/vy, gyro r, commanded steering delta) — sr = (omega*R - vwx) / vwx,
    # independent of the EKF state estimate.
    R  = vehicle_params.get("wheel_radius")
    E  = vehicle_params.get("track_width")
    lf = vehicle_params.get("lf")
    has_measured_slip = (
        has_wheel_omega and gps is not None and imu_wz is not None
        and control is not None and not control.empty
        and R and E and lf
    )
    measured_slip = {}
    if has_measured_slip:
        gps_sorted = gps[["time_s", "gps_vx", "gps_vy"]].sort_values("time_s")
        imu_sorted = imu_wz[["time_s", "imu_wz"]].sort_values("time_s")
        ctrl_sorted = control[["time_s", "steering"]].sort_values("time_s")
        for wid in WHEELS:
            sub = wheel_encoder_rows.get(wid)
            if sub is None or sub.empty or "wheel_omega" not in sub.columns:
                continue
            sub = sub[["time_s", "wheel_omega"]].dropna().sort_values("time_s")
            if sub.empty:
                continue
            m = pd.merge_asof(sub, gps_sorted, on="time_s", direction="backward")
            m = pd.merge_asof(m, imu_sorted, on="time_s", direction="backward")
            m = pd.merge_asof(m, ctrl_sorted, on="time_s", direction="backward")
            m = m.dropna(subset=["gps_vx", "gps_vy", "imu_wz", "steering"])
            if m.empty:
                continue
            vwx = _wheel_vwx(m["gps_vx"], m["gps_vy"], m["imu_wz"], m["steering"], wid, E, lf)
            sr = np.where(vwx.abs() > 0, (m["wheel_omega"] * R - vwx) / vwx, 0.0)
            measured_slip[wid] = pd.DataFrame({"time_s": m["time_s"], "sr": sr})

    prediction_rows = _event_rows(ekf, "control") if has_ekf else None

    t = gt["time_s"]

    # ── per-row trace adders ────────────────────────────────────────────────
    def add_control(fig, row):
        fig.add_trace(_scatter(
            control["time_s"], control["steering"], "Steering", "#9467bd",
            legendgroup="control", legendgrouptitle="Controls", width=1.4,
        ), row=row, col=1)
        fig.add_hline(y=0, line=dict(color="black", width=0.6, dash="dot"), row=row, col=1)

        for wid, col_name in (
            ("FL", "torque_fl"), ("FR", "torque_fr"),
            ("RL", "torque_rl"), ("RR", "torque_rr"),
        ):
            fig.add_trace(_scatter(
                control["time_s"], control[col_name], f"Torque {wid}",
                WHEEL_COLORS[wid], legendgroup="torque",
                legendgrouptitle="Wheel Torques", width=1.2,
            ), row=row, col=2)
        fig.add_hline(y=0, line=dict(color="black", width=0.6, dash="dot"), row=row, col=2)

    def add_vx(fig, row):
        upd_name = "Update Vx (GPS)"
        pred_name = "Prediction Vx"
        meas_name = "GPS Vx"
        fig.add_trace(_scatter(t, gt["true_vx"], "True Vx", "#1f77b4",
                               dash="dash", width=1.2,
                               legendgroup="vx", legendgrouptitle="Velocities"), row=row, col=1)
        upd = _event_rows(ekf, "gps") if has_ekf else None
        if has_ekf:
            if upd is not None:
                fig.add_trace(_scatter(upd["time_s"], upd["ekf_vx"], upd_name, "#ff7f0e",
                                       legendgroup="vx"), row=row, col=1)
            pred = _pred_trace(ekf, "ekf_vx", pred_name, "#d62728", "vx")
            if pred is not None:
                fig.add_trace(pred, row=row, col=1)
        if gps is not None:
            fig.add_trace(_scatter(gps["time_s"], gps["gps_vx"], meas_name, "#2ca02c",
                                   mode="markers", legendgroup="vx", opacity=0.7), row=row, col=1)
        if has_error_col:
            _add_error_trace(fig, row, upd, gt, "ekf_vx", "true_vx", upd_name, "#ff7f0e",
                             "err_vx", "m/s", legendgrouptitle="Vx absolute error")
            _add_error_trace(fig, row, prediction_rows, gt, "ekf_vx", "true_vx", pred_name, "#d62728",
                             "err_vx", "m/s", dash="dot", width=1.0,
                             legendgrouptitle="Vx absolute error")
            _add_error_trace(fig, row, gps, gt, "gps_vx", "true_vx", meas_name, "#2ca02c",
                             "err_vx", "m/s", mode="markers", opacity=0.7,
                             legendgrouptitle="Vx absolute error")

    def add_vy(fig, row):
        upd_name = "Update Vy (GPS)"
        pred_name = "Prediction Vy"
        meas_name = "GPS Vy"
        fig.add_trace(_scatter(t, gt["true_vy"], "True Vy", "#1f77b4",
                               dash="dash", width=1.2,
                               legendgroup="vy", legendgrouptitle="Lat. Velocity"), row=row, col=1)
        upd = _event_rows(ekf, "gps") if has_ekf else None
        if has_ekf:
            if upd is not None:
                fig.add_trace(_scatter(upd["time_s"], upd["ekf_vy"], upd_name, "#ff7f0e",
                                       legendgroup="vy"), row=row, col=1)
            pred = _pred_trace(ekf, "ekf_vy", pred_name, "#d62728", "vy")
            if pred is not None:
                fig.add_trace(pred, row=row, col=1)
        if gps is not None:
            fig.add_trace(_scatter(gps["time_s"], gps["gps_vy"], meas_name, "#2ca02c",
                                   mode="markers", legendgroup="vy", opacity=0.7), row=row, col=1)
        if has_error_col:
            _add_error_trace(fig, row, upd, gt, "ekf_vy", "true_vy", upd_name, "#ff7f0e",
                             "err_vy", "m/s", legendgrouptitle="Vy absolute error")
            _add_error_trace(fig, row, prediction_rows, gt, "ekf_vy", "true_vy", pred_name, "#d62728",
                             "err_vy", "m/s", dash="dot", width=1.0,
                             legendgrouptitle="Vy absolute error")
            _add_error_trace(fig, row, gps, gt, "gps_vy", "true_vy", meas_name, "#2ca02c",
                             "err_vy", "m/s", mode="markers", opacity=0.7,
                             legendgrouptitle="Vy absolute error")

    def add_wz(fig, row):
        upd_name = "Update Wz (IMU gyro)"
        pred_name = "Prediction Wz"
        meas_name = "IMU Wz"
        fig.add_trace(_scatter(t, gt["true_wz"], "True Wz", "#1f77b4",
                               dash="dash", width=1.2,
                               legendgroup="wz", legendgrouptitle="Yaw Rate"), row=row, col=1)
        if imu_wz is not None:
            fig.add_trace(_scatter(imu_wz["time_s"], imu_wz["imu_wz"], meas_name, "#2ca02c",
                                   mode="markers", legendgroup="wz", opacity=0.7), row=row, col=1)
        upd = _event_rows(ekf, "imu_gyro") if has_ekf else None
        if has_ekf:
            if upd is not None:
                fig.add_trace(_scatter(upd["time_s"], upd["ekf_wz"], upd_name, "#ff7f0e",
                                       legendgroup="wz"), row=row, col=1)
            pred = _pred_trace(ekf, "ekf_wz", pred_name, "#d62728", "wz")
            if pred is not None:
                fig.add_trace(pred, row=row, col=1)
        if has_error_col:
            _add_error_trace(fig, row, imu_wz, gt, "imu_wz", "true_wz", meas_name, "#2ca02c",
                             "err_wz", "rad/s", mode="markers", opacity=0.7,
                             legendgrouptitle="Wz absolute error")
            _add_error_trace(fig, row, upd, gt, "ekf_wz", "true_wz", upd_name, "#ff7f0e",
                             "err_wz", "rad/s", legendgrouptitle="Wz absolute error")
            _add_error_trace(fig, row, prediction_rows, gt, "ekf_wz", "true_wz", pred_name, "#d62728",
                             "err_wz", "rad/s", dash="dot", width=1.0,
                             legendgrouptitle="Wz absolute error")

    def add_ax(fig, row):
        upd_name = "Update Ax (IMU accel)"
        pred_name = "Prediction Ax"
        meas_name = "IMU Ax"
        fig.add_trace(_scatter(t, gt["true_ax"], "True Ax", "#1f77b4",
                               dash="dash", width=1.2,
                               legendgroup="ax", legendgrouptitle="Accelerations"), row=row, col=1)
        upd = _event_rows(ekf, "imu_accel") if has_ekf else None
        if has_ekf:
            if upd is not None:
                fig.add_trace(_scatter(upd["time_s"], upd["ekf_ax"], upd_name, "#ff7f0e",
                                       legendgroup="ax"), row=row, col=1)
            pred = _pred_trace(ekf, "ekf_ax", pred_name, "#d62728", "ax")
            if pred is not None:
                fig.add_trace(pred, row=row, col=1)
        if imu_wz is not None and "imu_ax" in imu_wz.columns:
            fig.add_trace(_scatter(imu_wz["time_s"], imu_wz["imu_ax"], meas_name, "#2ca02c",
                                   mode="markers", legendgroup="ax", opacity=0.7), row=row, col=1)
        if has_error_col:
            _add_error_trace(fig, row, upd, gt, "ekf_ax", "true_ax", upd_name, "#ff7f0e",
                             "err_ax", "m/s²", legendgrouptitle="Ax absolute error")
            _add_error_trace(fig, row, prediction_rows, gt, "ekf_ax", "true_ax", pred_name, "#d62728",
                             "err_ax", "m/s²", dash="dot", width=1.0,
                             legendgrouptitle="Ax absolute error")
            _add_error_trace(fig, row, imu_wz, gt, "imu_ax", "true_ax", meas_name, "#2ca02c",
                             "err_ax", "m/s²", mode="markers", opacity=0.7,
                             legendgrouptitle="Ax absolute error")

    def add_ay(fig, row):
        upd_name = "Update Ay (IMU accel)"
        pred_name = "Prediction Ay"
        meas_name = "IMU Ay"
        fig.add_trace(_scatter(t, gt["true_ay"], "True Ay", "#1f77b4",
                               dash="dash", width=1.2,
                               legendgroup="ay", legendgrouptitle="Accel Ay"), row=row, col=1)
        upd = _event_rows(ekf, "imu_accel") if has_ekf else None
        if has_ekf:
            if upd is not None:
                fig.add_trace(_scatter(upd["time_s"], upd["ekf_ay"], upd_name, "#ff7f0e",
                                       legendgroup="ay"), row=row, col=1)
            pred = _pred_trace(ekf, "ekf_ay", pred_name, "#d62728", "ay")
            if pred is not None:
                fig.add_trace(pred, row=row, col=1)
        if imu_wz is not None and "imu_ay" in imu_wz.columns:
            fig.add_trace(_scatter(imu_wz["time_s"], imu_wz["imu_ay"], meas_name, "#2ca02c",
                                   mode="markers", legendgroup="ay", opacity=0.7), row=row, col=1)
        if has_error_col:
            _add_error_trace(fig, row, upd, gt, "ekf_ay", "true_ay", upd_name, "#ff7f0e",
                             "err_ay", "m/s²", legendgrouptitle="Ay absolute error")
            _add_error_trace(fig, row, prediction_rows, gt, "ekf_ay", "true_ay", pred_name, "#d62728",
                             "err_ay", "m/s²", dash="dot", width=1.0,
                             legendgrouptitle="Ay absolute error")
            _add_error_trace(fig, row, imu_wz, gt, "imu_ay", "true_ay", meas_name, "#2ca02c",
                             "err_ay", "m/s²", mode="markers", opacity=0.7,
                             legendgrouptitle="Ay absolute error")

    def make_slip_adder(wid):
        col_lo = wid.lower()
        show_shared_legend = wid == WHEELS[0]
        ekf_col_name = f"ekf_sr_{col_lo}"
        legend_groups = {
            "truth": "sr_truth",
            "encoder": "sr_update_encoder",
            "prediction": "sr_prediction",
            "gps": "sr_update_gps",
            "gyro": "sr_update_gyro",
            "measured": "sr_measured",
        }
        error_legend_groups = {
            key: f"{group}_error"
            for key, group in legend_groups.items()
            if key != "truth"
        }
        upd = (
            wheel_encoder_rows.get(wid)
            if has_ekf and ekf_col_name in ekf.columns else None
        )
        # Same slip-ratio variable, just sampled at other sensors' update rows —
        # shows what the (shared) state estimate looked like right after a GPS
        # or gyro correction, not a different physical quantity.
        other_sensor_traces = []
        if has_ekf and ekf_col_name in ekf.columns:
            upd_gps = _event_rows(ekf, "gps")
            if upd_gps is not None:
                other_sensor_traces.append(("GPS", upd_gps, "#17becf"))
            upd_gyro = _event_rows(ekf, "imu_gyro")
            if upd_gyro is not None:
                other_sensor_traces.append(("Gyro", upd_gyro, "#8c564b"))

        def adder(fig, row):
            fig.add_trace(_scatter(
                t, gt[f"true_sr_{col_lo}"], "True", "#1f77b4",
                dash="dash", legendgroup=legend_groups["truth"], width=1.2,
                showlegend=show_shared_legend,
            ), row=row, col=1)
            if upd is not None and not upd.empty:
                fig.add_trace(_scatter(
                    upd["time_s"], upd[ekf_col_name], "Update (encoder)", "#ff7f0e",
                    width=1.4, legendgroup=legend_groups["encoder"],
                    showlegend=show_shared_legend,
                ), row=row, col=1)
            if has_ekf and ekf_col_name in ekf.columns:
                pred = _pred_trace(
                    ekf, ekf_col_name, "Prediction", "#d62728",
                    legend_groups["prediction"], showlegend=show_shared_legend,
                )
                if pred is not None:
                    fig.add_trace(pred, row=row, col=1)
            for sensor_name, sub, color in other_sensor_traces:
                group_key = sensor_name.lower()
                fig.add_trace(_scatter(
                    sub["time_s"], sub[ekf_col_name], f"Update ({sensor_name})", color,
                    width=1.0, opacity=0.6,
                    legendgroup=legend_groups[group_key],
                    showlegend=show_shared_legend,
                ), row=row, col=1)
            meas = measured_slip.get(wid)
            if meas is not None:
                fig.add_trace(_scatter(
                    meas["time_s"], meas["sr"], "Measured (sensor)", "#2ca02c",
                    mode="markers", marker_size=3, opacity=0.6,
                    legendgroup=legend_groups["measured"],
                    showlegend=show_shared_legend,
                ), row=row, col=1)
            fig.add_hline(y=0, line=dict(color="black", width=0.6, dash="dot"), row=row, col=1)
            if has_error_col:
                true_col_name = f"true_sr_{col_lo}"
                _add_error_trace(
                    fig, row, upd, gt, ekf_col_name, true_col_name,
                    "Error Update (encoder)", "#ff7f0e",
                    error_legend_groups["encoder"], "", width=1.4,
                    showlegend=show_shared_legend,
                    avg_showlegend=show_shared_legend,
                )
                _add_error_trace(
                    fig, row, prediction_rows, gt, ekf_col_name, true_col_name,
                    "Error Prediction", "#d62728",
                    error_legend_groups["prediction"], "", dash="dot", width=1.0,
                    showlegend=show_shared_legend,
                    avg_showlegend=show_shared_legend,
                )
                for sensor_name, sub, color in other_sensor_traces:
                    group_key = sensor_name.lower()
                    _add_error_trace(
                        fig, row, sub, gt, ekf_col_name, true_col_name,
                        f"Error Update ({sensor_name})", color,
                        error_legend_groups[group_key], "",
                        width=1.0, opacity=0.6,
                        showlegend=show_shared_legend,
                        avg_showlegend=show_shared_legend,
                    )
                if meas is not None:
                    _add_error_trace(
                        fig, row, meas, gt, "sr", true_col_name,
                        "Error Measured (sensor)", "#2ca02c",
                        error_legend_groups["measured"], "", mode="markers",
                        marker_size=3, opacity=0.6,
                        showlegend=show_shared_legend,
                        avg_showlegend=show_shared_legend,
                    )

        return adder

    def make_omega_adder(wid):
        col_lo = wid.lower()
        show_shared_legend = wid == WHEELS[0]
        legend_groups = {
            "truth": "omega_truth",
            "measured": "omega_measured",
            "prediction": "omega_prediction",
        }
        error_legend_groups = {
            key: f"{group}_error"
            for key, group in legend_groups.items()
            if key != "truth"
        }
        sub = wheel_encoder_rows.get(wid) if has_ekf else None

        def adder(fig, row):
            fig.add_trace(_scatter(
                t, gt[f"true_omega_{col_lo}"], "True omega", "#1f77b4",
                dash="dash", legendgroup=legend_groups["truth"], width=1.2,
                showlegend=show_shared_legend,
            ), row=row, col=1)
            if sub is not None and not sub.empty:
                fig.add_trace(_scatter(
                    sub["time_s"], sub["wheel_omega"], "Measured omega", "#2ca02c",
                    mode="markers", opacity=0.7,
                    legendgroup=legend_groups["measured"],
                    showlegend=show_shared_legend,
                ), row=row, col=1)
                fig.add_trace(_scatter(
                    sub["time_s"], sub["wheel_omega_pred"], "Prediction omega", "#d62728",
                    width=1.4, legendgroup=legend_groups["prediction"],
                    showlegend=show_shared_legend,
                ), row=row, col=1)
                if has_error_col:
                    true_col_name = f"true_omega_{col_lo}"
                    _add_error_trace(
                        fig, row, sub, gt, "wheel_omega", true_col_name,
                        "Error measured omega", "#2ca02c",
                        error_legend_groups["measured"], "rad/s",
                        mode="markers", opacity=0.7,
                        showlegend=show_shared_legend,
                        avg_showlegend=show_shared_legend,
                    )
                    _add_error_trace(
                        fig, row, sub, gt, "wheel_omega_pred", true_col_name,
                        "Error prediction omega", "#d62728",
                        error_legend_groups["prediction"], "rad/s",
                        width=1.4, showlegend=show_shared_legend,
                        avg_showlegend=show_shared_legend,
                    )

        return adder

    # ── section defs: (title, err_title, height, adder, ylabel, err_ylabel) ──
    sec_control = None
    if has_control:
        sec_control = ("Steering angle [rad]", "Wheel torques [N m]", 0.8,
                       add_control, "delta [rad]", "torque [N m]")

    sec_vx = ("Vx — Longitudinal velocity [m/s]", "|series − truth|  Vx  [m/s]", 1.2,
              add_vx, "Vx [m/s]", "|Δ| [m/s]")
    sec_vy = ("Vy — Lateral velocity [m/s]", "|series − truth|  Vy  [m/s]", 0.9,
              add_vy, "Vy [m/s]", "|Δ| [m/s]")
    sec_wz = ("Wz — Yaw rate [rad/s]", "|series − truth|  Wz  [rad/s]", 0.9,
              add_wz, "Wz [rad/s]", "|Δ| [rad/s]")
    sec_ax = ("Ax — Longitudinal accel [m/s²]", "|series − truth|  Ax  [m/s²]", 1.2,
              add_ax, "Ax [m/s²]", "|Δ| [m/s²]")
    sec_ay = ("Ay — Lateral accel [m/s²]", "|series − truth|  Ay  [m/s²]", 0.9,
              add_ay, "Ay [m/s²]", "|Δ| [m/s²]")

    slip_secs = []
    if has_slip:
        for wid in WHEELS:
            title = (
                f"Slip Ratio {wid}  (-- truth, — EKF update, · EKF prediction)"
                if has_ekf else f"Slip Ratio {wid}  (ground truth)"
            )
            slip_secs.append((title, f"|series − truth|  {wid}", 0.9,
                              make_slip_adder(wid), "slip [-]", "|Δ| [-]"))

    omega_secs = []
    if has_wheel_omega:
        for wid in WHEELS:
            omega_secs.append((
                f"Wheel Speed {wid} [rad/s]  (-- truth, · measured, — predicted)",
                f"|series − truth|  {wid}", 0.9,
                make_omega_adder(wid), "omega [rad/s]", "|Δ| [rad/s]",
            ))

    def with_control(data_secs):
        return ([sec_control] if sec_control else []) + data_secs

    tab_defs = [
        ("Velocities (Vx, Vy, Wz)", with_control([sec_vx, sec_vy, sec_wz])),
        ("Accelerations (Ax, Ay)",  with_control([sec_ax, sec_ay])),
        ("Slip Ratios",             with_control(slip_secs) if slip_secs else None),
    ]

    tabs = [
        (name, _build_tab(secs, run_dir, name, has_error_col, has_control))
        for name, secs in tab_defs if secs
    ]
    uncertainty_tab = _build_uncertainty_tab(ekf, run_dir)
    if uncertainty_tab is not None:
        tabs.append(uncertainty_tab)
    return tabs


# ── summary ───────────────────────────────────────────────────────────────────

def _plot_row_count(df: pd.DataFrame) -> str:
    meta = df.attrs.get("plot_downsample", {})
    source_rows = meta.get("source_rows")
    plot_rows = meta.get("plot_rows", len(df))
    dt_s = meta.get("dt_s")
    if source_rows is None or source_rows == plot_rows:
        return str(len(df))
    if dt_s:
        return f"{plot_rows} plotted from {source_rows} ({dt_s * 1000:.0f} ms bins)"
    return f"{plot_rows} plotted from {source_rows}"


def print_summary(gt: pd.DataFrame, ekf: pd.DataFrame | None,
                  gps: pd.DataFrame | None, control: pd.DataFrame | None):
    n_gt = len(gt)
    dur  = gt["time_s"].iloc[-1] if n_gt else 0.0
    print(f"\n  Ground-truth rows: {_plot_row_count(gt)}  ({dur:.1f} s)")
    print(f"  EKF data present : {'yes' if ekf is not None else 'no (run ekf_post_processor.py)'}")
    if ekf is not None:
        print(f"  EKF plot rows    : {_plot_row_count(ekf)}")
    if gps is not None:
        print(f"  GPS samples      : {_plot_row_count(gps)}")
    if control is not None:
        print(f"  Control samples  : {_plot_row_count(control)}")

    if ekf is not None and n_gt:
        import pandas as _pd
        merged = _pd.merge_asof(
            ekf.sort_values("time_s"),
            gt.sort_values("time_s"),
            on="time_s", direction="nearest", tolerance=GT_MATCH_TOLERANCE_S,
        )
        if merged["true_vx"].notna().any():
            vx_err = (merged["ekf_vx"] - merged["true_vx"]).abs()
            vy_err = (merged["ekf_vy"] - merged["true_vy"]).abs()
            wz_err = (merged["ekf_wz"] - merged["true_wz"]).abs()
            print(f"  EKF Vx MAE       : {vx_err.mean():.4f} m/s  (max {vx_err.max():.4f})")
            print(f"  EKF Vy MAE       : {vy_err.mean():.4f} m/s  (max {vy_err.max():.4f})")
            print(f"  EKF Wz MAE       : {wz_err.mean():.4f} rad/s  (max {wz_err.max():.4f})")
            for wid in ("fl", "fr", "rl", "rr"):
                ekf_col  = f"ekf_sr_{wid}"
                true_col = f"true_sr_{wid}"
                if ekf_col in merged.columns and true_col in merged.columns:
                    sr_err = (merged[ekf_col] - merged[true_col]).abs()
                    print(f"  SR {wid.upper()} MAE        : {sr_err.mean():.4f}  (max {sr_err.max():.4f})")
    print()


# ── entry point (Streamlit) ─────────────────────────────────────────────────

def main():
    run_dir = resolve_run_dir()

    st.set_page_config(page_title=f"SLAM Run Analysis — {run_dir.name}", layout="wide")
    st.title(f"SLAM Run Analysis — {run_dir.name}")

    gt, ekf, gps, imu_wz, control, vehicle_params = load(run_dir)
    print_summary(gt, ekf, gps, control)

    tabs = build_tabs(gt, ekf, gps, imu_wz, control, run_dir, vehicle_params)
    if not tabs:
        st.warning("No plottable data found for this run.")
        return

    st_tabs = st.tabs([name for name, _ in tabs])
    for st_tab, (_, fig) in zip(st_tabs, tabs):
        with st_tab:
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
