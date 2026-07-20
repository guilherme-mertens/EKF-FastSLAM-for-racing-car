"""
SLAM result analyzer.

Loads per-run data from  data/slam_<YYYYMMDD_HHMMSS>/  and shows an
interactive Streamlit report:

  Top: 2D map — track boundaries, ground-truth trajectory, SLAM trajectory,
       true landmark positions, estimated landmarks with 2σ uncertainty
       ellipses, and optional particle pose snapshots.
  Bottom-left : Position error over time  ||p_slam − p_gt||  [m]
  Bottom-right: Heading error over time   θ_slam − θ_gt      [rad]

Files read:
  groundtruth.csv    — required  (true_x, true_y, true_theta)
  slam_result.csv    — required  (slam_x, slam_y, slam_theta)
  slam_landmarks.csv — optional  (est_x, est_y, cov_xx, cov_yy)
  slam_particle_poses.csv — optional  (all particle poses sampled over time)
  session.json       — optional  (track_type for boundary overlay)

When run directly with Python, the legacy HTML report is still saved as
<run_dir>/slam_analysis.html.

Usage
-----
    streamlit run analyze_slam.py                         # choose run in sidebar
    streamlit run analyze_slam.py -- data/slam_20240101_120000
    python analyze_slam.py                                # legacy HTML fallback
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
from src.supervisor import get_latest_run_dir
from src.environment.track import Track


# ── colours ───────────────────────────────────────────────────────────────────

C_GT       = "#2ca02c"   # ground truth — green
C_SLAM     = "#1f77b4"   # SLAM estimate — blue
C_LM_TRUE  = "#2ca02c"   # true landmarks — green
C_LM_EST   = "#ff7f0e"   # estimated landmarks — orange
C_ERR_POS  = "#d62728"   # position error — red
C_ERR_HEAD = "#9467bd"   # heading error — purple
C_TRACK    = "#cccccc"   # track boundary — light grey
C_RESAMPLE = "#111111"   # resample events — black
C_PARTICLE_CLOUD = "#1f77b4"  # particle pose cloud — blue
C_PARTICLE_GT    = "#9467bd"  # particle snapshot ground truth — purple
C_PARTICLE_BEST  = "#111111"  # best particle snapshots — black
DATA_DIR   = Path(__file__).parent / "data"
PARTICLE_POSE_COLUMNS = {
    "time_s", "snapshot_id", "particle_id",
    "particle_x", "particle_y", "particle_theta",
}


# ── locate run directory ──────────────────────────────────────────────────────

def _argv_run_dir() -> Path | None:
    after_separator = False
    skip_next = False
    for arg in sys.argv[1:]:
        if arg == "--":
            after_separator = True
            skip_next = False
            continue
        if not after_separator and skip_next:
            skip_next = False
            continue
        if not after_separator and arg.startswith("-"):
            skip_next = "=" not in arg
            continue
        return Path(arg)
    return None


def resolve_run_dir() -> Path:
    p = _argv_run_dir()
    if p is not None:
        if not p.exists():
            sys.exit(f"[analyze_slam] Path not found: {p}")
        return p
    run_dir = get_latest_run_dir()
    if run_dir is None:
        sys.exit(
            "[analyze_slam] No run data found.\n"
            "               Run the simulation and slam_post_processor.py first."
        )
    return run_dir


def list_run_dirs() -> list[Path]:
    if not DATA_DIR.exists():
        return []
    return sorted(
        [p for p in DATA_DIR.glob("slam_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def _running_in_streamlit() -> bool:
    try:
        import streamlit.runtime as runtime
        return runtime.exists()
    except Exception:
        return False


def select_streamlit_run_dir() -> Path:
    p = _argv_run_dir()
    if p is not None:
        if not p.exists():
            st.error(f"Path not found: {p}")
            st.stop()
        return p

    runs = list_run_dirs()
    if not runs:
        st.error("No run data found. Run the simulation and slam_post_processor.py first.")
        st.stop()

    latest = get_latest_run_dir()
    default_idx = 0
    if latest is not None:
        latest = latest.resolve()
        for idx, run in enumerate(runs):
            if run.resolve() == latest:
                default_idx = idx
                break

    labels = [run.name for run in runs]
    selected = st.sidebar.selectbox("Run", labels, index=default_idx)
    return runs[labels.index(selected)]


# ── load data ─────────────────────────────────────────────────────────────────

def load(run_dir: Path):
    gt_path   = run_dir / "groundtruth.csv"
    slam_path = run_dir / "slam_result.csv"
    lm_path   = run_dir / "slam_landmarks.csv"
    rs_path   = run_dir / "slam_resamples.csv"
    pp_path   = run_dir / "slam_particle_poses.csv"
    ses_path  = run_dir / "session.json"

    if not slam_path.exists():
        sys.exit(
            "[analyze_slam] slam_result.csv not found.\n"
            "               Run  python slam_post_processor.py  first."
        )

    slam = pd.read_csv(slam_path)

    gt = None
    if gt_path.exists():
        df = pd.read_csv(gt_path)
        if {"time_s", "true_x", "true_y", "true_theta"}.issubset(df.columns):
            gt = df

    slam_lm = None
    if lm_path.exists():
        df = pd.read_csv(lm_path)
        if {"est_x", "est_y"}.issubset(df.columns):
            slam_lm = df

    resamples = None
    if rs_path.exists():
        df = pd.read_csv(rs_path)
        if {"time_s", "slam_x", "slam_y"}.issubset(df.columns):
            resamples = df

    particle_poses = None
    if pp_path.exists():
        df = pd.read_csv(pp_path)
        if PARTICLE_POSE_COLUMNS.issubset(df.columns) and len(df):
            particle_poses = df

    # Track geometry & true landmarks from Track (deterministic, track_type in meta)
    track_type = "circuit1"
    if ses_path.exists():
        try:
            with open(ses_path) as f:
                track_type = json.load(f).get("meta", {}).get("track_type", "circuit1")
        except Exception:
            pass

    try:
        track      = Track(track_type)
        true_lm_xy = np.array(track.get_landmarks())
        inner, outer = track.get_boundaries()
        inner = np.array(inner)
        outer = np.array(outer)
    except Exception:
        true_lm_xy = inner = outer = None

    return gt, slam, slam_lm, resamples, particle_poses, true_lm_xy, inner, outer


# ── helpers ───────────────────────────────────────────────────────────────────

def _scatter(x, y, name, color, dash=None, mode="lines", marker_size=4,
             marker_symbol="circle", legendgroup=None, legendgrouptitle=None,
             width=1.8, visible=True, opacity=1.0, fill=None, fillcolor=None,
             showlegend=True):
    """Convenience wrapper for go.Scatter — mirrors the style of analyze_ekf.py."""
    line = dict(color=color, width=width)
    if dash:
        line["dash"] = dash
    kwargs = dict(
        x=x, y=y, name=name,
        mode=mode,
        line=line if "lines" in mode else None,
        marker=dict(color=color, size=marker_size, symbol=marker_symbol)
              if "markers" in mode else None,
        legendgroup=legendgroup,
        visible=visible,
        opacity=opacity,
        showlegend=showlegend,
    )
    if fill is not None:
        kwargs["fill"] = fill
    if fillcolor is not None:
        kwargs["fillcolor"] = fillcolor
    if legendgrouptitle is not None:
        kwargs["legendgrouptitle"] = dict(text=legendgrouptitle)
    return go.Scatter(**{k: v for k, v in kwargs.items() if v is not None})


def _ellipse_points(cx, cy, cov_xx, cov_xy, cov_yy, n_std=2.0):
    theta = np.linspace(0, 2 * np.pi, 40)
    cov = np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]], dtype=float)
    if not np.isfinite(cov).all():
        return None, None

    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-12)

    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    ellipse = n_std * circle @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    return cx + ellipse[:, 0], cy + ellipse[:, 1]


def _ellipse_trace(cx, cy, cov_xx, cov_yy, cov_xy=0.0, n_std=2.0,
                   color=C_LM_EST, fillcolor=None, name=None,
                   showlegend=False, legendgroup=None, hoverinfo="skip",
                   hovertemplate=None, customdata=None):
    """Return a filled 2σ covariance ellipse as a Scatter trace."""
    ex, ey = _ellipse_points(cx, cy, cov_xx, cov_xy, cov_yy, n_std=n_std)
    if ex is None:
        return None

    return go.Scatter(
        x=ex, y=ey,
        mode="lines",
        line=dict(color=color, width=0.6),
        fill="toself",
        fillcolor=fillcolor or "rgba(255,127,14,0.12)",
        name=name or "",
        showlegend=showlegend,
        legendgroup=legendgroup,
        hoverinfo=hoverinfo,
        hovertemplate=hovertemplate,
        customdata=customdata,
    )


def _best_particle_poses(particle_poses: pd.DataFrame) -> pd.DataFrame:
    if particle_poses is None or particle_poses.empty:
        return pd.DataFrame()

    if "is_best" in particle_poses.columns:
        is_best = pd.to_numeric(particle_poses["is_best"], errors="coerce").fillna(0)
        best = particle_poses[is_best.astype(bool)]
        if not best.empty:
            return best

    if "particle_weight" in particle_poses.columns:
        idx = particle_poses.groupby("snapshot_id")["particle_weight"].idxmax()
        return particle_poses.loc[idx]

    return pd.DataFrame()


def _ground_truth_at_particle_snapshots(gt, particle_poses: pd.DataFrame) -> pd.DataFrame:
    if gt is None or particle_poses is None or particle_poses.empty:
        return pd.DataFrame()
    if not {"time_s", "true_x", "true_y"}.issubset(gt.columns):
        return pd.DataFrame()

    snapshot_times = (
        particle_poses[["snapshot_id", "time_s"]]
        .drop_duplicates("snapshot_id")
        .sort_values("time_s")
    )
    merged = pd.merge_asof(
        snapshot_times,
        gt.sort_values("time_s"),
        on="time_s",
        direction="nearest",
        tolerance=0.15,
    )
    return merged.dropna(subset=["true_x", "true_y"])


def _equal_range(xs, ys, margin=5.0):
    """Return [xmin, xmax], [ymin, ymax] with equal span for a square-ish map."""
    xlo, xhi = float(np.min(xs)), float(np.max(xs))
    ylo, yhi = float(np.min(ys)), float(np.max(ys))
    xlo -= margin; xhi += margin
    ylo -= margin; yhi += margin
    x_span = xhi - xlo
    y_span = yhi - ylo
    if x_span > y_span:
        mid = (ylo + yhi) / 2
        ylo = mid - x_span / 2
        yhi = mid + x_span / 2
    else:
        mid = (xlo + xhi) / 2
        xlo = mid - y_span / 2
        xhi = mid + y_span / 2
    return [xlo, xhi], [ylo, yhi]


# ── build figure ──────────────────────────────────────────────────────────────

def build_figure(
    gt,
    slam,
    slam_lm,
    resamples,
    particle_poses,
    true_lm_xy,
    inner,
    outer,
    run_dir: Path,
):
    has_gt = gt is not None

    # Align GT to SLAM timeline for error plots
    pos_err = theta_err = t_err = None
    if has_gt:
        merged = pd.merge_asof(
            slam.sort_values("time_s"),
            gt.sort_values("time_s"),
            on="time_s", direction="nearest", tolerance=0.15,
        )
        valid = merged["true_x"].notna()
        if valid.any():
            t_err     = merged.loc[valid, "time_s"].values
            pos_err   = np.sqrt(
                (merged.loc[valid, "slam_x"] - merged.loc[valid, "true_x"])**2
                + (merged.loc[valid, "slam_y"] - merged.loc[valid, "true_y"])**2
            ).values
            theta_err = (
                (merged.loc[valid, "slam_theta"] - merged.loc[valid, "true_theta"] + np.pi)
                % (2 * np.pi) - np.pi
            ).values

    # ── subplot grid: map above two error panels ─────────────────────────────
    fig = make_subplots(
        rows=2, cols=2,
        specs=[
            [{"colspan": 2}, None],
            [{},             {}],
        ],
        row_heights=[0.68, 0.32],
        subplot_titles=["2D Map", "Position Error [m]", "Heading Error [rad]"],
        horizontal_spacing=0.08,
        vertical_spacing=0.14,
    )

    # ── 2D Map ────────────────────────────────────────────────────────────────

    # Track boundaries
    if inner is not None:
        fig.add_trace(go.Scatter(
            x=np.append(inner[:, 0], inner[0, 0]),
            y=np.append(inner[:, 1], inner[0, 1]),
            mode="lines", line=dict(color=C_TRACK, width=1.0),
            name="Track boundary", legendgroup="track",
            legendgrouptitle=dict(text="Track"),
            showlegend=True,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=np.append(outer[:, 0], outer[0, 0]),
            y=np.append(outer[:, 1], outer[0, 1]),
            mode="lines", line=dict(color=C_TRACK, width=1.0),
            name="", legendgroup="track", showlegend=False,
        ), row=1, col=1)

    # True landmarks
    if true_lm_xy is not None and len(true_lm_xy):
        fig.add_trace(go.Scatter(
            x=true_lm_xy[:, 0], y=true_lm_xy[:, 1],
            mode="markers",
            marker=dict(color=C_LM_TRUE, size=5, symbol="circle"),
            name="True landmarks", legendgroup="lm_true",
            legendgrouptitle=dict(text="Landmarks"),
        ), row=1, col=1)

    # Estimated landmarks + uncertainty ellipses
    if slam_lm is not None and len(slam_lm):
        fig.add_trace(go.Scatter(
            x=slam_lm["est_x"], y=slam_lm["est_y"],
            mode="markers",
            marker=dict(color=C_LM_EST, size=8, symbol="x",
                        line=dict(width=1.5, color=C_LM_EST)),
            name=f"SLAM landmarks ({len(slam_lm)})",
            legendgroup="lm_est",
        ), row=1, col=1)
        if {"cov_xx", "cov_yy"}.issubset(slam_lm.columns):
            first = True
            for _, row in slam_lm.iterrows():
                fig.add_trace(
                    _ellipse_trace(
                        row["est_x"], row["est_y"],
                        row["cov_xx"], row["cov_yy"],
                        name="2σ ellipse" if first else "",
                        showlegend=first,
                        legendgroup="lm_est",
                    ), row=1, col=1,
                )
                first = False

    # Particle pose snapshots
    if particle_poses is not None and len(particle_poses):
        weights = particle_poses.get(
            "particle_weight",
            pd.Series(np.nan, index=particle_poses.index),
        )
        particle_customdata = np.column_stack([
            particle_poses["time_s"].values,
            particle_poses["particle_id"].values,
            weights.values,
        ])
        fig.add_trace(go.Scattergl(
            x=particle_poses["particle_x"],
            y=particle_poses["particle_y"],
            mode="markers",
            marker=dict(color=C_PARTICLE_CLOUD, size=3),
            opacity=0.28,
            name="Particle poses",
            legendgroup="particles",
            legendgrouptitle=dict(text="Particle snapshots"),
            customdata=particle_customdata,
            hovertemplate=(
                "t=%{customdata[0]:.2f}s"
                "<br>particle=%{customdata[1]:.0f}"
                "<br>w=%{customdata[2]:.3g}<extra></extra>"
            ),
        ), row=1, col=1)

    # Ground-truth trajectory
    if has_gt:
        fig.add_trace(_scatter(
            gt["true_x"], gt["true_y"], "GT trajectory", C_GT,
            legendgroup="traj", legendgrouptitle="Trajectory", width=1.5,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[gt["true_x"].iloc[0]], y=[gt["true_y"].iloc[0]],
            mode="markers", marker=dict(color=C_GT, size=10, symbol="triangle-up"),
            name="GT start", legendgroup="traj", showlegend=True,
        ), row=1, col=1)

    # SLAM trajectory
    fig.add_trace(_scatter(
        slam["slam_x"], slam["slam_y"], "SLAM trajectory", C_SLAM,
        legendgroup="traj", width=1.5,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[slam["slam_x"].iloc[0]], y=[slam["slam_y"].iloc[0]],
        mode="markers", marker=dict(color=C_SLAM, size=10, symbol="triangle-up"),
        name="SLAM start", legendgroup="traj", showlegend=True,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=[slam["slam_x"].iloc[-1]], y=[slam["slam_y"].iloc[-1]],
        mode="markers", marker=dict(color=C_SLAM, size=8, symbol="square"),
        name="SLAM end", legendgroup="traj", showlegend=True,
    ), row=1, col=1)

    if particle_poses is not None and len(particle_poses):
        particle_gt = _ground_truth_at_particle_snapshots(gt, particle_poses)
        if not particle_gt.empty:
            fig.add_trace(go.Scatter(
                x=particle_gt["true_x"],
                y=particle_gt["true_y"],
                mode="markers",
                marker=dict(
                    color=C_PARTICLE_GT,
                    size=9,
                    symbol="diamond",
                    line=dict(width=1.0, color=C_PARTICLE_GT),
                ),
                name="GT at particle snapshots",
                legendgroup="particles",
                customdata=np.column_stack([particle_gt["time_s"].values]),
                hovertemplate="t=%{customdata[0]:.2f}s<br>GT snapshot<extra></extra>",
            ), row=1, col=1)

        best_particles = _best_particle_poses(particle_poses)
        if not best_particles.empty:
            fig.add_trace(go.Scatter(
                x=best_particles["particle_x"],
                y=best_particles["particle_y"],
                mode="markers",
                marker=dict(
                    color=C_PARTICLE_BEST,
                    size=8,
                    symbol="x",
                    line=dict(width=1.5, color=C_PARTICLE_BEST),
                ),
                name="Best particle snapshots",
                legendgroup="particles",
                customdata=np.column_stack([
                    best_particles["time_s"].values,
                    best_particles["particle_id"].values,
                ]),
                hovertemplate=(
                    "t=%{customdata[0]:.2f}s"
                    "<br>best particle=%{customdata[1]:.0f}<extra></extra>"
                ),
            ), row=1, col=1)

    if resamples is not None and len(resamples):
        customdata = np.column_stack([
            resamples["time_s"].values,
            resamples.get(
                "n_resamples",
                pd.Series(np.arange(1, len(resamples) + 1), index=resamples.index),
            ).values,
        ])
        fig.add_trace(go.Scatter(
            x=resamples["slam_x"],
            y=resamples["slam_y"],
            mode="markers",
            marker=dict(
                color=C_RESAMPLE,
                size=8,
                symbol="diamond-open",
                line=dict(width=1.5, color=C_RESAMPLE),
            ),
            name=f"Resamples ({len(resamples)})",
            legendgroup="resample",
            customdata=customdata,
            hovertemplate="t=%{customdata[0]:.2f}s<br>count=%{customdata[1]:.0f}<extra></extra>",
        ), row=1, col=1)

    all_x = list(slam["slam_x"])
    all_y = list(slam["slam_y"])
    if has_gt:
        all_x += list(gt["true_x"])
        all_y += list(gt["true_y"])
    if true_lm_xy is not None and len(true_lm_xy):
        all_x += list(true_lm_xy[:, 0])
        all_y += list(true_lm_xy[:, 1])
    if particle_poses is not None and len(particle_poses):
        all_x += list(particle_poses["particle_x"])
        all_y += list(particle_poses["particle_y"])
    x_range = [float(np.min(all_x)) - 8.0, float(np.max(all_x)) + 8.0]
    y_range = [float(np.min(all_y)) - 8.0, float(np.max(all_y)) + 8.0]
    x_axis_kwargs = {
        "range": x_range,
        "row": 1,
        "col": 1,
    }
    fig.update_xaxes(
        **x_axis_kwargs
    )
    y_axis_kwargs = {
        "range": y_range,
        "row": 1,
        "col": 1,
    }
    fig.update_yaxes(**y_axis_kwargs)

    # ── Position error ────────────────────────────────────────────────────────
    if pos_err is not None:
        rmse_pos = float(np.sqrt(np.mean(pos_err**2)))
        fig.add_trace(_scatter(
            t_err, pos_err, "Position error", C_ERR_POS,
            legendgroup="err_pos", legendgrouptitle="Error",
        ), row=2, col=1)
        fig.add_hline(
            y=rmse_pos, line=dict(color=C_ERR_POS, width=1.2, dash="dash"),
            annotation_text=f"RMSE {rmse_pos:.2f} m",
            annotation_position="top right",
            annotation_font_size=11,
            row=2, col=1,
        )
    else:
        fig.add_annotation(
            text="Ground truth not available",
            xref="x2 domain", yref="y2 domain",
            x=0.5, y=0.5, showarrow=False, font=dict(color="grey"),
        )

    # ── Heading error ─────────────────────────────────────────────────────────
    if theta_err is not None:
        rmse_head = float(np.sqrt(np.mean(theta_err**2)))
        fig.add_trace(_scatter(
            t_err, theta_err, "Heading error", C_ERR_HEAD,
            legendgroup="err_head",
        ), row=2, col=2)
        fig.add_hline(
            y=0, line=dict(color="grey", width=0.8, dash="dot"),
            row=2, col=2,
        )
        fig.add_hline(
            y=rmse_head, line=dict(color=C_ERR_HEAD, width=1.2, dash="dash"),
            annotation_text=f"+RMSE {rmse_head:.3f} rad",
            annotation_position="top right",
            annotation_font_size=11,
            row=2, col=2,
        )
        fig.add_hline(
            y=-rmse_head, line=dict(color=C_ERR_HEAD, width=1.2, dash="dash"),
            annotation_text=f"−RMSE",
            annotation_position="bottom right",
            annotation_font_size=11,
            row=2, col=2,
        )
    else:
        fig.add_annotation(
            text="Ground truth not available", xref="x3 domain", yref="y3 domain",
            x=0.5, y=0.5, showarrow=False, font=dict(color="grey"),
        )

    # ── Axes labels ───────────────────────────────────────────────────────────
    fig.update_xaxes(title_text="x [m]",      row=1, col=1)
    fig.update_yaxes(title_text="y [m]",      row=1, col=1)
    fig.update_xaxes(title_text="Time [s]",   row=2, col=1)
    fig.update_yaxes(title_text="||Δpos|| [m]", row=2, col=1)
    fig.update_xaxes(title_text="Time [s]",   row=2, col=2)
    fig.update_yaxes(title_text="Δθ [rad]",   row=2, col=2)

    for ann in fig.layout.annotations:
        ann.update(font=dict(size=12))

    fig.update_layout(
        title=dict(
            text=f"SLAM Analysis — {run_dir.name}",
            font=dict(size=15),
        ),
        height=950,
        hovermode="closest",
        template="plotly_white",
        legend=dict(
            orientation="v",
            x=1.01,
            y=1.0,
            xanchor="left",
            tracegroupgap=10,
            font=dict(size=11),
        ),
        margin=dict(l=70, r=220, t=60, b=60),
    )

    return fig


def write_html_report(fig, run_dir: Path) -> Path:
    out_path = run_dir / "slam_analysis.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path


# ── summary ───────────────────────────────────────────────────────────────────

def print_summary(gt, slam, slam_lm, resamples, particle_poses, true_lm_xy, run_dir: Path):
    print(f"\n  SLAM trajectory rows : {len(slam)}  ({slam['time_s'].iloc[-1]:.1f} s)")
    if slam_lm is not None:
        print(f"  Estimated landmarks  : {len(slam_lm)}")
    if resamples is not None:
        print(f"  Resamples            : {len(resamples)}")
    if particle_poses is not None:
        print(
            f"  Particle snapshots   : {particle_poses['snapshot_id'].nunique()}  "
            f"({len(particle_poses)} poses)"
        )
    if true_lm_xy is not None:
        print(f"  True landmarks       : {len(true_lm_xy)}")

    if gt is not None:
        merged = pd.merge_asof(
            slam.sort_values("time_s"),
            gt.sort_values("time_s"),
            on="time_s", direction="nearest", tolerance=0.15,
        )
        valid = merged["true_x"].notna()
        if valid.any():
            m = merged[valid]
            pos_err   = np.sqrt((m["slam_x"] - m["true_x"])**2
                                + (m["slam_y"] - m["true_y"])**2)
            theta_err = np.abs((m["slam_theta"] - m["true_theta"] + np.pi)
                               % (2 * np.pi) - np.pi)
            print(f"  Position RMSE        : {np.sqrt((pos_err**2).mean()):.3f} m")
            print(f"  Position MAE         : {pos_err.mean():.3f} m  "
                  f"(max {pos_err.max():.3f} m)")
            print(f"  Heading RMSE         : {np.sqrt((theta_err**2).mean()):.4f} rad")
    print()


def summary_stats(gt, slam, slam_lm, resamples, particle_poses, true_lm_xy) -> dict:
    stats = {
        "trajectory_rows": len(slam),
        "duration_s": float(slam["time_s"].iloc[-1]) if len(slam) else 0.0,
        "estimated_landmarks": 0 if slam_lm is None else len(slam_lm),
        "true_landmarks": 0 if true_lm_xy is None else len(true_lm_xy),
        "resamples": 0 if resamples is None else len(resamples),
        "particle_snapshots": (
            0 if particle_poses is None else int(particle_poses["snapshot_id"].nunique())
        ),
    }

    if gt is None:
        return stats

    merged = pd.merge_asof(
        slam.sort_values("time_s"),
        gt.sort_values("time_s"),
        on="time_s", direction="nearest", tolerance=0.15,
    )
    valid = merged["true_x"].notna()
    if not valid.any():
        return stats

    m = merged[valid]
    pos_err = np.sqrt((m["slam_x"] - m["true_x"])**2
                      + (m["slam_y"] - m["true_y"])**2)
    theta_err = np.abs((m["slam_theta"] - m["true_theta"] + np.pi)
                       % (2 * np.pi) - np.pi)
    stats.update({
        "position_rmse": float(np.sqrt((pos_err**2).mean())),
        "position_mae": float(pos_err.mean()),
        "heading_rmse": float(np.sqrt((theta_err**2).mean())),
    })
    return stats


def _metric_value(stats: dict, key: str, suffix: str = "", precision: int = 3) -> str:
    value = stats.get(key)
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{precision}f}{suffix}"
    return f"{value:,}{suffix}"


def render_streamlit_summary(gt, slam, slam_lm, resamples, particle_poses, true_lm_xy):
    stats = summary_stats(gt, slam, slam_lm, resamples, particle_poses, true_lm_xy)

    cols = st.columns(6)
    cols[0].metric("Trajectory rows", _metric_value(stats, "trajectory_rows"))
    cols[1].metric("Duration", _metric_value(stats, "duration_s", " s", 1))
    cols[2].metric("Estimated landmarks", _metric_value(stats, "estimated_landmarks"))
    cols[3].metric("Resamples", _metric_value(stats, "resamples"))
    cols[4].metric("Particle snapshots", _metric_value(stats, "particle_snapshots"))
    cols[5].metric("Position RMSE", _metric_value(stats, "position_rmse", " m"))

    cols = st.columns(3)
    cols[0].metric("True landmarks", _metric_value(stats, "true_landmarks"))
    cols[1].metric("Position MAE", _metric_value(stats, "position_mae", " m"))
    cols[2].metric("Heading RMSE", _metric_value(stats, "heading_rmse", " rad", 4))


def load_for_streamlit(run_dir: Path):
    try:
        return load(run_dir)
    except SystemExit as exc:
        st.error(str(exc))
        st.stop()


def streamlit_main():
    st.set_page_config(page_title="SLAM Analysis", layout="wide")

    run_dir = select_streamlit_run_dir()
    st.title(f"SLAM Analysis - {run_dir.name}")
    st.sidebar.caption(str(run_dir))

    gt, slam, slam_lm, resamples, particle_poses, true_lm_xy, inner, outer = load_for_streamlit(run_dir)

    fig = build_figure(
        gt,
        slam,
        slam_lm,
        resamples,
        particle_poses,
        true_lm_xy,
        inner,
        outer,
        run_dir,
    )

    render_streamlit_summary(gt, slam, slam_lm, resamples, particle_poses, true_lm_xy)

    tab_overview, tab_data = st.tabs(["Overview", "Data"])
    with tab_overview:
        st.plotly_chart(fig, width="stretch")

    with tab_data:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("SLAM trajectory")
            st.dataframe(slam, width="stretch", height=360)
            if slam_lm is not None:
                st.subheader("Landmarks")
                st.dataframe(slam_lm, width="stretch", height=300)
        with col_right:
            if gt is not None:
                st.subheader("Ground truth")
                st.dataframe(gt, width="stretch", height=360)
            if resamples is not None:
                st.subheader("Resamples")
                st.dataframe(resamples, width="stretch", height=300)
            if particle_poses is not None:
                st.subheader("Particle poses")
                st.dataframe(particle_poses, width="stretch", height=300)

    if st.sidebar.button("Save HTML report"):
        out_path = write_html_report(fig, run_dir)
        st.sidebar.success(f"Saved {out_path.name}")


def cli_main():
    run_dir = resolve_run_dir()
    print(f"\n[analyze_slam] Loading run: {run_dir}")

    gt, slam, slam_lm, resamples, particle_poses, true_lm_xy, inner, outer = load(run_dir)
    print_summary(gt, slam, slam_lm, resamples, particle_poses, true_lm_xy, run_dir)

    fig = build_figure(
        gt,
        slam,
        slam_lm,
        resamples,
        particle_poses,
        true_lm_xy,
        inner,
        outer,
        run_dir,
    )
    out_path = write_html_report(fig, run_dir)
    print(f"[analyze_slam] Saved interactive report -> {out_path}")
    try:
        fig.show()
    except OSError as exc:
        print(f"[analyze_slam] Could not open browser automatically: {exc}")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    if _running_in_streamlit():
        streamlit_main()
    else:
        cli_main()


if __name__ == "__main__":
    main()
