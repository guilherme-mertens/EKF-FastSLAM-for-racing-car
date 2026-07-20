# Vehicle EKF and FastSLAM

This project simulates a vehicle driving around a landmark track, records sensor data, and replays that data offline through an Extended Kalman Filter and FastSLAM. The EKF estimates vehicle velocity, yaw rate, acceleration, and wheel slip ratios from IMU, GPS, wheel encoders, and controls. The SLAM post-processor uses the EKF velocity output to estimate the vehicle trajectory and landmark map.

The detailed math is documented in:

- [Vehicle EKF equations](docs/vehicle_ekf_equations.md)
- [FastSLAM 2.0 UDA equations](docs/fastslam_2_uda_equations.md)

## Workflow

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the simulator and collect a new dataset under `data/slam_<timestamp>/`:

```bash
python main.py
```

Replay the EKF and SLAM offline:

```bash
python ekf_post_processor.py
python slam_post_processor.py
```

Open the dashboards:

```bash
streamlit run analyze_ekf.py
streamlit run analyze_slam.py
```

To inspect a specific run, pass the run directory:

```bash
python ekf_post_processor.py data/slam_YYYYMMDD_HHMMSS
python slam_post_processor.py data/slam_YYYYMMDD_HHMMSS
streamlit run analyze_ekf.py -- data/slam_YYYYMMDD_HHMMSS
streamlit run analyze_slam.py -- data/slam_YYYYMMDD_HHMMSS
```

## Results

The EKF dashboard shows how the filter tracks velocity and uncertainty over time.

![Velocity estimation](assets/vx_estimation.png)

It also exposes tire slip behavior and wheel encoder prediction quality.

![Slip ratio prediction](assets/slip_ratio_prediction.png)

The SLAM dashboard compares the estimated trajectory, ground truth, landmarks, and uncertainty.

![SLAM dashboard](assets/slam_result_dashboard.png)

Particle snapshots show how the FastSLAM belief evolves during replay.

![Particle distribution](assets/particle_distribution.png)

Position error plots summarize the gap between estimated and true vehicle position.

![Position error](assets/position_error.png)

## Controls

Use the keyboard controls in the simulator window:

- Arrow keys or WASD: drive the vehicle
- ESC: stop the run
