# FastSLAM 2.0 with Unknown Data Association

This document explains the equations used by the `FastSLAMUDA` implementation.

The implementation combines three main ideas:

1. A particle filter represents uncertainty in the robot pose and path.
2. Every particle owns a separate EKF for every landmark it has seen.
3. Each particle performs its own landmark data association using a Mahalanobis-distance gate.

---

## 1. State stored by one particle

The robot pose is

```math
\mathbf{s}=
\begin{bmatrix}
x & y & \theta
\end{bmatrix}^T,
```

where:

| Symbol | Meaning |
|---|---|
| $x$ | robot position in the global $x$ direction |
| $y$ | robot position in the global $y$ direction |
| $\theta$ | robot heading in radians |

The motion input is the body-frame velocity estimate

```math
\mathbf{u}=
\begin{bmatrix}
v_x & v_y & \omega_z
\end{bmatrix}^T,
```

where $v_x$ and $v_y$ are the longitudinal and lateral velocities in the robot frame, and $\omega_z$ is the yaw rate.

The $m$-th particle contains

```math
\mathcal{S}^{[m]}=
(
\mathbf{s}^{[m]},
P_s^{[m]},
w^{[m]},
\{\boldsymbol{\mu}^{[m]}_n,\Sigma^{[m]}_n\}_{n=1}^{N}
).
```

Here:

| Symbol | Meaning |
|---|---|
| $\mathbf{s}^{[m]}$ | pose of particle $m$ |
| $P_s^{[m]}$ | accumulated pose covariance used by the next proposal |
| $w^{[m]}$ | particle weight |
| $\boldsymbol{\mu}^{[m]}_n$ | estimated position of landmark $n$ in particle $m$ |
| $\Sigma^{[m]}_n$ | covariance of landmark $n$ in particle $m$ |

Each landmark state is two-dimensional:

```math
\boldsymbol{\theta}_n=
\begin{bmatrix}
\theta_{n,x} & \theta_{n,y}
\end{bmatrix}^T.
```

A landmark slot may exist in the global arrays while still being unseen by some particles. The Boolean array `particles_landmarks_seen` records this separately for every particle and every landmark ID.

---

## 2. Why the map can be split into independent landmark EKFs

FastSLAM uses the following factorization:

```math
p(\Theta,\mathbf{s}^{t}\mid \mathbf{z}^{t},\mathbf{u}^{t},\mathbf{n}^{t})
=
p(\mathbf{s}^{t}\mid \mathbf{z}^{t},\mathbf{u}^{t},\mathbf{n}^{t})
\prod_{n=1}^{N}
p(\boldsymbol{\theta}_n\mid \mathbf{s}^{t},\mathbf{z}^{t},\mathbf{u}^{t},\mathbf{n}^{t}).
```

The key idea is that landmark estimates become conditionally independent when the robot path is known. FastSLAM does not know the exact path, so it represents several possible paths with particles. Once a path is fixed inside one particle, that particle can estimate each landmark with its own small $2\times2$ EKF instead of maintaining one very large joint covariance matrix.

This gives each particle its own pose hypothesis, map, data associations, and history.

---

## 3. Two different update frequencies

In this project, the vehicle EKF runs at a much higher frequency than the landmark sensor. The vehicle EKF provides the body-frame velocity input

```math
\mathbf{u}_k=
\begin{bmatrix}
v_{x,k} & v_{y,k} & \omega_{z,k}
\end{bmatrix}^T
```

at every high-rate time step. Landmark observations arrive much less frequently.

This means the implementation has two types of update.

### 3.1 High-rate motion-only update

When no landmark frame is available, the update is conceptually

```python
slam.update(
    u=ekf_velocity,
    observations=[],
    dt=dt,
    apply_missed_detection=False,
)
```

The particle poses are moved using the motion model, and the pose covariance is propagated. No landmark is initialized or corrected. Particle weights are not changed, and no resampling is performed.

The implementation does not immediately inject random motion noise into the particle pose at each motion-only step. Instead, it accumulates that uncertainty in `particles_pose_cov`. When the next landmark frame arrives, the accumulated covariance becomes the motion prior covariance of the FastSLAM 2.0 proposal.

This is useful when many EKF updates occur between two landmark frames. It avoids performing an unnecessary measurement update when no landmark measurement exists, while still remembering how uncertain the motion became during that interval.

### 3.2 Lower-rate landmark-sensor update

When a landmark frame is available, the update is conceptually

```python
slam.update(
    u=ekf_velocity,
    observations=landmark_observations,
    dt=dt,
    apply_missed_detection=True,
)
```

This step performs:

1. Motion prediction.
2. Unknown data association for each particle.
3. FastSLAM 2.0 pose proposal using all usable observations.
4. Pose sampling.
5. Landmark initialization or EKF correction.
6. Missed-detection weighting.
7. Weight normalization.
8. Resampling when the effective particle count is too small.

The missed-detection calculation must only be applied when an actual landmark sensor frame was expected. A motion-only EKF tick is not a missed landmark detection. Setting `apply_missed_detection=False` on replay or motion-only steps prevents particles from being penalized simply because the lower-rate sensor did not produce a frame.

---

## 4. High-rate motion model

For a sample time $\Delta t$, the body-frame velocity is rotated into the global frame using the current heading:

```math
\begin{aligned}
\hat{x}_k &= x_{k-1}
+\left(v_{x,k}\cos\theta_{k-1}-v_{y,k}\sin\theta_{k-1}\right)\Delta t,\\
\hat{y}_k &= y_{k-1}
+\left(v_{x,k}\sin\theta_{k-1}+v_{y,k}\cos\theta_{k-1}\right)\Delta t,\\
\hat{\theta}_k &= \theta_{k-1}+\omega_{z,k}\Delta t.
\end{aligned}
```

The predicted heading is wrapped to the interval

```math
[-\pi,\pi).
```

In vector form,

```math
\hat{\mathbf{s}}_k=f\left(\mathbf{s}_{k-1},\mathbf{u}_k,\Delta t\right).
```

### 4.1 Motion Jacobian with respect to the pose

The Jacobian used in the code is

```math
F_k=
\frac{\partial f}{\partial \mathbf{s}}
=
\begin{bmatrix}
1 & 0 & \left(-v_x\sin\theta-v_y\cos\theta\right)\Delta t\\
0 & 1 & \left(v_x\cos\theta-v_y\sin\theta\right)\Delta t\\
0 & 0 & 1
\end{bmatrix}.
```

### 4.2 Motion-noise mapping

The input noise is modeled in body-frame velocity coordinates. Its covariance is

```math
V_u=
\mathrm{diag}\left(
\sigma_{v_x}^2,
\sigma_{v_y}^2,
\sigma_{\omega_z}^2
\right).
```

The matrix that maps this input noise into pose coordinates is

```math
L_k=
\begin{bmatrix}
\cos\theta\,\Delta t & -\sin\theta\,\Delta t & 0\\
\sin\theta\,\Delta t & \cos\theta\,\Delta t & 0\\
0 & 0 & \Delta t
\end{bmatrix}.
```

Therefore, the pose covariance is propagated as

```math
P_{s,k}^{-}=F_kP_{s,k-1}^{+}F_k^T+L_kV_uL_k^T.
```

During high-rate motion-only updates, this covariance continues to grow while the deterministic pose mean is propagated. At the next landmark frame, $P_{s,k}^{-}$ is used inside the measurement-informed proposal.

---

## 5. Landmark measurement model

Each landmark observation contains range and bearing:

```math
\mathbf{z}=
\begin{bmatrix}
r\\
\phi
\end{bmatrix}.
```

The code accepts either

```text
[range, bearing]
```

or

```text
[ignored_external_id, range, bearing]
```

Any external ID is ignored because this implementation performs unknown data association internally.

For a particle pose

```math
\mathbf{s}=
\begin{bmatrix}
x & y & \theta
\end{bmatrix}^T
```

and landmark position

```math
\boldsymbol{\mu}_n=
\begin{bmatrix}
\mu_{n,x} & \mu_{n,y}
\end{bmatrix}^T,
```

define

```math
\begin{aligned}
\Delta x &= \mu_{n,x}-x,\\
\Delta y &= \mu_{n,y}-y,\\
q &= \Delta x^2+\Delta y^2,\\
\rho &= \sqrt{q}.
\end{aligned}
```

The predicted observation is

```math
\hat{\mathbf{z}}=
\begin{bmatrix}
\rho\\
\mathrm{atan2}(\Delta y,\Delta x)-\theta
\end{bmatrix}.
```

The bearing is always angle-normalized after subtraction.

The measurement-noise covariance is

```math
R_z=
\begin{bmatrix}
\sigma_r^2 & 0\\
0 & \sigma_\phi^2
\end{bmatrix}.
```

In the code this matrix is named `Qt`.

---

## 6. Measurement Jacobians

FastSLAM 2.0 needs the measurement derivative with respect to both the landmark and the robot pose.

### 6.1 Jacobian with respect to the landmark

The derivative of the range-bearing measurement with respect to the landmark position is

```math
G_\theta
=
\frac{\partial g}{\partial \boldsymbol{\theta}_n}
=
\begin{bmatrix}
\frac{\Delta x}{\rho} & \frac{\Delta y}{\rho}\\
-\frac{\Delta y}{q} & \frac{\Delta x}{q}
\end{bmatrix}.
```

This matrix is called `H` in the landmark EKF parts of the code and `G_theta` in the pose-proposal section.

### 6.2 Jacobian with respect to the robot pose

The derivative with respect to the pose is

```math
G_s
=
\frac{\partial g}{\partial \mathbf{s}}
=
\begin{bmatrix}
-\frac{\Delta x}{\rho} & -\frac{\Delta y}{\rho} & 0\\
\frac{\Delta y}{q} & -\frac{\Delta x}{q} & -1
\end{bmatrix}.
```

The first two columns are the negative of the landmark Jacobian columns because moving the robot and moving the landmark in the same direction have opposite effects on the relative displacement.

---

## 7. Unknown data association

The sensor does not provide a trusted landmark ID. Each observation must be matched to an existing landmark or used to create a new one.

A major advantage of FastSLAM is that every particle can make its own association decision. Two particles may assign the same observation to different landmark IDs because they have different poses and different maps.

### 7.1 Association pose

Before association, the code calculates the deterministic motion prediction

```math
\hat{\mathbf{s}}^{[m]}_k=f\left(\mathbf{s}^{[m]}_{k-1},\mathbf{u}_k,\Delta t\right).
```

Association is performed at this predicted pose, before the final FastSLAM 2.0 pose is sampled.

### 7.2 Innovation for a candidate landmark

For each existing landmark $n$, particle $m$ predicts

```math
\hat{\mathbf{z}}_{n}^{[m]}
=g\left(\hat{\mathbf{s}}^{[m]}_k,\boldsymbol{\mu}^{[m]}_n\right).
```

The innovation is

```math
\boldsymbol{\nu}_{n}^{[m]}
=
\mathbf{z}_k-
\hat{\mathbf{z}}_{n}^{[m]}.
```

The bearing component of $\boldsymbol{\nu}$ is angle-normalized.

The association covariance is

```math
S_{n}^{[m]}
=
G_{\theta,n}^{[m]}
\Sigma_{n}^{[m]}
G_{\theta,n}^{[m]T}
+R_z.
```

The current association step treats the predicted pose as fixed. Therefore, pose covariance is not added to this gate covariance.

### 7.3 Mahalanobis distance

The squared Mahalanobis distance is

```math
d_{n}^{2,[m]}
=
\boldsymbol{\nu}_{n}^{[m]T}
S_{n}^{[m]-1}
\boldsymbol{\nu}_{n}^{[m]}.
```

For each particle, the implementation chooses the seen landmark with the smallest distance:

```math
\hat{n}^{[m]}
=
\arg\min_n d_{n}^{2,[m]}.
```

The match is accepted when

```math
d_{\hat{n}^{[m]}}^{2,[m]}
\leq \gamma,
```

where $\gamma$ is `mahalanobis_gate`.

With the default value

```math
\gamma=9,
```

the gate is similar to a three-standard-deviation region for a Gaussian residual, although the exact probability depends on the two-dimensional chi-square distribution.

If no existing landmark passes the gate, the code creates one new global landmark slot for that observation. Unmatched particles assign the new ID, while particles that found a valid match keep their existing landmark ID. The same observation can therefore match an old landmark in some particles and initialize the new slot in other particles.

The implementation minimizes Mahalanobis distance only. It does not include the covariance determinant term that would appear in a complete Gaussian negative log likelihood.

---

## 8. FastSLAM 2.0 pose proposal

### 8.1 Why the proposal is improved

A motion-only proposal would sample

```math
\mathbf{s}_k^{[m]}
\sim
p\left(\mathbf{s}_k\mid
\mathbf{s}_{k-1}^{[m]},\mathbf{u}_k\right).
```

This can waste particles when motion uncertainty is large and the landmark sensor is accurate. Many sampled poses may strongly disagree with the measurements and later receive almost zero weight.

FastSLAM 2.0 instead approximates

```math
\mathbf{s}_k^{[m]}
\sim
p\left(
\mathbf{s}_k
\mid
\mathbf{s}_{k-1}^{[m]},
\mathbf{u}_k,
\mathbf{z}_k,
\mathbf{n}_k^{[m]}
\right).
```

The current measurements influence the pose before it is sampled.

### 8.2 Measurement covariance after marginalizing landmark uncertainty

For associated observation $j$, define

```math
Q_j^{[m]}
=
G_{\theta,j}^{[m]}
\Sigma_{n_j}^{[m]}
G_{\theta,j}^{[m]T}
+R_z.
```

This covariance includes both landmark uncertainty and sensor noise.

The innovation evaluated at the motion prediction is

```math
\boldsymbol{\nu}_j^{[m]}
=
\mathbf{z}_j-
\hat{\mathbf{z}}_j^{[m]}.
```

### 8.3 Combining several landmarks in one proposal

The implementation uses all valid associated observations in the same proposal. In information form, the proposal information matrix is

```math
\Lambda_s^{[m]}
=
P_s^{[m]-1}
+
\sum_{j\in\mathcal{V}^{[m]}}
G_{s,j}^{[m]T}
Q_j^{[m]-1}
G_{s,j}^{[m]},
```

where $\mathcal{V}^{[m]}$ is the set of observations that refer to landmarks already initialized in particle $m$.

The proposal covariance is

```math
\Sigma_s^{[m]}
=
\Lambda_s^{[m]-1}.
```

The information-vector correction is

```math
\mathbf{b}_s^{[m]}
=
\sum_{j\in\mathcal{V}^{[m]}}
G_{s,j}^{[m]T}
Q_j^{[m]-1}
\boldsymbol{\nu}_j^{[m]}.
```

The proposal mean is

```math
\boldsymbol{\mu}_s^{[m]}
=
\hat{\mathbf{s}}_k^{[m]}
+
\Sigma_s^{[m]}
\mathbf{b}_s^{[m]}.
```

Finally, the new pose is sampled as

```math
\mathbf{s}_k^{[m]}
\sim
\mathcal{N}\left(
\boldsymbol{\mu}_s^{[m]},
\Sigma_s^{[m]}
\right).
```

This equation shows the main idea of FastSLAM 2.0. The motion prediction gives the prior pose, and the landmark innovations pull the proposal toward poses that better explain the current sensor frame.

### 8.4 New landmarks do not constrain the pose proposal

An observation that creates a new landmark cannot correct the pose using a previously known map position. There is no prior landmark estimate to compare against.

For this reason, if an associated ID is new or invalid for a particle, the implementation sets its proposal Jacobian and innovation to zero. That observation does not modify the proposal mean or covariance for that particle.

The code then adds a fixed log penalty

```math
\log\left(10^{-4}\right)
```

for every observation that cannot use an existing landmark in the proposal. This is an implementation-specific heuristic for the probability of creating a new feature. It is not one of the standard FastSLAM 2.0 equations from the paper.

---

## 9. Proposal importance weight

Even after sampling from the improved proposal, particles still need weights because the proposal is only an approximation to the desired posterior.

For all observations in a sensor frame, the implementation stacks the pose Jacobians and innovations:

```math
G=
\begin{bmatrix}
G_{s,1}\\
G_{s,2}\\
\vdots\\
G_{s,M_z}
\end{bmatrix},
\qquad
\boldsymbol{\nu}=
\begin{bmatrix}
\boldsymbol{\nu}_1\\
\boldsymbol{\nu}_2\\
\vdots\\
\boldsymbol{\nu}_{M_z}
\end{bmatrix}.
```

The measurement covariance is block diagonal:

```math
Q_{\mathrm{block}}
=
\mathrm{blockdiag}
\left(Q_1,Q_2,\ldots,Q_{M_z}\right).
```

The stacked innovation covariance is

```math
C
=
GP_sG^T+Q_{\mathrm{block}}.
```

The proposal log weight is the multivariate Gaussian log density

```math
\log \widetilde{w}^{[m]}
=
-\frac{1}{2}
\left[
\boldsymbol{\nu}^TC^{-1}\boldsymbol{\nu}
+\log|C|
+D\log(2\pi)
\right],
```

where

```math
D=2M_z
```

is the total number of stacked range and bearing components.

The code evaluates this expression with a Cholesky factorization instead of explicitly computing $C^{-1}$. This is more numerically stable.

For new or invalid associations, identity covariance blocks and zero residuals are inserted to keep the vectorized matrix dimensions consistent. The code also applies the fixed new-landmark log penalty described above. The line that would remove the dummy standard-normal constant is currently commented out, so the exact numerical penalty includes that implementation detail.

---

## 10. New landmark initialization

When an observation is not associated with an existing landmark, its global position is initialized from the particle pose.

For particle pose

```math
\mathbf{s}^{[m]}=
\begin{bmatrix}
x^{[m]} & y^{[m]} & \theta^{[m]}
\end{bmatrix}^T
```

and observation $(r,\phi)$, the landmark mean is

```math
\boldsymbol{\mu}_n^{[m]}
=
\begin{bmatrix}
x^{[m]}+r\cos\left(\theta^{[m]}+\phi\right)\\
y^{[m]}+r\sin\left(\theta^{[m]}+\phi\right)
\end{bmatrix}.
```

The initial covariance is obtained by transforming measurement uncertainty into Cartesian landmark coordinates. The implementation uses the inverse of the landmark measurement Jacobian:

```math
\Sigma_n^{[m]}
=
G_\theta^{-1}
R_z
G_\theta^{-T}.
```

This is valid when $G_\theta$ is invertible. The robot pose is treated as fixed inside the particle, which is consistent with the Rao-Blackwellized FastSLAM representation. Pose uncertainty is represented across particles and by the pose proposal, not inside each individual landmark covariance.

---

## 11. EKF update for an existing landmark

Once the pose has been sampled, each observation associated with an already-seen landmark performs a standard EKF correction.

The predicted measurement is

```math
\hat{\mathbf{z}}
=g\left(\mathbf{s}^{[m]},\boldsymbol{\mu}_n^{[m]-}\right).
```

The innovation is

```math
\boldsymbol{\nu}
=
\mathbf{z}-\hat{\mathbf{z}},
```

with the bearing component angle-normalized.

The innovation covariance is

```math
S
=
G_\theta
\Sigma_n^{[m]-}
G_\theta^T
+R_z.
```

The Kalman gain is

```math
K
=
\Sigma_n^{[m]-}
G_\theta^T
S^{-1}.
```

The landmark mean is corrected by

```math
\boldsymbol{\mu}_n^{[m]+}
=
\boldsymbol{\mu}_n^{[m]-}
+K\boldsymbol{\nu}.
```

The covariance is corrected by

```math
\Sigma_n^{[m]+}
=
\left(I-KG_\theta\right)
\Sigma_n^{[m]-}.
```

Only the observed landmark is updated. All other landmark EKFs in that particle remain unchanged.

The implementation can optionally add a small covariance inflation after the update:

```math
\Sigma_n^{[m]+}
\leftarrow
\Sigma_n^{[m]+}
+\lambda I,
```

where $\lambda$ is `landmark_covariance_inflation`.

---

## 12. Missed-detection weighting

A particle should become less likely when it predicts that a landmark is visible but the sensor frame does not contain that landmark.

For each particle, the code first identifies landmarks that:

1. Have already been seen by that particle.
2. Were not associated with any observation in the current sensor frame.
3. Are within `sensor_max_range`, if a maximum range is configured.
4. Are within `sensor_fov`, if a field of view is configured.

Let $N_{\mathrm{miss}}^{[m]}$ be the number of such landmarks. The log-weight contribution is

```math
\Delta\log w_{\mathrm{miss}}^{[m]}
=
N_{\mathrm{miss}}^{[m]}
\log p_{\mathrm{miss}},
```

where $p_{\mathrm{miss}}$ is `missed_detection_prob`.

Because

```math
0<p_{\mathrm{miss}}<1,
```

its logarithm is negative. A particle that expects many missing landmarks receives a stronger penalty.

This logic must only run for a real landmark sensor frame. The vehicle EKF may run many times between landmark frames, but those intermediate calls do not represent failed detections. This is why `apply_missed_detection=False` is important for high-rate motion-only updates.

The official FastSLAM 2.0 paper describes a fuller feature-existence filter based on log odds. The current implementation does not maintain a separate existence probability or delete weak landmarks. It only changes particle weights based on missed detections.

---

## 13. Particle-weight update

The implementation stores weights in logarithmic form. For particle $m$,

```math
\log w_k^{[m]}
=
\log w_{k-1}^{[m]}
+
\log \widetilde{w}_{\mathrm{proposal}}^{[m]}
+
\Delta\log w_{\mathrm{miss}}^{[m]}.
```

Using log weights prevents very small probabilities from underflowing to zero.

The normalized log weights are computed with the log-sum-exp idea:

```math
\log \bar{w}^{[m]}
=
\log w^{[m]}
-
\log\left(
\sum_j e^{\log w^{[j]}}
\right).
```

The implementation subtracts the largest log weight before exponentiation for numerical stability.

---

## 14. Effective particle count and resampling

After normalization, the ordinary weights are

```math
\bar{w}^{[m]}=e^{\log \bar{w}^{[m]}}.
```

The effective number of particles is

```math
N_{\mathrm{eff}}
=
\frac{1}{
\sum_{m=1}^{M}
\left(\bar{w}^{[m]}\right)^2
}.
```

If all particles have equal weight, then

```math
N_{\mathrm{eff}}\approx M.
```

If only a few particles carry most of the probability, then $N_{\mathrm{eff}}$ becomes small.

Resampling is triggered when

```math
N_{\mathrm{eff}}
<
\eta_{\mathrm{resample}}M,
```

where `resample_neff_fraction` is $\eta_{\mathrm{resample}}$.

The code performs categorical resampling with replacement. It also copies the current best particle into index zero, which provides a simple form of elitism. After resampling, all log weights are reset to

```math
-\log M.
```

---

## 15. Reported pose and map

The reported robot pose is the pose of the highest-weight particle, not the weighted mean of all particle poses.

If the best particle index is $m^*$, then

```math
\hat{\mathbf{s}}=\mathbf{s}^{[m^*]}.
```

The reported pose covariance is calculated from the weighted spread of all particles around the best-particle pose:

```math
P_{\mathrm{reported}}
=
\sum_{m=1}^{M}
\bar{w}^{[m]}
\Delta\mathbf{s}^{[m]}
\Delta\mathbf{s}^{[m]T},
```

where

```math
\Delta\mathbf{s}^{[m]}
=
\begin{bmatrix}
x^{[m]}-\hat{x}\\
y^{[m]}-\hat{y}\\
\mathrm{wrap}\left(\theta^{[m]}-\hat{\theta}\right)
\end{bmatrix}.
```

The returned map is also taken from the best particle. Only landmark IDs marked as seen in that particle are included.

---

## 16. Complete update sequence

For one call to `update(u, observations, dt)`, the implementation follows this order.

### 16.1 Common first steps

1. Check the implementation-specific loop-closure flag.
2. Predict one deterministic pose per particle for data association.
3. Associate every observation independently in every particle.
4. Propagate the motion mean and pose covariance.

### 16.2 If there are no landmark observations

1. Keep the propagated motion mean as the particle pose.
2. Keep the accumulated pose covariance.
3. Return immediately.
4. Do not update map EKFs.
5. Do not change particle weights.
6. Do not apply missed-detection penalties.
7. Do not resample.

This is the normal behavior for the many high-rate EKF ticks between two lower-rate landmark frames.

### 16.3 If landmark observations are available

1. Build the FastSLAM 2.0 proposal from all valid existing-landmark associations.
2. Sample one corrected pose for every particle.
3. Add the proposal log likelihood to the particle weight.
4. Initialize new landmarks.
5. EKF-update already-seen landmarks.
6. Apply missed-detection penalties if enabled.
7. Normalize the log weights.
8. Compute $N_{\mathrm{eff}}$.
9. Resample if the particle set has become too concentrated.

---

## 17. Main parameters

| Parameter | Meaning |
|---|---|
| `motion_noise` | standard deviations of $v_x$, $v_y$, and $\omega_z$ |
| `range_noise_std` | range measurement standard deviation |
| `bearing_noise_std` | bearing measurement standard deviation |
| `n_particles` | number of particle hypotheses |
| `mahalanobis_gate` | maximum squared Mahalanobis distance for association |
| `sensor_max_range` | maximum range used by missed-detection logic |
| `sensor_fov` | angular field of view used by missed-detection logic |
| `missed_detection_prob` | probability assigned to an expected but absent detection |
| `resample_neff_fraction` | resampling threshold as a fraction of particle count |
| `association_covariance_floor` | optional covariance floor used during association |
| `pose_covariance_floor` | minimum pose covariance diagonal |
| `pose_covariance_ceiling` | maximum covariance diagonal used by the generic stabilizer |
| `proposal_regularization` | small diagonal term used in proposal matrices |
| `proposal_covariance_retention` | fraction of proposal covariance retained after sampling |
| `landmark_covariance_floor` | minimum landmark covariance diagonal |
| `landmark_covariance_inflation` | covariance added after landmark correction |

---
