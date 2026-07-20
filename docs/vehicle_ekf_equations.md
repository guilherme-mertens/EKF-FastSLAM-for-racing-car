# Vehicle EKF Model and Sensor Jacobians

This document defines an EKF for the state

```math
\mathbf{x}=\begin{bmatrix}
v_x & v_y & r & a_x & a_y & s_{FL} & s_{FR} & s_{RL} & s_{RR}
\end{bmatrix}^T.
```

The wheel order is always

```math
[FL,FR,RL,RR].
```

The inputs are steering angle $\delta$ and wheel torques

```math
\boldsymbol{\tau}=\begin{bmatrix}
\tau_{FL}&\tau_{FR}&\tau_{RL}&\tau_{RR}
\end{bmatrix}^T.
```

Main parameters:

| Symbol | Meaning |
|---|---|
| $R$ | tire radius |
| $I_{\omega,i}$ | rotational inertia of wheel $i$ |
| $I_z$ | vehicle yaw inertia |
| $l_f$ | CG to front axle distance |
| $l_r$ | CG to rear axle distance |
| $b$ | track width |
| $C_{\sigma,i}$ | longitudinal slip stiffness of wheel $i$ |
| $C_{\alpha,i}$ | cornering stiffness of wheel $i$ |

Long expressions are repeated explicitly so the equations can be read locally without jumping back to helper definitions.

---

## 1. Wheel longitudinal contact speeds

The longitudinal speed at each tire contact patch, expressed along the wheel rolling direction, is

```math
\begin{aligned}
v_{wx,FL} &= \left(v_x-\frac{b}{2}r\right)\cos\delta + \left(v_y+l_f r\right)\sin\delta,\\
v_{wx,FR} &= \left(v_x+\frac{b}{2}r\right)\cos\delta + \left(v_y+l_f r\right)\sin\delta,\\
v_{wx,RL} &= v_x-\frac{b}{2}r,\\
v_{wx,RR} &= v_x+\frac{b}{2}r.
\end{aligned}
```

These are the terms that multiply $(s_i+1)/R$ in the wheel encoder model.

---

## 2. Slip angles and tire forces

Use `atan2(y,x)` in implementation.

```math
\begin{aligned}
\alpha_{FL} &= \delta - \mathrm{atan2}\left(v_y+l_f r,\ v_x-\frac{b}{2}r\right),\\
\alpha_{FR} &= \delta - \mathrm{atan2}\left(v_y+l_f r,\ v_x+\frac{b}{2}r\right),\\
\alpha_{RL} &= -\mathrm{atan2}\left(v_y-l_r r,\ v_x-\frac{b}{2}r\right),\\
\alpha_{RR} &= -\mathrm{atan2}\left(v_y-l_r r,\ v_x+\frac{b}{2}r\right).
\end{aligned}
```

The tire forces are linear in slip ratio and slip angle:

```math
\begin{aligned}
F_{x,FL} &= C_{\sigma,FL}s_{FL}, & F_{y,FL} &= C_{\alpha,FL}\alpha_{FL},\\
F_{x,FR} &= C_{\sigma,FR}s_{FR}, & F_{y,FR} &= C_{\alpha,FR}\alpha_{FR},\\
F_{x,RL} &= C_{\sigma,RL}s_{RL}, & F_{y,RL} &= C_{\alpha,RL}\alpha_{RL},\\
F_{x,RR} &= C_{\sigma,RR}s_{RR}, & F_{y,RR} &= C_{\alpha,RR}\alpha_{RR}.
\end{aligned}
```

If your lateral-force sign convention is opposite, absorb that sign into $C_{\alpha,i}$.

---

## 3. Continuous-time process model

The vehicle kinematics are

```math
\begin{aligned}
\dot v_x &= a_x + r v_y,\\
\dot v_y &= a_y - r v_x,\\
\dot r &= \frac{M_z}{I_z},\\
\dot a_x &= n_{a_x},\\
\dot a_y &= n_{a_y}.
\end{aligned}
```

The yaw moment is

```math
\begin{aligned}
M_z ={}& l_f\left[\cos\delta\left(F_{y,FL}+F_{y,FR}\right)+\sin\delta\left(F_{x,FL}+F_{x,FR}\right)\right]\\
&-l_r\left(F_{y,RL}+F_{y,RR}\right)\\
&+\frac{b}{2}\left[\sin\delta\left(F_{y,FL}-F_{y,FR}\right)+\cos\delta\left(F_{x,FR}-F_{x,FL}\right)+F_{x,RR}-F_{x,RL}\right].
\end{aligned}
```

The slip-ratio dynamics are written explicitly for each wheel:

```math
\dot s_{FL}=
\frac{
\frac{R\tau_{FL}}{I_{\omega,FL}}
-
\frac{C_{\sigma,FL}R^2}{I_{\omega,FL}}s_{FL}
-
a_x(s_{FL}+1)
}{
\left(v_x-\frac{b}{2}r\right)\cos\delta + \left(v_y+l_f r\right)\sin\delta
}
+n_{s_{FL}},
```

```math
\dot s_{FR}=
\frac{
\frac{R\tau_{FR}}{I_{\omega,FR}}
-
\frac{C_{\sigma,FR}R^2}{I_{\omega,FR}}s_{FR}
-
a_x(s_{FR}+1)
}{
\left(v_x+\frac{b}{2}r\right)\cos\delta + \left(v_y+l_f r\right)\sin\delta
}
+n_{s_{FR}},
```

```math
\dot s_{RL}=
\frac{
\frac{R\tau_{RL}}{I_{\omega,RL}}
-
\frac{C_{\sigma,RL}R^2}{I_{\omega,RL}}s_{RL}
-
a_x(s_{RL}+1)
}{
v_x-\frac{b}{2}r
}
+n_{s_{RL}},
```

```math
\dot s_{RR}=
\frac{
\frac{R\tau_{RR}}{I_{\omega,RR}}
-
\frac{C_{\sigma,RR}R^2}{I_{\omega,RR}}s_{RR}
-
a_x(s_{RR}+1)
}{
v_x+\frac{b}{2}r
}
+n_{s_{RR}}.
```

The $C_{\sigma,i}$ term is negative and contains $R^2$.

For a forward-Euler EKF prediction with sample time $dt$,

```math
\mathbf{x}_{k+1}^{-}=\mathbf{x}_k^{+}+dt\,\mathbf{f}(\mathbf{x}_k^{+},\mathbf{u}_k),
```

```math
\mathbf{F}_k \approx \mathbf{I}+dt\,\mathbf{A}_k,
\qquad
\mathbf{A}_k=\left.\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right|_{\mathbf{x}_k^+,\mathbf{u}_k}.
```

---

## 4. Process-model Jacobian

State ordering:

```math
[v_x,v_y,r,a_x,a_y,s_{FL},s_{FR},s_{RL},s_{RR}].
```

The continuous-time Jacobian has the structure

```math
\mathbf{A}=\begin{bmatrix}
0&r&v_y&1&0&0&0&0&0\\
-r&0&-v_x&0&1&0&0&0&0\\
A_{r,v_x}&A_{r,v_y}&A_{r,r}&0&0&A_{r,s_{FL}}&A_{r,s_{FR}}&A_{r,s_{RL}}&A_{r,s_{RR}}\\
0&0&0&0&0&0&0&0&0\\
0&0&0&0&0&0&0&0&0\\
A_{s_{FL},v_x}&A_{s_{FL},v_y}&A_{s_{FL},r}&A_{s_{FL},a_x}&0&A_{s_{FL},s_{FL}}&0&0&0\\
A_{s_{FR},v_x}&A_{s_{FR},v_y}&A_{s_{FR},r}&A_{s_{FR},a_x}&0&0&A_{s_{FR},s_{FR}}&0&0\\
A_{s_{RL},v_x}&A_{s_{RL},v_y}&A_{s_{RL},r}&A_{s_{RL},a_x}&0&0&0&A_{s_{RL},s_{RL}}&0\\
A_{s_{RR},v_x}&A_{s_{RR},v_y}&A_{s_{RR},r}&A_{s_{RR},a_x}&0&0&0&0&A_{s_{RR},s_{RR}}
\end{bmatrix}.
```

All symbols appearing in this matrix are given explicitly in the next subsections.

### 4.1 Yaw-rate row

The yaw-rate row depends on the derivatives of the lateral tire forces. These derivatives are explicit below.

For the front-left wheel:

```math
\begin{aligned}
\frac{\partial F_{y,FL}}{\partial v_x}
&=C_{\alpha,FL}\frac{v_y+l_f r}{\left(v_x-\frac{b}{2}r\right)^2+\left(v_y+l_f r\right)^2},\\
\frac{\partial F_{y,FL}}{\partial v_y}
&=-C_{\alpha,FL}\frac{v_x-\frac{b}{2}r}{\left(v_x-\frac{b}{2}r\right)^2+\left(v_y+l_f r\right)^2},\\
\frac{\partial F_{y,FL}}{\partial r}
&=-C_{\alpha,FL}\frac{l_f\left(v_x-\frac{b}{2}r\right)+\frac{b}{2}\left(v_y+l_f r\right)}{\left(v_x-\frac{b}{2}r\right)^2+\left(v_y+l_f r\right)^2}.
\end{aligned}
```

For the front-right wheel:

```math
\begin{aligned}
\frac{\partial F_{y,FR}}{\partial v_x}
&=C_{\alpha,FR}\frac{v_y+l_f r}{\left(v_x+\frac{b}{2}r\right)^2+\left(v_y+l_f r\right)^2},\\
\frac{\partial F_{y,FR}}{\partial v_y}
&=-C_{\alpha,FR}\frac{v_x+\frac{b}{2}r}{\left(v_x+\frac{b}{2}r\right)^2+\left(v_y+l_f r\right)^2},\\
\frac{\partial F_{y,FR}}{\partial r}
&=C_{\alpha,FR}\frac{\frac{b}{2}\left(v_y+l_f r\right)-l_f\left(v_x+\frac{b}{2}r\right)}{\left(v_x+\frac{b}{2}r\right)^2+\left(v_y+l_f r\right)^2}.
\end{aligned}
```

For the rear-left wheel:

```math
\begin{aligned}
\frac{\partial F_{y,RL}}{\partial v_x}
&=C_{\alpha,RL}\frac{v_y-l_r r}{\left(v_x-\frac{b}{2}r\right)^2+\left(v_y-l_r r\right)^2},\\
\frac{\partial F_{y,RL}}{\partial v_y}
&=-C_{\alpha,RL}\frac{v_x-\frac{b}{2}r}{\left(v_x-\frac{b}{2}r\right)^2+\left(v_y-l_r r\right)^2},\\
\frac{\partial F_{y,RL}}{\partial r}
&=C_{\alpha,RL}\frac{l_r\left(v_x-\frac{b}{2}r\right)-\frac{b}{2}\left(v_y-l_r r\right)}{\left(v_x-\frac{b}{2}r\right)^2+\left(v_y-l_r r\right)^2}.
\end{aligned}
```

For the rear-right wheel:

```math
\begin{aligned}
\frac{\partial F_{y,RR}}{\partial v_x}
&=C_{\alpha,RR}\frac{v_y-l_r r}{\left(v_x+\frac{b}{2}r\right)^2+\left(v_y-l_r r\right)^2},\\
\frac{\partial F_{y,RR}}{\partial v_y}
&=-C_{\alpha,RR}\frac{v_x+\frac{b}{2}r}{\left(v_x+\frac{b}{2}r\right)^2+\left(v_y-l_r r\right)^2},\\
\frac{\partial F_{y,RR}}{\partial r}
&=C_{\alpha,RR}\frac{l_r\left(v_x+\frac{b}{2}r\right)+\frac{b}{2}\left(v_y-l_r r\right)}{\left(v_x+\frac{b}{2}r\right)^2+\left(v_y-l_r r\right)^2}.
\end{aligned}
```

Using the derivatives above, the yaw-rate Jacobian entries are

```math
\begin{aligned}
A_{r,v_x}={}&\frac{1}{I_z}\left[
l_f\cos\delta\left(\frac{\partial F_{y,FL}}{\partial v_x}+\frac{\partial F_{y,FR}}{\partial v_x}\right)
-l_r\left(\frac{\partial F_{y,RL}}{\partial v_x}+\frac{\partial F_{y,RR}}{\partial v_x}\right)
+\frac{b}{2}\sin\delta\left(\frac{\partial F_{y,FL}}{\partial v_x}-\frac{\partial F_{y,FR}}{\partial v_x}\right)
\right],\\
A_{r,v_y}={}&\frac{1}{I_z}\left[
l_f\cos\delta\left(\frac{\partial F_{y,FL}}{\partial v_y}+\frac{\partial F_{y,FR}}{\partial v_y}\right)
-l_r\left(\frac{\partial F_{y,RL}}{\partial v_y}+\frac{\partial F_{y,RR}}{\partial v_y}\right)
+\frac{b}{2}\sin\delta\left(\frac{\partial F_{y,FL}}{\partial v_y}-\frac{\partial F_{y,FR}}{\partial v_y}\right)
\right],\\
A_{r,r}={}&\frac{1}{I_z}\left[
l_f\cos\delta\left(\frac{\partial F_{y,FL}}{\partial r}+\frac{\partial F_{y,FR}}{\partial r}\right)
-l_r\left(\frac{\partial F_{y,RL}}{\partial r}+\frac{\partial F_{y,RR}}{\partial r}\right)
+\frac{b}{2}\sin\delta\left(\frac{\partial F_{y,FL}}{\partial r}-\frac{\partial F_{y,FR}}{\partial r}\right)
\right].
\end{aligned}
```

The yaw-rate derivatives with respect to the slip-ratio states are

```math
\begin{aligned}
A_{r,s_{FL}} &= \frac{C_{\sigma,FL}}{I_z}\left(l_f\sin\delta-\frac{b}{2}\cos\delta\right),\\
A_{r,s_{FR}} &= \frac{C_{\sigma,FR}}{I_z}\left(l_f\sin\delta+\frac{b}{2}\cos\delta\right),\\
A_{r,s_{RL}} &= -\frac{b C_{\sigma,RL}}{2I_z},\\
A_{r,s_{RR}} &= \frac{b C_{\sigma,RR}}{2I_z}.
\end{aligned}
```

Also,

```math
\frac{\partial \dot r}{\partial a_x}=0,
\qquad
\frac{\partial \dot r}{\partial a_y}=0.
```

### 4.2 Slip-ratio rows

For the front-left slip-ratio row:

```math
\begin{aligned}
A_{s_{FL},v_x}
&=-\frac{
\left(\frac{R\tau_{FL}}{I_{\omega,FL}}-\frac{C_{\sigma,FL}R^2}{I_{\omega,FL}}s_{FL}-a_x(s_{FL}+1)\right)\cos\delta
}{
\left[\left(v_x-\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right]^2
},\\
A_{s_{FL},v_y}
&=-\frac{
\left(\frac{R\tau_{FL}}{I_{\omega,FL}}-\frac{C_{\sigma,FL}R^2}{I_{\omega,FL}}s_{FL}-a_x(s_{FL}+1)\right)\sin\delta
}{
\left[\left(v_x-\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right]^2
},\\
A_{s_{FL},r}
&=-\frac{
\left(\frac{R\tau_{FL}}{I_{\omega,FL}}-\frac{C_{\sigma,FL}R^2}{I_{\omega,FL}}s_{FL}-a_x(s_{FL}+1)\right)
\left(-\frac{b}{2}\cos\delta+l_f\sin\delta\right)
}{
\left[\left(v_x-\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right]^2
},\\
A_{s_{FL},a_x}
&=-\frac{s_{FL}+1}{\left(v_x-\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta},\\
A_{s_{FL},s_{FL}}
&=-\frac{\frac{C_{\sigma,FL}R^2}{I_{\omega,FL}}+a_x}{\left(v_x-\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta}.
\end{aligned}
```

For the front-right slip-ratio row:

```math
\begin{aligned}
A_{s_{FR},v_x}
&=-\frac{
\left(\frac{R\tau_{FR}}{I_{\omega,FR}}-\frac{C_{\sigma,FR}R^2}{I_{\omega,FR}}s_{FR}-a_x(s_{FR}+1)\right)\cos\delta
}{
\left[\left(v_x+\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right]^2
},\\
A_{s_{FR},v_y}
&=-\frac{
\left(\frac{R\tau_{FR}}{I_{\omega,FR}}-\frac{C_{\sigma,FR}R^2}{I_{\omega,FR}}s_{FR}-a_x(s_{FR}+1)\right)\sin\delta
}{
\left[\left(v_x+\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right]^2
},\\
A_{s_{FR},r}
&=-\frac{
\left(\frac{R\tau_{FR}}{I_{\omega,FR}}-\frac{C_{\sigma,FR}R^2}{I_{\omega,FR}}s_{FR}-a_x(s_{FR}+1)\right)
\left(\frac{b}{2}\cos\delta+l_f\sin\delta\right)
}{
\left[\left(v_x+\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right]^2
},\\
A_{s_{FR},a_x}
&=-\frac{s_{FR}+1}{\left(v_x+\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta},\\
A_{s_{FR},s_{FR}}
&=-\frac{\frac{C_{\sigma,FR}R^2}{I_{\omega,FR}}+a_x}{\left(v_x+\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta}.
\end{aligned}
```

For the rear-left slip-ratio row:

```math
\begin{aligned}
A_{s_{RL},v_x}
&=-\frac{
\frac{R\tau_{RL}}{I_{\omega,RL}}-\frac{C_{\sigma,RL}R^2}{I_{\omega,RL}}s_{RL}-a_x(s_{RL}+1)
}{
\left(v_x-\frac{b}{2}r\right)^2
},\\
A_{s_{RL},v_y}
&=0,\\
A_{s_{RL},r}
&=\frac{\frac{b}{2}\left(\frac{R\tau_{RL}}{I_{\omega,RL}}-\frac{C_{\sigma,RL}R^2}{I_{\omega,RL}}s_{RL}-a_x(s_{RL}+1)\right)}{
\left(v_x-\frac{b}{2}r\right)^2
},\\
A_{s_{RL},a_x}
&=-\frac{s_{RL}+1}{v_x-\frac{b}{2}r},\\
A_{s_{RL},s_{RL}}
&=-\frac{\frac{C_{\sigma,RL}R^2}{I_{\omega,RL}}+a_x}{v_x-\frac{b}{2}r}.
\end{aligned}
```

For the rear-right slip-ratio row:

```math
\begin{aligned}
A_{s_{RR},v_x}
&=-\frac{
\frac{R\tau_{RR}}{I_{\omega,RR}}-\frac{C_{\sigma,RR}R^2}{I_{\omega,RR}}s_{RR}-a_x(s_{RR}+1)
}{
\left(v_x+\frac{b}{2}r\right)^2
},\\
A_{s_{RR},v_y}
&=0,\\
A_{s_{RR},r}
&=-\frac{\frac{b}{2}\left(\frac{R\tau_{RR}}{I_{\omega,RR}}-\frac{C_{\sigma,RR}R^2}{I_{\omega,RR}}s_{RR}-a_x(s_{RR}+1)\right)}{
\left(v_x+\frac{b}{2}r\right)^2
},\\
A_{s_{RR},a_x}
&=-\frac{s_{RR}+1}{v_x+\frac{b}{2}r},\\
A_{s_{RR},s_{RR}}
&=-\frac{\frac{C_{\sigma,RR}R^2}{I_{\omega,RR}}+a_x}{v_x+\frac{b}{2}r}.
\end{aligned}
```

All other entries in the slip-ratio rows are zero.

---

## 5. Sensor models and measurement Jacobians

Each sensor update uses

```math
\mathbf{y}=\mathbf{z}-\mathbf{h}(\mathbf{x}),
\qquad
\mathbf{S}=\mathbf{H}\mathbf{P}^{-}\mathbf{H}^T+\mathbf{R}_m,
\qquad
\mathbf{K}=\mathbf{P}^{-}\mathbf{H}^T\mathbf{S}^{-1}.
```

Here $\mathbf{R}_m$ is the measurement-noise covariance for the current sensor update.

### 5.1 GPS body-frame velocity update

Assuming the GPS velocity is already expressed at the vehicle CG in the body frame,

```math
\mathbf{z}_v=\begin{bmatrix}v_x\\v_y\end{bmatrix}+\mathbf{n}_v.
```

Therefore,

```math
\mathbf{h}_v(\mathbf{x})=\begin{bmatrix}v_x\\v_y\end{bmatrix},
\qquad
\mathbf{H}_v=\begin{bmatrix}
1&0&0&0&0&0&0&0&0\\
0&1&0&0&0&0&0&0&0
\end{bmatrix}.
```

### 5.2 Accelerometer update

```math
\mathbf{z}_a=\begin{bmatrix}a_x\\a_y\end{bmatrix}+\mathbf{n}_a.
```

Therefore,

```math
\mathbf{h}_a(\mathbf{x})=\begin{bmatrix}a_x\\a_y\end{bmatrix},
\qquad
\mathbf{H}_a=\begin{bmatrix}
0&0&0&1&0&0&0&0&0\\
0&0&0&0&1&0&0&0&0
\end{bmatrix}.
```

### 5.3 Gyroscope update

```math
z_r=r+n_r.
```

Therefore,

```math
h_r(\mathbf{x})=r,
\qquad
\mathbf{H}_r=\begin{bmatrix}0&0&1&0&0&0&0&0&0\end{bmatrix}.
```

### 5.4 Wheel encoder updates

The wheel encoders measure angular wheel speed.

For the front-left wheel:

```math
h_{\omega,FL}(\mathbf{x})=
\frac{\left[\left(v_x-\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right](s_{FL}+1)}{R}.
```

```math
\mathbf{H}_{\omega,FL}=\begin{bmatrix}
\frac{s_{FL}+1}{R}\cos\delta &
\frac{s_{FL}+1}{R}\sin\delta &
\frac{s_{FL}+1}{R}\left(-\frac{b}{2}\cos\delta+l_f\sin\delta\right) &
0&0&
\frac{\left(v_x-\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta}{R}&0&0&0
\end{bmatrix}.
```

For the front-right wheel:

```math
h_{\omega,FR}(\mathbf{x})=
\frac{\left[\left(v_x+\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta\right](s_{FR}+1)}{R}.
```

```math
\mathbf{H}_{\omega,FR}=\begin{bmatrix}
\frac{s_{FR}+1}{R}\cos\delta &
\frac{s_{FR}+1}{R}\sin\delta &
\frac{s_{FR}+1}{R}\left(\frac{b}{2}\cos\delta+l_f\sin\delta\right) &
0&0&0&
\frac{\left(v_x+\frac{b}{2}r\right)\cos\delta+\left(v_y+l_f r\right)\sin\delta}{R}&0&0
\end{bmatrix}.
```

For the rear-left wheel:

```math
h_{\omega,RL}(\mathbf{x})=
\frac{\left(v_x-\frac{b}{2}r\right)(s_{RL}+1)}{R}.
```

```math
\mathbf{H}_{\omega,RL}=\begin{bmatrix}
\frac{s_{RL}+1}{R} &
0 &
-\frac{b}{2}\frac{s_{RL}+1}{R} &
0&0&0&0&
\frac{v_x-\frac{b}{2}r}{R}&0
\end{bmatrix}.
```

For the rear-right wheel:

```math
h_{\omega,RR}(\mathbf{x})=
\frac{\left(v_x+\frac{b}{2}r\right)(s_{RR}+1)}{R}.
```

```math
\mathbf{H}_{\omega,RR}=\begin{bmatrix}
\frac{s_{RR}+1}{R} &
0 &
\frac{b}{2}\frac{s_{RR}+1}{R} &
0&0&0&0&0&
\frac{v_x+\frac{b}{2}r}{R}
\end{bmatrix}.
```

If all four wheel encoders are stacked in one update, use these four rows to build $\mathbf{H}_\omega$.

---

## 6. Numerical notes

The slip-ratio dynamics and encoder equations depend on longitudinal contact speed. At very low speed, use a regularized denominator such as

```math
v_{wx,i,\epsilon}=\mathrm{sign}(v_{wx,i})\max\left(|v_{wx,i}|,\epsilon\right),
```

or disable slip-ratio propagation below a chosen speed threshold.
