# Pendulum Simulator

An interactive simulation of a damped, nonlinear pendulum in Python.

![Dashboard](pendulum_dashboard.png)

## Features
- Solves θ'' = −(g/L) sin θ − b θ' with the semi-implicit (Euler–Cromer) method
- Sliders for starting angle, length, gravity and damping
- Plots of angle, energy and phase space
- Time-step accuracy test (undamped): at 60°, maximum energy error falls from about 3.0% (dt = 0.02 s) to 0.15% (dt = 0.001 s)

## Note
The period and dashed curve used for comparison come from the small-angle approximation, so they differ from the simulation at large angles.
