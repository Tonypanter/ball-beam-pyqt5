import numpy as np
import control as ctrl
import matplotlib.pyplot as plt

# =====================================================
# CTMS Ball & Beam system parameters
# =====================================================
m = 0.11        # Mass of the ball [kg]
r = 0.015      # Radius of the ball [m]
g = 9.81       # Gravitational acceleration [m/s^2]

# Moment of inertia of the ball (solid sphere)
J = 2/5 * m * r**2


# =====================================================
# State-space model (linearized CTMS model)
#
# State vector:
# x1 = ball position [m]
# x2 = ball velocity [m/s]
# x3 = beam angle [rad]
# x4 = beam angular velocity [rad/s]
#
# Input:
# u = beam angle (step input)
#
# Output:
# y = ball position
# =====================================================
A = np.array([
    [0, 1, 0, 0],
    [0, 0, (m * g) / (m + J / r**2), 0],
    [0, 0, 0, 1],
    [0, 0, 0, 0]
])

B = np.array([
    [0],
    [0],
    [0],
    [1]
])

C = np.array([[1, 0, 0, 0]])   # Output is ball position
D = np.array([[0]])


# =====================================================
# Create state-space system using Python Control Library
# =====================================================
system = ctrl.ss(A, B, C, D)


# =====================================================
# Step response simulation
# Step input represents a sudden change in beam angle
# =====================================================
t = np.linspace(0, 10, 500)          # Simulation time [s]
t, y = ctrl.step_response(system, T=t)


# =====================================================
# Plot results
# =====================================================
plt.plot(t, y)
plt.xlabel("Time [s]")
plt.ylabel("Ball position [m]")
plt.title("CTMS Ball & Beam - Step Response")
plt.grid()
plt.show()
# =====================================================
# PID controller
# =====================================================

Kp = 0.03
Kd = 2

pid = ctrl.tf([Kd, Kp], [1])
# =====================================================
# Closed-loop system with PID controller
# =====================================================
closed_loop = ctrl.feedback(pid * system, 1)

t = np.linspace(0, 10, 500)
t, y = ctrl.step_response(closed_loop, T=t)
# =====================================================
plt.figure()
plt.plot(t, y)
plt.xlabel("Time [s]")
plt.ylabel("Ball position [m]")
plt.title("CTMS Ball & Beam - Closed-loop Step Response (PD)")
plt.grid()
plt.show()
