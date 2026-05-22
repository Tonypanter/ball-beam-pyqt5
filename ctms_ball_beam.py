import numpy as np
import control as ctrl
import matplotlib.pyplot as plt

# =====================================================
# CTMS Ball & Beam (System Modeling) parameters
# https://ctms.engin.umich.edu/CTMS/index.php?example=BallBeam&section=SystemModeling
# =====================================================
m = 0.11      # kg
R = 0.015     # m  (ball radius)
d = 0.03      # m  (lever arm offset)
L = 1.0       # m  (beam length)
g = 9.8       # m/s^2 (CTMS uses 9.8)
J = 9.99e-6   # kg*m^2 (CTMS given value)

# =====================================================
# Plant transfer function: P(s) = R(s)/Theta(s) = k / s^2
# NOTE about sign:
# If you want the step to go "up" like some plots, use +k. If you want it "down", use -k.
# Here we use +k to match the "rising" step-response style.
# =====================================================
k = (m * g * d) / (L * (J / (R**2) + m))   # <-- +k (change sign if needed)

s = ctrl.tf([1, 0], [1])
P = ctrl.tf([k], [1, 0, 0])  # k / s^2

print("=====================================================")
print("Plant P(s) = k/s^2, k =", k)
print(P)
print("=====================================================")

# =====================================================
# Open-loop plots (Plant only)
# =====================================================
plt.figure()
ctrl.pzmap(P, plot=True, grid=True)
plt.title("Open-loop Pole-Zero Map (Plant P(s))")
plt.grid(True)

t_ol = np.linspace(0, 10, 1000)
t_ol, y_ol = ctrl.step_response(P, T=t_ol)

plt.figure()
plt.plot(t_ol, y_ol)
plt.xlabel("Time [s]")
plt.ylabel("Ball position r [m]")
plt.title("Open-loop Step Response (Plant P(s))")
plt.grid(True)

# =====================================================
# DESIGN CRITERIA:
# Settling time < 3s
# Overshoot < 5%
#
# From OAR_PR_07:
# - For sigma_m = 5% -> zeta approx 0.7 and phase margin gamma approx 65 deg
# - Gain selection steps via Bode: choose K so that |G0(jw)|=1 at phase = -180 + gamma
# =====================================================
Ts_max = 3.0
Mp_max = 0.05  # 5%

# Convert overshoot to damping ratio (standard 2nd-order relationship)
zeta = -np.log(Mp_max) / np.sqrt(np.pi**2 + (np.log(Mp_max))**2)

# Phase margin target (approx from script: for 5% overshoot ~ 65°)
gamma_deg = 65.0

# For speed: choose a target wn that *tends* to satisfy Ts<3s (2% approx)
wn_target = 4.0 / (zeta * Ts_max)
print("\nTargets:")
print("Mp_max =", Mp_max, "=> zeta =", zeta)
print("Ts_max =", Ts_max, "=> wn_target ~", wn_target)
print("gamma target ~", gamma_deg, "deg")

# =====================================================
# Phase-lead / PD structure:
# C_base(s) = (s + z)
# Then total controller: C(s) = K * (s + z)
#
# You can tune z to match your professor's plots.
# Start with z around wn_target (reasonable starting point).
# =====================================================
z = wn_target   # <-- you can try z = 0.5*wn_target, wn_target, 2*wn_target, etc.
C_base = (s + z)

# Open-loop (without gain K yet): L0(s) = C_base(s) * P(s)
L0 = C_base * P

# =====================================================
# BODE METHOD TO COMPUTE K (from script steps):
# Find frequency w* where phase(L0(jw*)) = -180 + gamma
# Then K = 1 / |L0(jw*)|
# =====================================================
w = np.logspace(-2, 3, 5000)  # frequency grid (adjust if needed)

mag, phase, omega = ctrl.bode(L0, w, plot=False)  # mag dimensionless, phase in rad
phase_deg = np.unwrap(phase) * 180 / np.pi

target_phase = -180.0 + gamma_deg

# Find omega where phase is closest to target_phase
idx = int(np.argmin(np.abs(phase_deg - target_phase)))
w_star = omega[idx]
mag_star = mag[idx]

# Gain K to make magnitude 1 (0 dB) at w_star
K_gain = 1.0 / mag_star

print("\n=====================================================")
print("Bode-based gain selection (per OAR_PR_07 steps):")
print("Chosen zero z =", z)
print("Target phase =", target_phase, "deg")
print("Found w* =", w_star, "rad/s")
print("|L0(jw*)| =", mag_star, "=> K =", K_gain)
print("=====================================================")

# Full controller and open-loop with gain
C = K_gain * C_base
L = C * P

# Closed-loop transfer function (unity feedback)
T = ctrl.feedback(L, 1)

# =====================================================
# Plots: Bode, closed-loop pole-zero map, step response
# =====================================================
plt.figure()
ctrl.bode_plot(L, dB=True, deg=True, omega_limits=(1e-2, 1e3))
plt.suptitle("Open-loop Bode Plot L(s) = K(s+z)P(s)")

plt.figure()
ctrl.pzmap(T, plot=True, grid=True)
plt.title("Closed-loop Pole-Zero Map T(s)")
plt.grid(True)

t_cl = np.linspace(0, 10, 2000)
t_cl, y_cl = ctrl.step_response(T, T=t_cl)

plt.figure()
plt.plot(t_cl, y_cl)
plt.xlabel("Time [s]")
plt.ylabel("Ball position r [m]")
plt.title("Closed-loop Step Response (with Bode-designed K)")
plt.grid(True)

# =====================================================
# Measure Mp and Ts from simulated closed-loop response
# =====================================================
y_final = y_cl[-1]
y_peak = np.max(y_cl)
Mp_meas = np.nan
if abs(y_final) > 1e-12:
    Mp_meas = (y_peak - y_final) / y_final

band = 0.02 * abs(y_final)  # 2% band
Ts_meas = np.nan
if abs(y_final) > 1e-12:
    idxs = np.where(np.abs(y_cl - y_final) <= band)[0]
    if idxs.size > 0:
        for i in idxs:
            if np.all(np.abs(y_cl[i:] - y_final) <= band):
                Ts_meas = t_cl[i]
                break

print("\n=====================================================")
print("Measured closed-loop performance (simulation):")
print("Final value =", y_final)
print("Measured overshoot Mp =", (Mp_meas * 100) if not np.isnan(Mp_meas) else Mp_meas, "%")
print("Measured settling time Ts =", Ts_meas, "s (2% criterion)")
print("Criteria: Ts < 3s, Mp < 5%")
print("=====================================================")

plt.show(block=True)
input("Press Enter to exit...")
