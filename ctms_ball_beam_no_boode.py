import numpy as np
import control as ctrl
import matplotlib.pyplot as plt

print("\n=== METODA: PT2 aproksimacija + analitički izračun K (bez Bode) ===")
print("Izvor: PT2 aproksimacija dominantnog para polova (OAR_PR_07) + potreba za PD/lead za k/s^2 (Opis.docx).")

# =====================================================
# CTMS Ball & Beam (System Modeling) plant: P(s) = k/s^2
# (znak k definira smjer; ovdje uzimamo +k da step ide "gore")
# =====================================================
m = 0.11
R = 0.015
d = 0.03
L = 1.0
g = 9.8
J = 9.99e-6

k = (m * g * d) / (L * (J / (R**2) + m))
P = ctrl.tf([k], [1, 0, 0])  # k/s^2
s = ctrl.tf([1, 0], [1])

print("\nPlant P(s) = k/s^2:")
print(P)
print("k =", k)

# =====================================================
# Dizajnerski kriteriji
# =====================================================
Ts_max = 3.0
Mp_max = 0.05

# Overshoot -> zeta
zeta = -np.log(Mp_max) / np.sqrt(np.pi**2 + (np.log(Mp_max))**2)

# Settling time (2%) -> wn
wn = 4.0 / (zeta * Ts_max)

print("\nZadani kriteriji: Ts < 3 s, Overshoot < 5%")
print("Izračun: zeta =", zeta, ", wn =", wn)

# =====================================================
# Regulator (PD/lead): C(s) = K*(s+z)
# Analitičko izjednačavanje karakteristične jednadžbe:
#   za unity feedback: 1 + C(s)P(s) = 0
#   s^2 + K*k*s + K*k*z = 0
# Usporedi s: s^2 + 2*zeta*wn*s + wn^2
# => K*k = 2*zeta*wn
# => K*k*z = wn^2
# Ako uzmemo z = wn/(2*zeta), oba uvjeta su istovremeno zadovoljena.
# =====================================================
z = wn / (2 * zeta)
K_gain = (2 * zeta * wn) / k

C = K_gain * (s + z)
L_open = C * P
T_cl = ctrl.feedback(L_open, 1)

print("\nRegulator C(s) = K*(s+z)")
print("z =", z)
print("K =", K_gain)

# =====================================================
# Grafovi: pzmap i step
# =====================================================
plt.figure()
ctrl.pzmap(P, plot=True, grid=True)
plt.title("Open-loop Pole-Zero Map (Plant P(s))")
plt.grid(True)

t = np.linspace(0, 10, 1200)
t_ol, y_ol = ctrl.step_response(P, T=t)
plt.figure()
plt.plot(t_ol, y_ol)
plt.xlabel("Time [s]")
plt.ylabel("r [m]")
plt.title("Open-loop Step Response (Plant)")
plt.grid(True)

plt.figure()
ctrl.pzmap(T_cl, plot=True, grid=True)
plt.title("Closed-loop Pole-Zero Map (PT2-analytic PD/lead)")
plt.grid(True)

t_cl, y_cl = ctrl.step_response(T_cl, T=t)
plt.figure()
plt.plot(t_cl, y_cl)
plt.xlabel("Time [s]")
plt.ylabel("r [m]")
plt.title("Closed-loop Step Response (PT2-analytic PD/lead)")
plt.grid(True)

# =====================================================
# Mjerenje Mp i Ts iz odziva
# =====================================================
y_final = y_cl[-1]
y_peak = np.max(y_cl)
Mp_meas = np.nan if abs(y_final) < 1e-12 else (y_peak - y_final) / y_final

band = 0.02 * abs(y_final)
Ts_meas = np.nan
if abs(y_final) > 1e-12:
    idxs = np.where(np.abs(y_cl - y_final) <= band)[0]
    if idxs.size > 0:
        for i in idxs:
            if np.all(np.abs(y_cl[i:] - y_final) <= band):
                Ts_meas = t_cl[i]
                break

print("\n--- Rezultat (simulacija) ---")
print("Final value =", y_final)
print("Measured Overshoot =", Mp_meas * 100, "%")
print("Measured Settling time =", Ts_meas, "s (2% kriterij)")

plt.show(block=True)
input("Press Enter to exit...")
