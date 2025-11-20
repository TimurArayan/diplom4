import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os
import time
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline
from circulatory_system import CirculatorySystem


import matplotlib.animation as animation




###
rho = 1060.0
mu = 4.0e-3 
Pext = 0.0
L = 0.5
A0_cm2 = 0.220
A0 = A0_cm2 * 1e-4
h = 0.0003
E = 700e3
nu = 0.5
beta = (sqrt(pi) * h * E) / (A0 * (1 - nu**2)) 
KR = 8.0 * np.pi * mu / rho * 10

R1 = 3.38e8
R2 = 1.78e9
C = 1.75e-10
P_out_venous = 0.0

Nx = 50
dx = L / (Nx-1)
x = np.linspace(0, L, Nx)


# gravity
g = 9.80665 * 10     # m/s^2
theta = np.pi/3 # angle (rad). set e.g. theta = np.pi/6 for incline/downhill.


circ_system = CirculatorySystem(heart_rate=75)
T_cycle = 60.0 / circ_system.heart_rate  

t_end = T_cycle * 3
CFL = 1

MMHG_TO_PA = 133.322

def Pin_benchmark(t):
    return circ_system.arterial_pressure_graph(t) * MMHG_TO_PA


def P_of_A(A):
    return Pext + beta * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(A0))

def wave_speed_state(A, Q):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2 * rho)) * np.sqrt(A_safe))
    return u, c

def U_to_W(A, Q):
    u, c = wave_speed_state(A, Q)
    return u + 4 * c, u -4 * c

def W_to_U(W1,W2):
    u = (W1 + W2) / 2.0
    c = (W1 - W2) / 8.0
    c_safe = np.maximum(c, 0)
    A = ((c_safe ** 2 * 2 * rho) / beta) ** 2
    Q = A * u
    return A, Q


def inlet_BC_moc(U_internal, Pin, A_guess):
    u_int, c_int = wave_speed_state(U_internal[0], U_internal[1])
    W2_inside = u_int - 4.0 * c_int 

    def eq(A_arr):
        A = A_arr[0]
        c_from_A = np.sqrt((beta / (2 * rho)) * np.sqrt(np.maximum(A, 1e-16)))
        u_from_W2 = W2_inside + 4 * c_from_A
        return P_of_A(A) - Pin

    sol, _, succ, _ = fsolve(eq, [A_guess], full_output = True)

    if succ and sol[0] > 0:
        A_new = sol[0]
        c_new = np.sqrt((beta / (2 * rho)) * np.sqrt(np.maximum(A_new, 1e-16)))
        u_new = W2_inside + 4 * c_new
        Q_new = A_new * u_new
        return np.array([A_new, Q_new])

    return U_internal

def outlet_BC_wk_moc(U_internal, Pc_new, A_guess):
    u_int, c_int = wave_speed_state(U_internal[0], U_internal[1])
    W1_from_inside = u_int + 4.0 * c_int

    def eq(A_arr):
        A = A_arr[0]
        _, c = wave_speed_state(A, 0)
        u = W1_from_inside - 4 * c
        Q = u * A
        P = P_of_A(A)
        return P - Pc_new - Q * R1

    sol, _, succ, _ = fsolve(eq, [A_guess], full_output = True)

    if succ and sol[0] > 0:
        A_new = sol[0]
        _, c_new = wave_speed_state(A_new, 0)
        u_new = W1_from_inside - 4 * c_new
        return np.array([A_new,u_new * A_new])

    return U_internal


def run_simulation_moc():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    U[1, :] = 0
    Pc = P_out_venous
    history = {'t': [], 'U': []}
    t = 0.0
    t_start = time.time()

    while t < t_end:
        u_curr, c_curr = wave_speed_state(U[0, :], U[1, :])
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax
        if t + dt > t_end:
            dt = t_end - t

        W1_old, W2_old = U_to_W(U[0, :], U[1, :])
        x_dep1 = x - (u_curr + c_curr) * dt
        x_dep2 = x - (u_curr - c_curr) * dt
        W1_interp = np.interp(x_dep1, x, W1_old)
        W2_interp = np.interp(x_dep2, x, W2_old)
        A_new, Q_new = W_to_U(W1_interp, W2_interp)

        U_temp = np.vstack([A_new, Q_new])

        Pin_val = Pin_benchmark(t) # Get pressure for inlet
        U_temp[:, 0] = inlet_BC_moc(U_temp[:, 1], Pin_val, U_temp[0, 0])
        Q_L = U_temp[1, -1]
        Pc_new = Pc + (dt / C) * (Q_L - (Pc - P_out_venous) / R2)
        U_temp[:, -1] = outlet_BC_wk_moc(U_temp[:, -2], Pc_new, U_temp[0, -1])
        Pc = Pc_new

        U_temp[1, :] = (U_temp[1, :] + dt * A_new * g * np.sin(theta)) \
                / (1 + dt * KR / np.maximum(A_new, 1e-12))



        U = U_temp
        t += dt
        history['t'].append(t)
        history['U'].append(U.copy())

        if int(t / dt) % 500 == 0:
            print(f"t = {t:.4f} s")


    print(f"Симуляция MoC завершена за {time.time() - t_start:.2f}s")
    return history


def plot_results(history):
    # Константы для преобразования единиц
    PA_TO_MMHG = 1 / 133.322  # Па -> мм рт.ст.
    M3S_TO_MLS = 1e6          # м³/с -> мл/с
    M_TO_MM = 1000            # метры -> миллиметры
    M_TO_MICROM = 1e6         # метры -> микрометры

    times = np.array(history['t'])
    # Удаляем маску, чтобы использовать все временные шаги
    # mask = times >= (t_end - T_cycle) # <-- Эта строка будет удалена или закомментирована
    t_plot = times # Используем все времена
    sort_idx = np.argsort(t_plot)
    t_plot = t_plot[sort_idx]
    U_frames = np.array(history['U'])[sort_idx] # Используем все фреймы

    # Преобразование давлений в мм рт.ст.
    P_mid = P_of_A(U_frames[:, 0, Nx // 2]) * PA_TO_MMHG
    P_in = P_of_A(U_frames[:, 0, 0]) * PA_TO_MMHG
    P_out = P_of_A(U_frames[:, 0, -1]) * PA_TO_MMHG
    delta_P = (P_in - P_out)
    
    # Преобразование расхода в мл/с
    Q_mid = U_frames[:, 1, Nx // 2] * M3S_TO_MLS
    
    # Преобразование радиусов в миллиметры
    r_mid_m = np.sqrt(U_frames[:, 0, Nx // 2] / pi)
    r_min_m = np.min(r_mid_m)
    delta_r = (r_mid_m - r_min_m) * M_TO_MM

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.8))
    fig.suptitle("MOC", fontsize=16)

    # График (a) - давление на входе в мм рт.ст.
    axs[0, 0].plot(t_plot, P_in, color='red', label='in')
    axs[0, 0].plot(t_plot, P_mid, color='green', label='mid')
    axs[0, 0].plot(t_plot, P_out, color='blue', label='out')
    axs[0, 0].set_title("(a) Inlet Pressure")
    axs[0, 0].set_ylabel("P (мм рт.ст.)")
    axs[0, 0].set_ylim(60, 140)
    axs[0, 0].legend()
    axs[0, 0].grid(True)
    axs[0, 0].set_ylim(40, 160)

    # График (b) - разность давлений в мм рт.ст.
    axs[0, 1].plot(t_plot, delta_P)
    axs[0, 1].set_title("(b) Pressure Difference (Inlet - Outlet)")
    axs[0, 1].set_ylabel("ΔP (мм рт.ст.)")
    axs[0, 1].grid(True)
    axs[0, 1].set_ylim(-120, 120)

    # График (c) - расход в средней точке в мл/с
    axs[1, 0].plot(t_plot, Q_mid)
    axs[1, 0].set_title("(c) Flow at Midpoint")
    axs[1, 0].set_ylabel("Q (мл/с)")
    axs[1, 0].grid(True)
    axs[1, 0].set_ylim(-20, 50)

    # График (d) - изменение радиуса в миллиметрах
    axs[1, 1].plot(t_plot, delta_r)
    axs[1, 1].set_title("(d) Radius Change at Midpoint")
    axs[1, 1].set_ylabel("Δr (мм)")
    axs[1, 1].grid(True)
    axs[1, 1].set_ylim(0, 0.5)

    for ax in axs.flat:
        ax.set_xlabel("t (с)")
        ax.set_xlim(0, t_end)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("real2_moc.png")
    plt.show()

from matplotlib.animation import FuncAnimation, FFMpegWriter

from matplotlib.animation import FuncAnimation, FFMpegWriter

def animate_space(history, save=True, frame_step=10):
    print(f"Preparing animation (using every {frame_step}-th frame)...")

    PA_TO_MMHG = 1 / 133.322
    M3S_TO_MLS = 1e6
    M_TO_MM = 1000

    times = np.array(history['t'])
    U_frames = np.array(history['U'])  # shape (Nt, 2, Nx)

    # уменьшаем количество кадров
    frames = np.arange(0, len(times), frame_step)

    fig, axs = plt.subplots(3, 1, figsize=(10, 10))
    axP, axQ, axR = axs

    lineP, = axP.plot([], [], lw=2)
    lineQ, = axQ.plot([], [], lw=2)
    lineR, = axR.plot([], [], lw=2)

    axP.set_ylabel("P(x), мм рт.ст.")
    axQ.set_ylabel("Q(x), мл/с")
    axR.set_ylabel("r(x), мм")

    for ax in axs:
        ax.set_xlim(x[0], x[-1])
        ax.grid(True)

    allP = P_of_A(U_frames[:, 0, :]) * PA_TO_MMHG
    allQ = U_frames[:, 1, :] * M3S_TO_MLS
    allR = np.sqrt(U_frames[:, 0, :] / pi) * M_TO_MM

    axP.set_ylim(allP.min()*0.95, allP.max()*1.05)
    axQ.set_ylim(allQ.min()*0.95, allQ.max()*1.05)
    axR.set_ylim(allR.min()*0.95, allR.max()*1.05)

    title = fig.suptitle("")

    def update(frame):
        Ux = U_frames[frame]
        A = Ux[0]
        Q = Ux[1]

        P_x = P_of_A(A) * PA_TO_MMHG
        Q_x = Q * M3S_TO_MLS
        r_x = np.sqrt(A / pi) * M_TO_MM

        lineP.set_data(x, P_x)
        lineQ.set_data(x, Q_x)
        lineR.set_data(x, r_x)

        title.set_text(f"t = {times[frame]:.3f} s")

        return lineP, lineQ, lineR, title

    anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=False)

    if save:
        print("Saving MP4 (via ffmpeg)...")
        anim.save("muscl_space_animation.mp4",
                  writer="ffmpeg",
                  fps=20,
                  dpi=150)
        print("MP4 saved.")

    #plt.show()




def plot_results_x(history, T_cycle):
    PA_TO_MMHG = 1 / 133.322        # Па → мм рт.ст.
    M3S_TO_MLS = 1e6               # м³/с → мл/с

    times = np.array(history['t'])
    U_frames = np.array(history['U'])

    # ---- 4 фазы цикла ----
    phases = [0.0, T_cycle/4, T_cycle/2, 3*T_cycle/4]
    phase_labels = ["t=0", "t=T/4", "t=T/2", "t=3T/4"]

    # ---- выбираем ближайшие кадры ----
    frame_ids = []
    for tp in phases:
        idx = np.argmin(np.abs(times - tp))
        frame_ids.append(idx)

    fig, axs = plt.subplots(2, 1, figsize=(12, 9))
    fig.suptitle("Profiles along vessel (ELLAM)", fontsize=16)

    # ---- Плотность точек пространства ----
    xx = x

    # ==============================
    # (1) Давление по пространству
    # ==============================
    for fid, label in zip(frame_ids, phase_labels):
        A_prof = U_frames[fid, 0, :]
        P_prof = P_of_A(A_prof) * PA_TO_MMHG
        axs[0].plot(xx, P_prof, label=label)

    axs[0].set_title("Pressure along vessel")
    axs[0].set_ylabel("P (mmHg)")
    axs[0].grid(True)
    axs[0].legend()

    # ==============================
    # (2) Расход по пространству
    # ==============================
    for fid, label in zip(frame_ids, phase_labels):
        Q_prof = U_frames[fid, 1, :] * M3S_TO_MLS
        axs[1].plot(xx, Q_prof, label=label)

    axs[1].set_title("Flow along vessel")
    axs[1].set_ylabel("Q (ml/s)")
    axs[1].set_xlabel("x (m)")
    axs[1].grid(True)
    axs[1].legend()

    plt.tight_layout()
    plt.show()



# ------------------ запуск ------------------
if __name__ == "__main__":
    hist = run_simulation_moc()
    plot_results(hist)
    #plot_results_x(hist, T_cycle)
    animate_space(hist, save=True)
    print("Done.")
