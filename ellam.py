import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os
import time
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline
from circulatory_system import CirculatorySystem


import matplotlib.animation as animation




##########################
###### Data
############################

# ------------------ физика / параметры ------------------
rho = 1060.0
mu = 4e-3
Pext = 0.0
L = 0.126
A0_cm2 = 0.220
A0 = A0_cm2 * 1e-4
h = 0.0003
E = 700e3
nu = 0.5
beta = (np.sqrt(np.pi) * h * E) / (A0 * (1 - nu**2))
KR = 8.0 * np.pi * mu / rho * 0

# гравитация
g = 9.81    # м/с²
theta = np.pi/3 # угол наклона сосуда [рад]; 0 — горизонтально

R1 = 3.38e8
R2 = 1.78e9
C = 1.75e-10
P_out_venous = 0.0


# сетка
Nx = 50
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)

# циркуляция / входной сигнал
circ_system = CirculatorySystem(heart_rate=75)
T_cycle = 60.0 / circ_system.heart_rate

t_end = T_cycle * 3
CFL = 1



def Pin_benchmark(t):
    return circ_system.arterial_pressure_graph(t) * 133.322


# ------------------ физические функции ------------------
def P_of_A(A):
    return Pext + beta * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(A0))

def wave_speed(A):
    A_safe = np.maximum(A, 1e-16)
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return c

def wave_speed_state(A, Q):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u, c

def flux_AQ_state(A, Q):
    # returns vector [Q, Q*u + A*P/rho]
    u, _ = wave_speed_state(A, Q)
    P = P_of_A(A)
    return np.array([Q, Q * u + A * P / rho])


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


# ------------------ граничные условия ------------------

def inlet_from_pressure_by_characteristic(U_internal_cell, Pin):
    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1])

    W2_inside = u_int - 4.0 * c_int

    sqrtA0 = np.sqrt(A0)
    delta = (Pin - Pext) / beta
    sqrtA = sqrtA0 + delta

    A_in = max(sqrtA * sqrtA, 1e-12)
    c_in = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_in))

    u_in = W2_inside + 4.0 * c_in
    Q_in = A_in * u_in

    return np.array([A_in, Q_in])

def outlet_windkessel_BC(U_internal_cell, Pc_new, A_guess):

    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1])
    W1_from_inside = u_int + 4.0 * c_int

    def eq(A_arr):
        A = A_arr[0]
        if A <= 0:
            return 1e9  
        _, c = wave_speed_state(A, 0.0)
        u = W1_from_inside - 4.0 * c
        Q = u * A
        P = P_of_A(A)
        return P - Pc_new - R1 * Q


    sol, infodict, ier, mesg = fsolve(
        eq,
        [A_guess],
        full_output=True,
        xtol=1e-3,
        maxfev=1000
    )

  
    if ier != 1:
        raise RuntimeError(f"fsolve did not converge at outlet BC: {mesg}")

    A_new = sol[0]
    if A_new <= 0:
        raise RuntimeError(f"fsolve produced non-positive A: {A_new}")

    _, c_new = wave_speed_state(A_new, 0.0)
    u_new = W1_from_inside - 4.0 * c_new
    Q_new = A_new * u_new

    return np.array([A_new, Q_new])




def moc_step(U_old, Pc_old, t, dt):
    A_old = U_old[0, :]
    Q_old = U_old[1, :]

    U_new = np.zeros_like(U_old)

    W1_old, W2_old = U_to_W(A_old, Q_old)
    u_curr, c_curr = wave_speed_state(A_old, Q_old)

    x_dep1 = x - (u_curr + c_curr) * dt
    x_dep2 = x - (u_curr - c_curr) * dt

    W1_interp = np.interp(x_dep1, x, W1_old)
    W2_interp = np.interp(x_dep2, x, W2_old)

    A_adv, Q_adv = W_to_U(W1_interp, W2_interp)

    U_new[0, :] = A_adv
    U_new[1, :] = Q_adv
    U_new[1, :] = (U_new[1, :] + dt * U_new[0, :] * g * np.sin(theta)) / (1 + dt * KR / np.maximum(U_new[0, :], 1e-12))

    Pin_val = Pin_benchmark(t)
    U_new[:, 0] = inlet_from_pressure_by_characteristic(U_new[:, 1], Pin_val)

    QL_old = Q_old[-1]
    Pc_new = Pc_old + (dt / C) * (QL_old - (Pc_old - P_out_venous) / R2)

    U_new[:, -1] = outlet_windkessel_BC(U_old[:, -2], Pc_new, A_old[-1])

    A_loc = U_new[0, :]
    Q_loc = U_new[1, :]

    return U_new, Pc_new







def linear_interp_from_nodes(W_nodes, xq):

    if xq <= x[0]:
        return W_nodes[0]
    if xq >= x[-1]:
        return W_nodes[-1]

    k = np.searchsorted(x, xq) - 1

    xL = x[k]
    xR = x[k+1]
    WL = W_nodes[k]
    WR = W_nodes[k+1]

    return WL + (WR - WL) * ( (xq - xL) / (xR - xL) )





def ellam_step_W(U_old, Pc_old, t, dt, KR, it):

    Nnodes = len(x)
    Ncells = Nnodes - 1
    dx_cell = dx

    # =====================================================================
    # 1) Старые значения
    # =====================================================================
    A_n = U_old[0, :]
    Q_n = U_old[1, :]

    u_n, c_n = wave_speed_state(A_n, Q_n)
    W1_n = u_n + 4.0 * c_n
    W2_n = u_n - 4.0 * c_n

    # Старые ГУ
    W1_left_old  = float(W1_n[0])
    W2_left_old  = float(W2_n[0])
    W1_right_old = float(W1_n[-1])
    W2_right_old = float(W2_n[-1])

    # Ячейки
    W1_cell = 0.5 * (W1_n[:-1] + W1_n[1:])
    W2_cell = 0.5 * (W2_n[:-1] + W2_n[1:])

    # Характеристики на прошлом слое
    v1_n = u_n + c_n
    v2_n = u_n - c_n

    # =====================================================================
    # 2) Перенос 
    # =====================================================================

    def backtrack_RK2_node(xp, dt, v_nodes):
        u1 = np.interp(xp, x, v_nodes)
        xm = xp - 0.5 * dt * u1
        u_mid = np.interp(xm, x, v_nodes)
        return xp - dt * u_mid

    # DEBUG SETTINGS
    debug = True
    debug_i = 20   # <-- ВЫБЕРИ ЯЧЕЙКУ ДЛЯ ОТСЛЕЖИВАНИЯ

    # ---- квадратура ----
    gauss_xi = [-1.0/np.sqrt(3.0), 1.0/np.sqrt(3.0)]
    gauss_w  = [1.0, 1.0]
    time_quad_offsets = [0.25*dt, 0.75*dt]
    time_quad_weights = [0.5, 0.5]

    W1_new_cell = np.zeros_like(W1_cell)
    W2_new_cell = np.zeros_like(W2_cell)

    # характеристики
    u_n, c_n = wave_speed_state(U_old[0], U_old[1])
    v1_n = u_n + c_n
    v2_n = u_n - c_n

    eps_c = 1e-12  # защита


    for i in range(Ncells):
        xl = x[i]; xr = x[i+1]; xc = 0.5*(xl+xr); Lcell = xr - xl

        # Накопители для интегралов
        W1_integral = 0.0
        W2_integral = 0.0
        W1_source_integral = 0.0
        W2_source_integral = 0.0

        # loop по spatial Gauss-точкам в целевой ячейке
        for k, xi in enumerate(gauss_xi):
            x_loc = xc + 0.5 * Lcell * xi
            w_space = gauss_w[k] * 0.5 * Lcell

            # ---------- W1 transport ----------
            x_back_W1_full = backtrack_RK2_node(x_loc, dt, v1_n)
            W1_trans = linear_interp_from_nodes(W1_n, x_back_W1_full)
            W1_integral += w_space * W1_trans

            '''if debug and i == debug_i and k == 0:
                print(f"[i={i}] W1 transport = {W1_trans:.6e}  (foot={x_back_W1_full:.3f})")'''

            # ---------- W1 source ----------
            W1_source_temp = 0.0
            for m, toff in enumerate(time_quad_offsets):
                w_time = time_quad_weights[m]
                t_m = t + toff
                tau = dt - toff

                x_back_tm = backtrack_RK2_node(x_loc, tau, v1_n)
                A_mid = linear_interp_from_nodes(U_old[0], x_back_tm)
                Q_mid = linear_interp_from_nodes(U_old[1], x_back_tm)
                A_mid = max(A_mid, 1e-16)

                c_mid = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_mid))
                c_safe = max(c_mid, eps_c)

                S_Q = -(KR * Q_mid / A_mid) + g * A_mid * np.sin(theta)
                try:
                    S_Q += S_sin_at(x_back_tm, t_m)
                except NameError:
                    pass

                S_W1 = (S_Q / A_mid) / (2.0 * c_safe)
                W1_source_temp += w_time * S_W1

                '''if debug and i == debug_i and k == 0:
                    print(f"    [source t={t_m:.3f}] A={A_mid:.4f}, Q={Q_mid:.4f}, S_Q={S_Q:.4e}, contrib={S_W1:.4e}")'''

            W1_source_integral += w_space * (dt * W1_source_temp)

            # ---------- W2 transport ----------
            x_back_W2_full = backtrack_RK2_node(x_loc, dt, v2_n)
            W2_trans = linear_interp_from_nodes(W2_n, x_back_W2_full)
            W2_integral += w_space * W2_trans

            '''if debug and i == debug_i and k == 0:
                print(f"[i={i}] W2 transport = {W2_trans:.6e}  (foot={x_back_W2_full:.3f})")'''

            # ---------- W2 source ----------
            W2_source_temp = 0.0
            for m, toff in enumerate(time_quad_offsets):
                w_time = time_quad_weights[m]
                t_m = t + toff
                tau = dt - toff

                x_back_tm = backtrack_RK2_node(x_loc, tau, v2_n)

                A_mid = linear_interp_from_nodes(U_old[0], x_back_tm)
                Q_mid = linear_interp_from_nodes(U_old[1], x_back_tm)
                A_mid = max(A_mid, 1e-16)

                c_mid = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_mid))
                c_safe = max(c_mid, eps_c)
                '''if debug and i == debug_i and k == 0:
                    print(f"[DEBUG] x_back={x_back_tm:.6f}, A_mid={A_mid:.6e}, Q_mid={Q_mid:.6e}")'''
                S_Q = -(KR * Q_mid / A_mid) + g * A_mid * np.sin(theta)
                try:
                    S_Q += S_sin_at(x_back_tm, t_m)
                except NameError:
                    pass

                S_W2 = -(S_Q / A_mid) / (2.0 * c_safe)
                W2_source_temp += w_time * S_W2

                '''if debug and i == debug_i and k == 0:
                    print(f"    [source2 t={t_m:.3f}] A={A_mid:.4f}, Q={Q_mid:.4f}, S_Q={S_Q:.4e}, contrib={S_W2:.4e}")'''

            W2_source_integral += w_space * (dt * W2_source_temp)

        # Усреднение по ячейке
        W1_new_cell[i] = (W1_integral + W1_source_integral) / Lcell
        W2_new_cell[i] = (W2_integral + W2_source_integral) / Lcell

        '''
        if debug and i == debug_i:
            print(f"[i={i}] FINAL W1={W1_new_cell[i]:.6e}, W2={W2_new_cell[i]:.6e}")
            print("------------------------------------------------")'''


    

    # =====================================================================
    # 3) Восстановление значений на узлах
    # =====================================================================
    h = dx
    N = Nnodes

   
    diag = np.empty(N)
    diag[:] = 2.0 * h / 3.0
    diag[0] = h / 3.0
    diag[-1] = h / 3.0

  
    off = np.full(N-1, h / 6.0)

    
    b1 = np.zeros(N)
    b2 = np.zeros(N)

  
    b1[0] = 0.5 * h * W1_new_cell[0]
    b2[0] = 0.5 * h * W2_new_cell[0]

    b1[-1] = 0.5 * h * W1_new_cell[-1]
    b2[-1] = 0.5 * h * W2_new_cell[-1]

    # interior nodes j = 1..N-2
    if N > 2:
        b1[1:-1] = 0.5 * h * (W1_new_cell[:-1] + W1_new_cell[1:])
        b2[1:-1] = 0.5 * h * (W2_new_cell[:-1] + W2_new_cell[1:])


    
    M = np.zeros((N, N))
    
    for j in range(N):
        M[j, j] = diag[j]
    
    for j in range(N-1):
        M[j, j+1] = off[j]
        M[j+1, j] = off[j]

  
    W1_new = np.linalg.solve(M, b1)
    W2_new= np.linalg.solve(M, b2)





    # =====================================================================
    # 4) Обртаная замена
    # =====================================================================
    A_new, Q_new = W_to_U(W1_new, W2_new)

    U_new = np.zeros_like(U_old)
    U_new[0, :] = A_new
    U_new[1, :] = Q_new


    # =====================================================================
    # 5) ГУ
    # =====================================================================
    Pin_val = Pin_benchmark(t)

    U_internal_left = U_new[:, 1] 
    U_new[:, 0] = inlet_from_pressure_by_characteristic(U_internal_left, Pin_val)

    QL_old = U_old[1, -1]
    Pc_new = Pc_old + (dt / C) * (QL_old - (Pc_old - P_out_venous) / R2)
    U_new[:, -1] = outlet_windkessel_BC(U_new[:, -2], Pc_new, U_new[0, -1])


    # дебаг
    if it % 100 == 0:
        print(t, it, P_of_A(U_new[0,0]) / 133.322, P_of_A(U_new[0,Nx//2]) / 133.322, P_of_A(U_new[0,-1]) / 133.322)

    return U_new, Pc_new









#############################################
t = 0.0
it = 0

Pc_ellam = P_out_venous

U_ellam = np.zeros((2, Nx))
U_ellam[0, :] = A0
U_ellam[1, :] = 4e-6

history_ellam = {'t': [], 'U': []}

while t < t_end:
    it += 1

    u_curr, c_curr = wave_speed_state(U_ellam[0, :], U_ellam[1, :])
    smax = np.max(np.abs(u_curr) + c_curr)
    dt = CFL * dx / smax
    if t + dt > t_end:
        dt = t_end - t

    U_ellam_old = U_ellam.copy()

    U_ellam, Pc_ellam = ellam_step_W(U_ellam_old, Pc_ellam, t, dt, KR=KR,it=it)
    
    history_ellam['t'].append(t)
    history_ellam['U'].append(U_ellam.copy())

    t += dt


print("ELLAM ended")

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
    r_mid_m = np.sqrt(U_frames[:, 0, Nx // 2] / np.pi)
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
    plt.savefig("real2_ellam.png")
    #plt.show()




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
    allR = np.sqrt(U_frames[:, 0, :] / np.pi) * M_TO_MM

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
        r_x = np.sqrt(A / np.pi) * M_TO_MM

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

plot_results(history=history_ellam)
#animate_space(history=history_ellam)







