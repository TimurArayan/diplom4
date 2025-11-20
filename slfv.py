import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import time
from scipy.optimize import fsolve
from circulatory_system import CirculatorySystem




##########################
###### Data
############################

# ------------------ физика / параметры ------------------
rho = 1060.0
mu = 4e-3
Pext = 0.0
L = 0.5
A0_cm2 = 0.220
A0 = A0_cm2 * 1e-4
h = 0.0003
E = 700e3
nu = 0.5
beta = (np.sqrt(np.pi) * h * E) / (A0 * (1 - nu**2))
KR = 8.0 * np.pi * mu / rho * 10



g = 9.81 * 10
theta = np.pi/3 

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

MMHG_TO_PA = 133.322

def Pin_benchmark(t):
    return circ_system.arterial_pressure_graph(t) * MMHG_TO_PA

# ------------------ физические функции ------------------
def P_of_A(A):
    return Pext + beta * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(A0))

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
# вход: задать по измеренному Pin(t) как в MoC:
def inlet_from_pressure_by_characteristic(U_internal_cell, Pin):
    # U_internal_cell is U[:,0] (first interior cell)
    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1])
    W2_inside = u_int - 4.0 * c_int
    # аналитическое решение для A из P_of_A(A) = Pin:
    sqrtA0 = np.sqrt(A0)
    delta = (Pin - Pext) / beta
    sqrtA = sqrtA0 + delta
    A_in = max(sqrtA * sqrtA, 1e-12)
    # compute c for A_in
    c_in = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_in))
    u_in = W2_inside + 4.0 * c_in
    Q_in = A_in * u_in
    return np.array([A_in, Q_in])

def outlet_windkessel_BC(U_internal_cell, Pc_new, A_guess):
    """
    Жёсткая версия: если fsolve НЕ сошёлся, программа аварийно останавливается.
    Это важно для отладки и перехода к корректному ELLAM.
    """
    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1])
    W1_from_inside = u_int + 4.0 * c_int

    def eq(A_arr):
        A = A_arr[0]
        if A <= 0:
            return 1e9  # Чтоб fsolve не ушёл в отрицательные A
        _, c = wave_speed_state(A, 0.0)
        u = W1_from_inside - 4.0 * c
        Q = u * A
        P = P_of_A(A)
        return P - Pc_new - R1 * Q

    # Запуск решателя
    sol, infodict, ier, mesg = fsolve(
        eq,
        [A_guess],
        full_output=True,
        xtol=1e-3,
        maxfev=1000
    )

    # ier = 1 означает УСПЕХ
    if ier != 1:
        raise RuntimeError(f"fsolve did not converge at outlet BC: {mesg}")

    A_new = sol[0]
    if A_new <= 0:
        raise RuntimeError(f"fsolve produced non-positive A: {A_new}")

    # Успешное восстановление Q
    _, c_new = wave_speed_state(A_new, 0.0)
    u_new = W1_from_inside - 4.0 * c_new
    Q_new = A_new * u_new

    return np.array([A_new, Q_new])


def linear_interp_from_nodes(W_nodes, xq):
    """
    Линейная интерполяция массива W_nodes на точки xq.
    Использует сетку x (глобальную!).
    """
    # если вне слева → возвращаем левую границу
    if xq <= x[0]:
        return W_nodes[0]

    # если вне справа → правую
    if xq >= x[-1]:
        return W_nodes[-1]

    # находим индекс такой что x[k] <= xq < x[k+1]
    k = np.searchsorted(x, xq) - 1

    xL = x[k]
    xR = x[k+1]
    WL = W_nodes[k]
    WR = W_nodes[k+1]

    # линейная интерполяция
    return WL + (WR - WL) * ( (xq - xL) / (xR - xL) )


def wave_speed(A):
    A_safe = np.maximum(A, 1e-16)
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return c




def slfv_step(U_old, Pc_old, t, dt, KR, it):

    Nnodes = len(x)
    Ncells = Nnodes - 1
    dx_cell = dx

    # =====================================================================
    # 1) OLD characteristics from U_old  (THIS is correct)
    # =====================================================================
    A_n = U_old[0, :]
    Q_n = U_old[1, :]

    u_n, c_n = wave_speed_state(A_n, Q_n)
    W1_n = u_n + 4.0 * c_n
    W2_n = u_n - 4.0 * c_n


    # OLD boundary characteristics (these MUST be old!)
    W1_left_old  = float(W1_n[0])
    W2_left_old  = float(W2_n[0])
    W1_right_old = float(W1_n[-1])
    W2_right_old = float(W2_n[-1])

    # cell values (piecewise constant)
    W1_cell = 0.5 * (W1_n[:-1] + W1_n[1:])
    W2_cell = 0.5 * (W2_n[:-1] + W2_n[1:])

    # characteristic speeds at old time
    v1_n = u_n + c_n
    v2_n = u_n - c_n

    # =====================================================================
    # 2) Backtracking helper
    # =====================================================================
    def backtrack_RK2_node(xp, dt, v_nodes):
        u1 = np.interp(xp, x, v_nodes)
        xm = xp - 0.5 * dt * u1
        u_mid = np.interp(xm, x, v_nodes)
        return xp - dt * u_mid



    # =====================================================================
    # transport for each cell  (REPLACEMENT: transport + correct source in U-space)
    # =====================================================================
    W1_new_cell = np.zeros_like(W1_cell)
    W2_new_cell = np.zeros_like(W2_cell)

    for i in range(Ncells):
        # === 1. Preimage interval (по характеристикам) ===
        xl = x[i]
        xr = x[i+1]

        # backtrack W1-char
        xL1 = backtrack_RK2_node(xl, dt, v1_n)
        xR1 = backtrack_RK2_node(xr, dt, v1_n)
        if xL1 > xR1:
            xL1, xR1 = xR1, xL1

        # backtrack W2-char
        xL2 = backtrack_RK2_node(xl, dt, v2_n)
        xR2 = backtrack_RK2_node(xr, dt, v2_n)
        if xL2 > xR2:
            xL2, xR2 = xR2, xL2

        # === 2. Transport part: evaluate W1 and W2 at backtracked centroid ===
        xc = 0.5*(xl + xr)

        # footpoints for W1/W2
        x_char_1 = backtrack_RK2_node(xc, dt, v1_n)
        x_char_2 = backtrack_RK2_node(xc, dt, v2_n)

        # transport (from nodal W_n)
        W1_trans = linear_interp_from_nodes(W1_n, x_char_1)
        W2_trans = linear_interp_from_nodes(W2_n, x_char_2)

  
        u_trans = 0.5 * (W1_trans + W2_trans)
        c_trans = 0.125 * (W1_trans - W2_trans)   # = (W1-W2)/8
        # ensure c non-negative (safety)
        c_trans = max(c_trans, 1e-16)
        # A from c: A = ((c^2 * 2 rho) / beta)^2
        A_trans = ((c_trans**2 * 2.0 * rho) / beta)**2
        A_trans = max(A_trans, 1e-16)
        Q_trans = A_trans * u_trans

        # === 3. Source term: midpoint integration (2nd order) ===
        # Midpoint along characteristic (you already computed these)
        x_mid_1 = 0.5*(xc + x_char_1)
        x_mid_2 = 0.5*(xc + x_char_2)

        # interpolate A, Q at midpoints using OLD state (ELLAM uses U_old for source traj)
        A_mid_1 = linear_interp_from_nodes(U_old[0], x_mid_1)
        Q_mid_1 = linear_interp_from_nodes(U_old[1], x_mid_1)

        A_mid_2 = linear_interp_from_nodes(U_old[0], x_mid_2)
        Q_mid_2 = linear_interp_from_nodes(U_old[1], x_mid_2)

        # avoid division by small numbers
        A_mid_1 = max(A_mid_1, 1e-14)
        A_mid_2 = max(A_mid_2, 1e-14)

        # gravity term (midpoint)
        grav_1 = g * A_mid_1 * np.sin(theta)
        grav_2 = g * A_mid_2 * np.sin(theta)

        # full source for Q at midpoint: S_Q = -(KR * Q/A) + g * A * sin(theta)
        S_mid_1 = -(KR * Q_mid_1 / A_mid_1) + grav_1
        S_mid_2 = -(KR * Q_mid_2 / A_mid_2) + grav_2

        # NOTE: we used midpoints for each characteristic separately; now choose how to combine
        # For cell-centered update we average the two characteristic contributions (W1/W2)
        S_mid = 0.5 * (S_mid_1 + S_mid_2)

        # integrate source in time using midpoint rule (second order)
        deltaQ = dt * S_mid

        # === 4. Update U for the cell: A does not change (no mass source), Q updated by deltaQ ===
        A_new_cell = A_trans
        Q_new_cell = Q_trans + deltaQ

        # safety clamp for numeric stability
        A_new_cell = max(A_new_cell, 1e-16)

        # === 5. Recompute W from updated (A,Q) for this cell ===
        u_new_cell = Q_new_cell / A_new_cell
        c_new_cell = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_new_cell))
        c_new_cell = max(c_new_cell, 1e-16)

        W1_new_cell[i] = u_new_cell + 4.0 * c_new_cell
        W2_new_cell[i] = u_new_cell - 4.0 * c_new_cell
    

    # =====================================================================
    # 5) Reconstruct nodal W
    # =====================================================================
    W1_new = np.empty_like(W1_n)
    W2_new = np.empty_like(W2_n)

    W1_new[1:-1] = 0.5 * (W1_new_cell[:-1] + W1_new_cell[1:])
    W2_new[1:-1] = 0.5 * (W2_new_cell[:-1] + W2_new_cell[1:])

    # boundary W nodes = simply old boundary characteristics
    W1_new[0]  = W1_n[0]
    W1_new[-1] = W1_n[-1]
    W2_new[0]  = W2_n[0]
    W2_new[-1] = W2_n[-1]

    # =====================================================================
    # 6) Convert W → (A,Q)
    # =====================================================================
    A_new, Q_new = W_to_U(W1_new, W2_new)

    U_new = np.zeros_like(U_old)
    U_new[0, :] = A_new
    U_new[1, :] = Q_new

    # =====================================================================
    # 7) ELLAM boundary conditions (characteristic-based, like MoC)
    # =====================================================================

    Pin_val = Pin_benchmark(t)

    # ----- LEFT -----
    # Use the interior state (first interior node) from the reconstructed U_new
    # as the "inside" state for the inlet characteristic function.
    U_internal_left = U_new[:, 1]   # [A, Q] at node 1 (first interior node)
    U_new[:, 0] = inlet_from_pressure_by_characteristic(U_internal_left, Pin_val)

    # ----- RIGHT (Windkessel) -----
    # Update Pc using the OLD outflow Q (as in MoC) and then apply outlet BC
    QL_old = U_old[1, -1]
    Pc_new = Pc_old + (dt / C) * (QL_old - (Pc_old - P_out_venous) / R2)

    U_new[:, -1] = outlet_windkessel_BC(U_new[:, -2], Pc_new, U_new[0, -1])

    if it % 100 == 0:
        print(t, it, P_of_A(U_new[0,0]) / 133.322, P_of_A(U_new[0,Nx//2]) / 133.322, P_of_A(U_new[0,-1]) / 133.322)


    return U_new, Pc_new





#############################################
t = 0.0
it = 0

Pc_slfv = P_out_venous

U_slfv = np.zeros((2, Nx))
U_slfv[0, :] = A0
U_slfv[1, :] = 4e-6

history_slfv = {'t': [], 'U': []}

while t < t_end:
    it += 1

    u_curr, c_curr = wave_speed_state(U_slfv[0, :], U_slfv[1, :])
    smax = np.max(np.abs(u_curr) + c_curr)
    dt = CFL * dx / smax
    if t + dt > t_end:
        dt = t_end - t

    U_slfv_old = U_slfv.copy()

    U_slfv, Pc_slfv = slfv_step(U_slfv_old, Pc_slfv, t, dt, KR=KR,it=it)
    
    history_slfv['t'].append(t)
    history_slfv['U'].append(U_slfv.copy())

    t += dt


print("SLFV ended")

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
    plt.savefig("real2_slfv.png")
    plt.show()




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
        anim.save("slfv.mp4",
                  writer="ffmpeg",
                  fps=20,
                  dpi=150)
        print("MP4 saved.")

    #plt.show()

plot_results(history=history_slfv)
#animate_space(history=history_slfv)

