import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

b = [0, 1 / 10, 1 / 2]
f = [2, 0.65, 0.2]
m = 1
l = 0.5
J = 0.05
g = 9.81

tau = 0

def wahadlo_model(t, x, A, B, input_type, tau, f):
    if input_type == "tau":
        u = tau
    elif input_type == "sin":
        u = 0.1 * np.sin(2 * np.pi * f * t)
    else:
        raise ValueError("input_type must be 'tau' or 'sin'")

    non_linear_vector = np.array([0, -m * g * l * np.sin(x[0]) / (m * l**2 + J)])
    return A @ x + B[:, 0] * u + non_linear_vector


variants_of_plots = [("tau", wsp_tarcia, None) for wsp_tarcia in b]
variants_of_plots += [("sin", b[1], frequency) for frequency in f]

I = m * l**2 + J
B = np.array([[0], [1 / I]])

t_span = (0, 60)
t_eval = np.linspace(*t_span, 4801)

variants_of_plots = [("tau", wsp_tarcia, None) for wsp_tarcia in b]
variants_of_plots += [("sin", b[1], frequency) for frequency in f]

for input_type, wsp_tarcia, frequency in variants_of_plots:
    A = np.array([
        [0, 1],
        [0, -wsp_tarcia / I],
    ])

    if input_type == "tau":
        initial_state = [np.pi / 2, 0]
        title = f"Moment stały, τ = {tau:g} N·m, b = {wsp_tarcia:g}"
    else:
        initial_state = [0, 0]
        title = f"Moment sinusoidalny, f = {frequency:g} Hz, b = {wsp_tarcia:g}"

    sol = solve_ivp(
        wahadlo_model,
        t_span=t_span,
        y0=initial_state,
        args=(A, B, input_type, tau, frequency),
        t_eval=t_eval,
        rtol=1e-9,
        atol=1e-11,
    )

    theta = sol.y[0]
    x_pos = l * np.sin(theta)
    y_pos = -l * np.cos(theta)

    fig, (ax_time, ax_track) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(title)

    ax_time.plot(sol.t, x_pos, label="x(t)")
    ax_time.plot(sol.t, y_pos, label="y(t)")
    ax_time.set_title("Współrzędne w czasie")
    ax_time.set_xlabel("Czas [s]")
    ax_time.set_ylabel("Położenie [m]")
    ax_time.legend()
    ax_time.grid(True)

    ax_track.plot(x_pos, y_pos)
    ax_track.scatter(0, 0, color="black", label="Oś obrotu")
    ax_track.scatter(
        x_pos[0], y_pos[0], color="tab:orange", label="Położenie początkowe"
    )
    ax_track.set_title("Tor ruchu")
    ax_track.set_xlabel("x [m]")
    ax_track.set_ylabel("y [m]")
    ax_track.set_xlim(-0.6,0.6)
    ax_track.set_aspect("equal", adjustable="box")
    ax_track.legend()
    ax_track.grid(True)

    fig.tight_layout()
    # fig.savefig(f"{input_type}_b_{wsp_tarcia}_f_{frequency}.png")

plt.show()