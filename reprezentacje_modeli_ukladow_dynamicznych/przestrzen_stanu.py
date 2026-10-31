from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import scipy.signal
from matplotlib.ticker import MultipleLocator


num1 = [10]
den1 = [1, 2]

num2 = [4]
den2 = [2, 0, 1]

num3 = [-2, 6]
den3 = [1, 7, 16, 12]

a_1 = np.array([[-2]])
b_1 = np.array([[10]])
c_1 = np.array([[1]])
d_1 = np.array([[0]])

tf1_ss = scipy.signal.StateSpace(a_1, b_1, c_1, d_1)
tf1_from_tf_ss = scipy.signal.tf2ss(num1, den1)

a_2 = np.array([[0,1],[-0.5, 0]])
b_2 = np.array([[0],[2]])
c_2 = np.array([[1,0]])
d_2 = np.array([[0]])

tf2_ss = scipy.signal.StateSpace(a_2, b_2, c_2, d_2)
tf2_from_tf_ss = scipy.signal.tf2ss(num2, den2)

a_3 = np.array([[0,-12,0],[0,0,1],[1,-16,-7]])
b_3 = np.array([[6],[0],[-2]])
c_3 = np.array([[0,1,0]])
d_3 = np.array([[0]])

tf3_ss = scipy.signal.StateSpace(a_3, b_3, c_3, d_3)
tf3_from_tf_ss = scipy.signal.tf2ss(num3, den3)

t = np.linspace(0, 10, 1000)
u = np.ones_like(t)
output_dir = Path(__file__).resolve().parent

systems = [
    ("G1", num1, den1, tf1_ss, tf1_from_tf_ss),
    ("G2", num2, den2, tf2_ss, tf2_from_tf_ss),
    ("G3", num3, den3, tf3_ss, tf3_from_tf_ss),
]

for i, (name, numerator, denominator, custom_ss, tf2ss_model) in enumerate(
    systems, start=1
):
    t_tf, y_tf, _ = scipy.signal.lsim(
        scipy.signal.lti(numerator, denominator), U=u, T=t
    )
    t_custom, y_custom, x_custom = scipy.signal.lsim(custom_ss, U=u, T=t)
    t_tf2ss, y_tf2ss, x_tf2ss = scipy.signal.lsim(tf2ss_model, U=u, T=t)

    x_custom = x_custom.reshape(t_custom.size, -1)
    x_tf2ss = x_tf2ss.reshape(t_tf2ss.size, -1)

    fig_step, ax_response = plt.subplots(
        num=f"Okno {i} - Odpowiedź skokowa {name}", figsize=(8, 5)
    )

    ax_response.plot(t_tf, y_tf, label="Transmitancja")
    ax_response.plot(t_custom, y_custom, "--", label="Przestrzeń stanu z obliczeń")
    ax_response.plot(t_tf2ss, y_tf2ss, ":", label="Przestrzeń stanu z tf2ss")
    ax_response.set_xlabel("Czas [s]")
    ax_response.set_ylabel("Amplituda")
    ax_response.set_title(f"Odpowiedź skokowa {name}")
    ax_response.grid(True)
    ax_response.legend()
    fig_step.tight_layout()
    fig_step.savefig(output_dir / f"uklad_{name.lower()}_step.png", dpi=300)

    fig_state, ax_states = plt.subplots(
        num=f"Okno {i} - Zmienne stanu {name}", figsize=(8, 5)
    )

    for j in range(x_custom.shape[1]):
        ax_states.plot(
            t_custom, x_custom[:, j], "-", label=f"Przestrzeń stanu z obliczeń: x{j + 1}"
        )
    for j in range(x_tf2ss.shape[1]):
        ax_states.plot(
            t_tf2ss,
            x_tf2ss[:, j],
            "--",
            label=f"Przestrzeń stanu z tf2ss: x{j + 1}",
        )
    ax_states.set_xlabel("Czas [s]")
    ax_states.set_ylabel("Amplituda zmiennej stanu")
    ax_states.set_title("Przebiegi zmiennych stanu")
    ax_states.grid(True)
    ax_states.legend()
    fig_state.tight_layout()
    fig_state.savefig(output_dir / f"uklad_{name.lower()}_state.png", dpi=300)

    initial_state_custom = np.ones(custom_ss.A.shape[0])
    initial_state_tf2ss = np.ones(tf2ss_model[0].shape[0])*0.1
    t_custom_nonzero, y_custom_nonzero, _ = scipy.signal.lsim(
        custom_ss, U=u, T=t, X0=initial_state_custom
    )
    t_tf2ss_nonzero, y_tf2ss_nonzero, _ = scipy.signal.lsim(
        tf2ss_model, U=u, T=t, X0=initial_state_tf2ss
    )

    fig_nonzero, ax_nonzero = plt.subplots(
        num=f"Okno {i} - Niezerowy stan początkowy {name}", figsize=(8, 5)
    )
    ax_nonzero.plot(
        t_custom_nonzero,
        y_custom_nonzero,
        "-",
        label=f"Przestrzeń stanu z obliczeń, X0={initial_state_custom.tolist()}",
    )
    ax_nonzero.plot(
        t_tf2ss_nonzero,
        y_tf2ss_nonzero,
        "--",
        label=f"Przestrzeń stanu z tf2ss, X0={initial_state_tf2ss.tolist()}",
    )
    ax_nonzero.set_xlabel("Czas [s]")
    ax_nonzero.set_ylabel("Amplituda")
    ax_nonzero.set_title(f"Odpowiedź skokowa {name} dla niezerowego X0")
    ax_nonzero.yaxis.set_major_locator(MultipleLocator(1))
    ax_nonzero.grid(True)
    ax_nonzero.legend()
    fig_nonzero.tight_layout()
    fig_nonzero.savefig(
        output_dir / f"uklad_{name.lower()}_step_nonzero.png", dpi=300
    )

plt.show()
