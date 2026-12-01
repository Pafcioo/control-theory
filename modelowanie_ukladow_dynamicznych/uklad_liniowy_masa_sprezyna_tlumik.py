import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import StateSpace, step, lsim

m = 1
k = 1

b_values = [0, 0.5, 2]

t = np.linspace(0, 25, 1000)

u_sin = np.sin(2 * t)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

for b in b_values:
    A = np.array([[0, 1], [-k / m, -b / m]])
    B = np.array([[0], [1 / m]])
    C = np.array([[1, 0]])
    D = np.array([[0]])
    sys = StateSpace(A, B, C, D)
    t_step, y_step = step(sys, T=t)
    ax1.plot(t_step, y_step, label=f'b = {b}')

    t_sin, y_sin, _ = lsim(sys, U=u_sin, T=t)
    ax2.plot(t_sin, y_sin, label=f'b = {b}')

ax1.set_title("Odpowiedz na wymuszenie skokowe:")
ax1.set_ylabel("Polożenie (x1)")
ax1.grid(True)
ax1.legend()

ax2.set_title("Odpowiedz na wymuszenie sinusoidalne:")
ax2.set_xlabel("Czas [s]")
ax2.set_ylabel("Polozenie (x1)")
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()