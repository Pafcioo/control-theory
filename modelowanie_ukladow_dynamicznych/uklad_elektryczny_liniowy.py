import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import StateSpace, lsim


R1 = 0.2
R2 = 0.5
L = 0.1
C = 0.05


A1 = np.array([[-1/(C*R2), 1/C], [-1/L, -R1/L]])
B1 = np.array([[0], [1/L]])
C1 = np.array([[-1/R2, 1]]) 
D1 = np.array([[0]])

sys = StateSpace(A1, B1, C1, D1)

t = np.linspace(0, 2, 1000)

u_step = 2 * np.ones_like(t)    
u_sin = 2 * np.sin(10 * t)      

t_step, y_step, x_step = lsim(sys, U=u_step, T=t)
t_sin, y_sin, x_sin = lsim(sys, U=u_sin, T=t)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

ax1.plot(t_step, y_step, label='Wyjscie y', linewidth=2, color='black')
ax1.plot(t_step, x_step[:, 0], '--', label='Stan x1 ')
ax1.plot(t_step, x_step[:, 1], ':', label='Stan x2 ')
ax1.set_title("Odpowiedz na wymuszenie skokowe: u = 2*1(t)")
ax1.set_ylabel("Amplituda")
ax1.grid(True)
ax1.legend()

ax2.plot(t_sin, y_sin, label='Wyjscie y', linewidth=2, color='black')
ax2.plot(t_sin, x_sin[:, 0], '--', label='Stan x1 ')
ax2.plot(t_sin, x_sin[:, 1], ':', label='Stan x2 ')
ax2.set_title("Odpowiedz na wymuszenie sinusoidalne: u = 2*sin(10t)")
ax2.set_xlabel("Czas [s]")
ax2.set_ylabel("Amplituda")
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()