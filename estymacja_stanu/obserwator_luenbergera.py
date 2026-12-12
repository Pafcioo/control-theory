import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

m = 1
k = 1
b = 0.5
n = 2

A = np.array([[0,1],[-k/m, -b/m]])
C = np.array([[1,0]])

def u_func(t):
    return np.sin(np.pi*t)

def bloczek_model(t, stan, u):
    """Pochodne stanów [i1, u_c] dla stałego napięcia wejściowego u."""
    ksi, dksi_dt = stan
    dksi_dt_current = dksi_dt
    d2ksi_dt_current = -k/m*ksi - b/m*dksi_dt + 1/m*u(t)

    return [dksi_dt_current, d2ksi_dt_current]

def main():
    czas = np.linspace(0.0, 10.0, 1001)

    sol = solve_ivp(
        bloczek_model,
        t_span=(0.0, 10.0),
        y0=[0.0, 0.0],
        t_eval=czas,
        args=(u_func,),
        rtol=1e-9,
        atol=1e-11,
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    ksi, dksi_dt = sol.y

    plt.plot(sol.t, ksi, label=r"$\xi$")
    plt.plot(sol.t, dksi_dt, label=r"$\dot{\xi}$")
    plt.xlabel("Czas [s]")
    plt.ylabel("Wartość")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    omega_0 = 1
    l_1 = 2*omega_0 -b/m
    l_2 = omega_0**2 - k/m -b/m*(2*omega_0 - b/m)
    L = np.array([[l_1],[l_2]])
    H = A - L@C

    print(H)

if __name__ == "__main__":
    main()
