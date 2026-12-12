import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def u_func(t):
    return np.sin(np.pi * t)

def u_d_func(t):
    return np.sin(4 * np.pi * t)**2

def y_d_func(t):
    return np.sin(4 * np.pi * t)**2

class Observer:
    def __init__(self, omega_o=1.0):
        self.m = 1.0
        self.k = 1.0
        self.b = 0.5
        
        self.A = np.array([[0.0, 1.0],
                           [-self.k / self.m, -self.b / self.m]])
        self.B = np.array([[0.0],
                           [1.0 / self.m]])
        self.C = np.array([[1.0, 0.0]])

        self.omega_o = omega_o
        self.matrix_H(omega_o)


    def matrix_H(self, omega_o):
        l_1 = 2 * omega_o - self.b / self.m
        l_2 = omega_o**2 - self.k / self.m - (self.b / self.m) * l_1
        self.L = np.array([[l_1],
                           [l_2]])
        self.H = self.A - self.L @ self.C
        return self.H

    def model(self, t, z, u, u_d, y_d):
        x = z[:2].reshape(2, 1)
        x_hat = z[2:].reshape(2, 1)
        
        u_val = u(t)
        u_d_val = u_d(t)
        y_d_val = y_d(t)
        y = self.C @ x
        
        dx_dt = self.A @ x + self.B * (u_val + u_d_val)
        dx_hat_dt = self.A @ x_hat + self.B * u_val + self.L @((y + y_d_val) - self.C @ x_hat)
        
        return np.vstack((dx_dt, dx_hat_dt)).flatten()

    def simulate(self, u, u_d = lambda t: 0.0, y_d = lambda t: 0.0, x0=[0.0, 0.0], x_hat0=[0.0, 0.0], t_end=5.0):
        time = np.linspace(0.0, t_end, 1001)
        z0 = x0 + x_hat0
        
        self.sol = solve_ivp(
            self.model,
            t_span=(0.0, t_end),
            y0=z0,
            t_eval=time,
            args=(u, u_d, y_d),
            rtol=1e-9,
            atol=1e-11,
        )
        if not self.sol.success:
            raise RuntimeError(self.sol.message)
            
        return self.sol.t, self.sol.y

    def plot(self):
        ksi, dksi_dt, ksi_est, dksi_dt_est = self.sol.y
        
        plt.figure(figsize=(9, 5))
        plt.title(r"Przebieg zmiennych stanu $x$ oraz estymat $\hat{x}$ dla $\omega_o = %.2f$" % self.omega_o)
        plt.plot(self.sol.t, ksi, label=r"$\xi$ (rzeczywiste)")
        plt.plot(self.sol.t, ksi_est, "--", label=r"$\hat{\xi}$ (estymata)")
        plt.plot(self.sol.t, dksi_dt, label=r"$\dot{\xi}$ (rzeczywista)")
        plt.plot(self.sol.t, dksi_dt_est, "--", label=r"$\dot{\hat{\xi}}$ (estymata)")
        plt.xlabel("Czas [s]")
        plt.ylabel("Wartość")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

def exercise_3_4():
    obs = Observer(omega_o=1.0)
    print("Macierz H:\n", obs.H)
    obs.simulate(u_func, x0=[0.0, 0.0], x_hat0=[0.0, 0.0], t_end=5.0)
    obs.plot()

def exercise_3_5():
    omegas = [-1,1,5,10]
    x0_hat = [0,0]
    x0 = [2,0]
    for omega in omegas:
        obs = Observer(omega)
        print("Macierz H:\n", obs.H)
        obs.simulate(u_func, x0=x0, x_hat0=x0_hat, t_end=5.0)
        obs.plot()

def exercise_4_1():
    omegas = [1,5,10]
    x0_hat = [0,0]
    x0 = [2,0]
    for omega in omegas:
        obs = Observer(omega)
        print("Macierz H:\n", obs.H)
        obs.simulate(u_func,y_d=y_d_func, x0=x0, x_hat0=x0_hat, t_end=5.0)
        obs.plot()

def exercise_4_2():
    omegas = [1,5,10]
    x0_hat = [0,0]
    x0 = [2,0]
    for omega in omegas:
        obs = Observer(omega)
        print("Macierz H:\n", obs.H)
        obs.simulate(u_func,u_d=u_d_func, x0=x0, x_hat0=x0_hat, t_end=5.0)
        obs.plot()

def main():
    # exercise_3_4()
    # exercise_3_5()
    # exercise_4_1()
    exercise_4_2()

if __name__ == "__main__":
    main()