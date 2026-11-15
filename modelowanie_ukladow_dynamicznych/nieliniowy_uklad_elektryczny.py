from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


R1 = 0.2  # om
L = 0.1   # H
C = 0.05  # F


def prad_r2(u_c):
    """Prąd i3 płynący przez element nieliniowy."""
    return 0.25 * u_c / (5.0 - u_c)


def obwod_model(t, stan, u):
    """Pochodne stanów [i1, u_c] dla stałego napięcia wejściowego u."""
    i1, u_c = stan
    i2 = i1 - prad_r2(u_c)

    di1_dt = (u - R1 * i1 - u_c) / L
    du_c_dt = i2 / C
    return [di1_dt, du_c_dt]


def main():
    czas = np.linspace(0.0, 2.0, 1001)
    fig, osie = plt.subplots(
        3, 1, sharex=True, figsize=(8.0, 7.0), layout="constrained"
    )

    for u in [2.0,-2.0]:
        sol = solve_ivp(
            obwod_model,
            t_span=(0.0, 2.0),
            y0=[0.0, 0.0],
            args=(u,),
            t_eval=czas,
            rtol=1e-9,
            atol=1e-11,
        )
        if not sol.success:
            raise RuntimeError(sol.message)

        i1, u_c = sol.y
        i2 = i1 - prad_r2(u_c)

        for os, sygnal in zip(osie, (i1, u_c, i2)):
            os.plot(
                sol.t, sygnal,
                linewidth=1.7, label=f"$u = {u:+g}$ V",
            )

    podpisy = (
        r"Prąd cewki $i_1$ [A]",
        r"Napięcie $u_C$ [V]",
        r"Prąd kond. $i_2$ [A]",
    )
    for os, podpis in zip(osie, podpisy):
        os.set_ylabel(podpis)
        os.grid()

    osie[0].legend(loc="upper right", ncols=2)
    osie[-1].set(xlabel="Czas [s]", xlim=(0.0, 2.0))
    fig.suptitle("Odpowiedzi nieliniowego układu elektrycznego na skok")
    fig.savefig(Path(__file__).with_name("zadanie_4_przebiegi.png"), dpi=220)
    plt.show()


if __name__ == "__main__":
    main()
