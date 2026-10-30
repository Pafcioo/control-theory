import numpy as np
import matplotlib.pyplot as plt
import scipy.signal
from scipy.integrate import solve_ivp
import math

num1 = [10]
den1 = [1, 2]
tf1 = scipy.signal.TransferFunction(num1, den1)
num2 = [4]
den2 = [2,0,1]
tf2 = scipy.signal.TransferFunction(num2, den2)
num3 = [-2,6]
den3 = [1, 7, 16,12]
tf3 = scipy.signal.TransferFunction(num3, den3)

# G1
a_1 = np.array([[-2]])
b_1 = np.array([[10]])
c_1 = np.array([[1]])
d_1 = np.array([[0]])

tf1_ss = scipy.signal.StateSpace(a_1, b_1, c_1, d_1)
tf1_from_tf_ss = scipy.signal.tf2ss(num1,den1)
# print(tf1_from_tf_ss)
# print(tf1_ss)

# G2
a_2 = np.array([[0,1],[-0.5, 0]])
b_2 = np.array([[0],[2]])
c_2 = np.array([[1,0]])
d_2 = np.array([[0]])

tf2_ss = scipy.signal.StateSpace(a_2, b_2, c_2, d_2)
tf2_from_tf_ss = scipy.signal.tf2ss(num2,den2)
# print(tf2_from_tf_ss)
# print(tf2_ss)

# G3
a_3 = np.array([[0,-12,0],[0,0,1],[1,-16,-7]])
b_3 = np.array([[6],[0],[-2]])
c_3 = np.array([[0,1,0]])
d_3 = np.array([[0]])

tf3_ss = scipy.signal.StateSpace(a_3, b_3, c_3, d_3)
tf3_from_tf_ss = scipy.signal.tf2ss(num3,den3)
print(tf3_from_tf_ss)
print(tf3_ss)

plt.figure("Okno 1 - Układ G1", figsize=(8, 5))

t1_a, y1_a = scipy.signal.step(scipy.signal.lti(num1, den1))
t1_b, y1_b = scipy.signal.step([a_1, b_1, c_1, d_1])

plt.plot(t1_a, y1_a, label="G1 (transmitancja)", color="blue")
plt.plot(t1_b, y1_b, label="G1 (stan przestrzeni)", color="red", linestyle="--")

plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.title("Odpowiedź skokowa dla G1")
plt.grid(True)
plt.legend()
plt.show()

plt.figure("Okno 2 - Układ G2", figsize=(8, 5))

t2_a, y2_a = scipy.signal.step(scipy.signal.lti(num2, den2))
t2_b, y2_b = scipy.signal.step([a_2, b_2, c_2, d_2])

plt.plot(t2_a, y2_a, label="G2 (transmitancja)", color="blue")
plt.plot(t2_b, y2_b, label="G2 (stan przestrzeni)", color="red", linestyle="--")

plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.title("Odpowiedź skokowa dla G2")
plt.grid(True)
plt.legend()
plt.show()

plt.figure("Okno 3 - Układ G3", figsize=(8, 5))

t3_a, y3_a = scipy.signal.step(scipy.signal.lti(num3, den3))
t3_b, y3_b = scipy.signal.step([a_3, b_3, c_3, d_3])

plt.plot(t3_a, y3_a, label="G3 (transmitancja)", color="blue")
plt.plot(t3_b, y3_b, label="G3 (stan przestrzeni)", color="red", linestyle="--")

plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.title("Odpowiedź skokowa dla G3")
plt.grid(True)
plt.legend()
plt.show()

plt.figure("Okno 4 - Układ G3 - wpływ niezerowych warunków początkowych", figsize=(8, 5))

t4_a, y4_a = scipy.signal.step(scipy.signal.lti(num3, den3), X0=[1,1,1])
t4_b, y4_b = scipy.signal.step(scipy.signal.lti(num3, den3))

plt.plot(t4_a, y4_a, label="G3 (stan przestrzeni,X0!=0)", color="blue")
plt.plot(t4_b, y4_b, label="G3 (stan przestrzeni,X0=0)", color="red", linestyle="--")

plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.title("Odpowiedź skokowa dla G3 z \n niezerowymi warunkami poczatkowymi")
plt.grid(True)
plt.legend()
plt.show()



