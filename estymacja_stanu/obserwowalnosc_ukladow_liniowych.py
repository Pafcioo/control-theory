import numpy as np
from scipy.signal import StateSpace

m = 1
k = 1
b = 0.5
n = 2

A = np.array([[0,1],[-k/m, -b/m]])
C = np.array([[1,0]])

G = []

for i in range(n):
    G.append(C@np.linalg.matrix_power(A,i))

G_np = np.vstack(G)
rank_G = np.linalg.matrix_rank(G_np)
if rank_G == n:
    obserwowalnosc = "Tak"
else:
    obserwowalnosc = "Nie"
print("Macierz obserwowalności G:\n", G_np)
print("Rząd macierzy G:", np.linalg.matrix_rank(G_np))
print("Rząd obiektu:", n)
print("Czy obiekt jest obserwowalny:", obserwowalnosc)