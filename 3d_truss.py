import numpy as np
from numpy import *
from scipy import *
import matplotlib.pyplot as plt



E = [200e9,300e9,400e9]  #young's modulus
A = [10,20,30]        #Areas
# node coordinates: node 1 and node 2 fixed (base), node 3 free (top)
nodes = np.array([
    [0, 0, 0],
    [2, 0, 0],
    [1, 1, 0],
    [1, 0, 1]
])

members = [(0,2),(1,2),(2,3)]

K = np.zeros((12, 12))
for m, (i, j) in enumerate(members):
    dx, dy, dz = nodes[j] - nodes[i]
    L = np.sqrt(dx**2 + dy**2 + dz**2)
    a, b, c = dx/L, dy/L, dz/L

    B = np.array([[a**2, a*b,  a*c],
                  [a*b,  b**2, b*c],
                  [a*c,  b*c,  c**2]])
    k = np.block([[B, -B], [-B, B]]) * (A[m]*E[m]/L)
    dofs = [3*i, 3*i+1, 3*i+2, 3*j, 3*j+1, 3*j+2]
    K[np.ix_(dofs, dofs)] += k

K = np.array(K, dtype=float)
print("Global K:\n", K)

# remove fixed DOFs (u1, v1, u2, v2) -> keep rows/columns 4 and 5 (u3, v3)
free = [6, 7, 8]                      # node 2 only; nodes 0, 1, 3 are supports
K_red = K[np.ix_(free, free)]
print("Reduced K:\n", K_red)

# load at node 3: Fx = 10, Fy = -11
F = np.array([[10], [-11], [-12]])    # Fx, Fy, Fz at node 2
d = np.linalg.solve(K_red, F)
print("Displacements of node 2 (u, v, w):\n", d)

G = np.transpose(F)
strain_energy = 0.5*(G @ d)
print("Displacements of node 2 (u, v, w):\n", d)
print("Strain energy of the 3d truss \n", strain_energy)

fig = plt.figure()
ax = fig.add_subplot(projection="3d")

for m, (i, j) in enumerate(members):
    x = [nodes[i, 0], nodes[j, 0]]
    y = [nodes[i, 1], nodes[j, 1]]
    z = [nodes[i, 2], nodes[j, 2]]
    ax.plot(x, y, z, color="red", linewidth=2)


ax.text(1, 1, 0, "text")
ax.quiver(1, 1, 0, 10, -11, -12, length=0.6, normalize=True, color="blue")

U = np.zeros(12)
U[free] = d.ravel()
print("U:\n", U)

scale = 0.2 / max(abs(U))     # biggest displacement drawn as 0.2 units
nodes_def = nodes + (scale * U.reshape(4, 3))

fig_1 = plt.figure()
for m, (i, j) in enumerate(members):
    x = [nodes_def[i, 0], nodes_def[j, 0]]
    y = [nodes_def[i, 1], nodes_def[j, 1]]
    z = [nodes_def[i, 2], nodes_def[j, 2]]
    ax.plot(x, y, z, color="blue", linewidth=2)

plt.show()



