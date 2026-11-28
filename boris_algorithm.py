import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as const

q = -const.e  # charge of the particle
m = const.m_e  # mass of the particle
c = const.c

vec_E = np.array([15, 0, 1])  # electric field
vec_B = np.array([0, 10, 0])  # magnetic field

x_0 = np.array([0, 0, 0])  # initial position
v_0 = np.array([0.8*c, 1, 0])  # initial velocity

omega_c = abs(q) * np.linalg.norm(vec_B) / m
T = 2 * np.pi / omega_c
dt = T / 50 # time step

# acceleration
acc_E = q / m * vec_E
t = q * dt / (2 * m) * vec_B
s = 2 * t / (1 + np.linalg.norm(t)**2)

def boris_algorithm(x, u, E, B, q, m, dt):
    h = q*dt/(2*m)
    u_minus = u + h*E
    gamma = np.sqrt(1 + (u_minus @ u_minus)/c**2) 
    t = h*B/gamma
    s = 2*t/(1 + t @ t)                             
    u_prime = u_minus + np.cross(u_minus, t)
    u_plus  = u_minus + np.cross(u_prime, s)
    u_new = u_plus + h*E
    gamma_new = np.sqrt(1 + (u_new @ u_new)/c**2)
    return x + u_new/gamma_new*dt, u_new  

positions = []
velocities = []

for _ in range(100):
    x_0, v_0 = boris_algorithm(x_0, v_0, acc_E, vec_B, q, m, dt)
    positions.append(x_0)
    velocities.append(v_0)

fig = plt.figure() 
axes = fig.add_subplot(projection = '3d')

axes.scatter([x[0] for x in positions], 
            [y[1] for y in positions], 
            [z[2] for z in positions], 
            c='r', marker='o')

axes.set_xlabel('X axis')
axes.set_ylabel('Y axis')
axes.set_zlabel('Z axis')

plt.show()
