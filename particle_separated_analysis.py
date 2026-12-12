import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ========== CONSTANTS ==========
c = 10000 # const.c
m_e = 1 # const.m_e mass of the particle
m_i = 1836.152673

q = 1 # const.e charge of the particle
eps_0 = 1 #const.epsilon_0 vacuum permittivity
mu_0 = 1 #const.mu_0 vacuum permeability

# ========== SIMULATION PARAMETERS ==========
L = 100 # length of grid
N = 200 # number of cells
N_p = 100000 # particles
dt = 0.025
dx = L / N

# ========== INITIAL CONDITIONS ==========
n_e = 1
n_i = 1
v_th = 1

# =========== ANALYSIS ============
data = np.load("1D3V_electrostatic_PIC/two_stream_instability.npz")
t_diag = data["t_diag"]

electric_field_k = data["electric_field_k"]

N = 2 * (electric_field_k.shape[1] - 1)  # Number of grid points in Fourier space
k = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
amp = np.abs(electric_field_k) / (N/2)

n = np.arange(1, N//2 + 1)
odd = n[n % 2 == 1]

# ============= TIME EVOLUTION E(k) PLOTS ==============
fig, axis = plt.subplots(2, 1, figsize=(8, 6))

times_wanted = [0.03, 1, 6, 25, 130,]
idx = [np.argmin(np.abs(t_diag - t)) for t in times_wanted]

for j in idx:
    axis[0].semilogy(k[1:-1], amp[j, 1:-1], label=f"t = {t_diag[j]:.2f}", linewidth=0.7)
axis[0].set_xlabel("k"); 
axis[0].set_ylabel("|E(k)|")
axis[0].set_title("Field spectrum vs time")
axis[0].grid()
axis[0].legend()
axis[0].set_title(f"Electric Field in Fourier Space")

# =============== INITIAL CONDITIONS ===============
axis[1].semilogy(k[1:-1], amp[0, 1:-1], label=f"t = {t_diag[0]:.2f}")

# This is the Fourier transform of a triangle wave. Initially, the split particles'
# electric field can be approximated as a triangle wave.
axis[1].semilogy(k[odd], 8 * (L/4) / (np.pi**2 * odd**2), "k--", label="triangle-wave fourier transform")

# This is the Fourier transform of a square wave. Initially, the split particles'
# charge can be approximated as a sqaure wave, rho = +1 for 0 < x < L/2 and rho = -1 
# for L/2 < x < L. This is the same formula as the triangle-wave
axis[1].semilogy(k[odd], 2*L/(np.pi**2 * odd**2), color="r", label="square-wave fourier transform")

axis[1].set_xlabel("k")
axis[1].set_ylabel("|E(k)|")
axis[1].set_title(f"Initial Electric Field in Fourier Space: t = {t_diag[0]:.2f}")
axis[1].grid()
axis[1].legend()

plt.tight_layout()

# ================ PLOTTING E(x) =================
electric_field = data["electric_field"]
j = 4000

fig, axes = plt.subplots(figsize=(8, 6))

x = np.linspace(0, data["L"], data["N"], endpoint=False)
X_n = electric_field_k[j, 1:-1]

a_n = (2/N) * X_n.real
b_n = -(2/N) * X_n.imag
k_n = k[1:-1]
a_0 = electric_field_k[j, 0].real / N

for mode_num in [1,3,10,20,None]:
    E_x = np.array(a_0 + [np.sum(a_n[:mode_num] * np.cos(k_n[:mode_num] * pos) + \
                                 b_n[:mode_num] * np.sin(k_n[:mode_num] * pos)) for pos in x])
    axes.plot(x, E_x, label=f"Fourier Transform with {len(a_n[:mode_num])} modes", linewidth=1.5)

axes.plot(x, electric_field[j, :], "k--", label="Electric Field", alpha=0.4)

axes.set_xlabel("position")
axes.set_ylabel("Electric field")
axes.set_title(f"Electric field in box at t = {(data["t_diag"][j] - dt):.2f} s")
axes.grid()
axes.legend()

# =========== W-K Diagram Plotting ============

t_start = -2000
E = electric_field[t_start:] - electric_field[t_start:] .mean(axis=0)      # remove each node's time-mean
E = E * np.hanning(E.shape[0])[:, None]               # window along time

F = np.fft.rfft2(E)                                   # shape (n_t, N//2+1): (omega, k)
F = np.fft.fftshift(F, axes=0)                        # only the omega axis needs shifting
power = np.abs(F)**2

w = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(E.shape[0], d=dt))
k = 2*np.pi*np.fft.rfftfreq(E.shape[1], d=dx)

fig, axes = plt.subplots(figsize=(8, 6))
pcm = axes.pcolormesh(w, k, power.T, 
                    cmap="viridis", 
                    norm=mcolors    .LogNorm(vmin=power.max()*1e-8, vmax=power.max()))
                    
fig.colorbar(pcm, ax=axes, label="Power")

axes.set_xlim(-30, 30)
axes.set_ylim(0, 5)

axes.set_xlabel("W")
axes.set_ylabel("K")
axes.set_title(f"W-K Dispersion Diagram")
axes.grid()
plt.show()