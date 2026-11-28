import scipy.constants as const
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.special import ndtri          # inverse of the Gaussian CDF

# ========== CONSTANTS ==========
c = const.c
m_e = 1 # const.m_e mass of the particle
m_i = 1836.152673

q = 1 # const.e charge of the particle
eps_0 = 1 #const.epsilon_0 vacuum permittivity
mu_0 = 1 #const.mu_0 vacuum permeability

# ========== SIMULATION PARAMETERS ==========
L = 100 # length of grid
N = 100 # number of cells
N_p = 50000 # particles
dt = 0.05
dx = L / N

# ========== INITIAL CONDITIONS ==========
n_e = 1
n_i = 1
v_th = 1

macro_q_e = L / N_p * n_e * -q
macro_m_e = L / N_p * n_e * m_e

macro_q_i = L / N_p * n_i * q 
macro_m_i = L / N_p * n_i * m_i

w_p = 1 # np.sqrt(n_e * q_e**2 / (eps_0 * m_e)) # plasma frequency
debye_length = v_th / w_p # debye length

rng = np.random.default_rng(42)

v_b = 0.1                             
#v_e = np.concatenate([rng.normal(+v0, v_b, N_p // 2),    # half moving right
#                      rng.normal(-v0, v_b, N_p // 2)])   # half moving left


v_e = rng.normal(0, v_th, N_p)
x_e = rng.uniform(0, L, N_p) # initial position distribution
v_i = rng.normal(0, v_th * np.sqrt(m_e / m_i), N_p)
x_i = rng.uniform(0, L, N_p) # initial position distribution

v_e = np.concatenate([rng.normal(v_th, v_b, N_p // 2),    # half moving right
                    rng.normal(-v_th, v_b, N_p // 2)])

v_i = np.concatenate([rng.normal(v_th * np.sqrt(m_e / m_i), v_b * np.sqrt(m_e / m_i), N_p // 2),    # half moving right
                    rng.normal(-v_th * np.sqrt(m_e / m_i), v_b * np.sqrt(m_e / m_i), N_p // 2)])


# ========== INITIAL CONDITIONS FUNCTION ==========


# ========== GRID AND PARTICLE SETUP ==========
def get_charge_density(x, L, q, dx):
    """Gets charge density by using CIC 

    Parameters
    ----------
    x: list
        positions of particles
    L: int
        length of grid
    q: float
        charge of particle
    dx: float
        length of cell
    
    Returns
    -------
    rho: list
        charge density at each node
    cell_indices: list
        cell number each particle is in
    pos_in_cell: list
        normalised position of each particle 
        respective cell 
      """

    x_cell_units = (x % L) / dx # position in units of cells
    cell_indices = np.floor(x_cell_units).astype(int) # cell index for every particle at once
    pos_in_cell  = x_cell_units - cell_indices # fraction across the cell

    charge = (np.bincount(cell_indices, weights=q * (1 - pos_in_cell), minlength=N)
            + np.bincount((cell_indices + 1) % N, weights=q * pos_in_cell, minlength=N))


    rho = charge / dx 
    return rho, cell_indices, pos_in_cell

# ========== ELECTRIC FIELD ==========
def compute_electric_field (rho, dx):
    """Uses FFTs (Fast Fourier Transforms) to
    solve Poisson's equation to find potential,
    then gets electric field by finding derivative.

    Parameters
    ----------
    rho: list
        charge density
    dx: list
        length of cell
    
    Returns
    -------
    E: list
        electric field at each node
    """

    fft_rho = np.fft.fft(rho)
    fft_k = 2 * np.pi * np.fft.fftfreq(len(fft_rho), d = dx) # number of points, "time" step

    # creates mask for k == 0
    fft_k_zero = fft_k == 0

    potential_amplitudes = np.zeros_like(fft_rho, dtype=complex)
    # applies calculation only when k != 0
    potential_amplitudes[~fft_k_zero] = fft_rho[~fft_k_zero] / (eps_0 * fft_k[~fft_k_zero] ** 2)

    E = -1j * fft_k * potential_amplitudes
    E = np.fft.ifft(E).real # take the real part of the inverse

    return E

# ========== SIMULATING MOTION ==========
def leapfrog_method(x0, u0, E_p, q, m, dt):
    """Uses the leapfrog method to update velocity
    and position, due to the Lorentz force
    
    Parameters
    ----------
    x0: list
        initial position
    u0 : list
        initial velocity
    E_p: list
        electric field at each particle
    q: float
        charge of particle
    m: float
        mass of particle
    dt: float
        timestep

    Returns
    -------
    x: list
        updated positions
    v: list
        updated velocities
    """
    qm_ratio = q/m
    
    v = u0 + qm_ratio * E_p * dt       
    x = (x0 + v * dt) % L
    return x, v

# ========== PLOTTING ==========
def plot_initial_conditions(x, v):
    """Plots the distribution of positions 
    and velocities"""
        
    fig = plt.figure(figsize=(10, 5))
    axes = fig.subplots(1, 2)

    axes[0].hist(x, label='Particle Positions', bins=20)
    axes[0].set_xlabel('Position')
    axes[0].set_ylabel('Number of Particles')
    axes[0].set_title('Initial Particle Distribution')

    axes[1].hist(v, label='Particle Velocities', bins=20)
    axes[1].set_xlabel('Velocity')
    axes[1].set_ylabel('Number of Particles')
    axes[1].set_title('Initial Velocity Distribution')

    plt.tight_layout()
    plt.show()

def plot_phase_space(x, v):
    """Plots the phase space distribution"""
    
    fig = plt.figure(figsize=(6, 6))
    axes = fig.add_subplot(1, 1, 1)
    
    axes.scatter(x, v, s=1, label="Phase Space Distribution")
    
    axes.set_xlabel('Position')
    axes.set_ylabel('Velocity')
    axes.set_title('Phase Space Distribution')
    
    axes.set_xlim(0, L)
    axes.set_ylim(-4*v_th, 4*v_th)
    
    plt.grid()
    plt.show()

def animate_phase_space(x_hist, v_hist, t_hist, L, v_th, stride=10):
    """Plots the phase space distribution and animates its evolution
    over time.
    
    Parameters
    ----------
    x_hist: list
        positions of each particle and their
        evolutions
    v_hist: list
        velocities of each particle and their evolutions
    t_hist: list
        the time at each point
    L: float
        limit to be plotted on x-axis is +-L
    v_th: float
        thermal velocity, +-4*v_th is the y-axis limit  
    stride=10: int
        the function will only plot the stride'th frame,
        so by default, it's only plotting every 10th frame
    """

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(x_hist[0], v_hist[0], s=2)                                  
    title = ax.text(0.5, 1.02, "", transform=ax.transAxes, ha="center")
    ax.set_xlim(0, L)
    ax.set_ylim(-4 * v_th, 4 * v_th)
    ax.set_xlabel("position")
    ax.set_ylabel("velocity")

    def update(frame):                                                
        sc.set_offsets(np.column_stack([x_hist[frame], v_hist[frame]]))
        title.set_text(f"t = {t_hist[frame]:.2f}")
        return sc, title

    ani = animation.FuncAnimation(fig, update,                       
                                frames=range(0, len(t_hist), stride),
                                interval=30, blit=True)
    return fig, ani

def animate_i_e_phase_space(x_e_hist, x_i_hist, v_e_hist, v_i_hist, t_hist, L, v_th, stride=10):
    """Animates the phase space distribution but includes 
    both ions and electrons in the same plot
    
    Parameters
        ----------
        x_e_hist: list
            positions of each electron and their
            evolutions
        x_i_hist: list
            positions of each ion and their
            evolutions
        v_e_hist: list
            velocities of each electron and their evolutions
        v_i_hist: list
            velocities of each ion and their evolutions
        t_hist: list
            the time at each point
        L: float
            limit to be plotted on x-axis is +-L
        v_th: float
            thermal velocity, +-4*v_th is the y-axis limit  
        stride=10: int
            the function will only plot the stride'th frame,
            so by default, it's only plotting every 10th frame
        """

    fig, ax = plt.subplots(figsize=(6, 5))
    sc_e = ax.scatter(x_e_hist[0], v_e_hist[0], s=2, color="blue", label="electrons")                                  
    sc_i = ax.scatter(x_i_hist[0], v_i_hist[0], s=2, color="red", label="ions")  
    
    title = ax.text(0.5, 1.02, "", transform=ax.transAxes, ha="center")
    ax.set_xlim(0, L)
    ax.set_ylim(-4 * v_th, 4 * v_th)
    ax.set_xlabel("position")
    ax.set_ylabel("velocity")
    ax.legend()

    def update(frame):                                                
        sc_e.set_offsets(np.column_stack([x_e_hist[frame], v_e_hist[frame]]))
        sc_i.set_offsets(np.column_stack([x_i_hist[frame], v_i_hist[frame]]))
        title.set_text(f"t = {t_hist[frame]:.2f}")  
        return sc_e, sc_i, title

    ani = animation.FuncAnimation(fig, update,                       
                                frames=range(0, len(t_hist), stride),
                                interval=30, blit=True)
    return fig, ani


# ========== FIELD GATHER ==========
def gather(E, cell_idx, frac):
    """Interpolates the electric field from
    the nodes back to each particle from each cell
    
    E: list
        electric fields at each node
    cell_idx: list
        the cell number of each particle
    frac: list
        list of normalised positions each
        particle has within each cell

    Returns
    -------
    The electric field at each particles position    
    """

    return E[cell_idx] * (1 - frac) + E[(cell_idx + 1) % N] * frac


# ========== RUNNING SIMULATION ==========
def simulation_loop(L, dx,
                    x_e, x_i, 
                    v_e, v_i, 
                    q_e, q_i, 
                    m_e, m_i, 
                    dt, n_dt,
                    save_every=50, sub=5):
    """This is the main simulation loop that runs the 
    physics. It involves: using the initial conditions to
    get rho at the nodes, then the fields at the nodes, then
    the E-fields at the particles, then updates the particle and 
    velocities of the particles using the leapfrog method. It also
    does an initial half-step backwards the velocity in order to align
    it for the leapfrog method
    
    Parameters
    ----------
    L: float
        length of the simulation
    x_e, x_i: list
        particle positions
    v_e, v_i: list
        particle velocities
    q_e, q_i: float
        particle charges
    m_e, m_i: float
        particle masses
    dt: float
        timestep size
    n_dt: int
        number of timesteps
    save_every = 50: int
        saves the particle every n'th timestep
    sub = 5: int
        saves every n'th particle's data

    Returns
    -------
    particle data: dict
        saves it in the format:
        
        x_e, v_e,
        x_i, v_i, 
        t.
        
        There's also other data (part of the
        same dictionary), which is saved every 
        timestep and isn't affected by save_every:
        
        field_energy,
        kinetic,
        momentum,
        t_diag
    """

    qm_e = q_e / m_e
    qm_i = q_i / m_i

    n_save = (n_dt + save_every - 1) // save_every 
    n_sub_e = len(x_e[::sub])
    n_sub_i = len(x_i[::sub])

    x_e_hist = np.empty((n_save, n_sub_e), dtype=np.float32)
    v_e_hist = np.empty((n_save, n_sub_e), dtype=np.float32)
    x_i_hist = np.empty((n_save, n_sub_i), dtype=np.float32)
    v_i_hist = np.empty((n_save, n_sub_i), dtype=np.float32)
    t_hist = np.empty(n_save)

    field_energy = np.empty(n_dt)
    kinetic = np.empty(n_dt)
    momentum = np.empty(n_dt)

    # ====== initial half-step offset of the velocities ======
    rho_e, ci_e, f_e = get_charge_density(x_e, L, q_e, dx)
    rho_i, ci_i, f_i = get_charge_density(x_i, L, q_i, dx)
    rho = rho_e + rho_i

    E = compute_electric_field(rho, dx)
    v_e = v_e - qm_e * gather(E, ci_e, f_e) * dt / 2
    v_i = v_i - qm_i * gather(E, ci_i, f_i) * dt / 2

    # ====== main loop ======
    for i in range(n_dt):
        rho_e, ci_e, f_e = get_charge_density(x_e, L, q_e, dx)
        rho_i, ci_i, f_i = get_charge_density(x_i, L, q_i, dx)
        rho = rho_e + rho_i

        E = compute_electric_field(rho, dx)

        E_p_e = gather(E, ci_e, f_e)
        E_p_i = gather(E, ci_i, f_i)

        x_e, v_e = leapfrog_method(x_e, v_e, E_p_e, q_e, m_e, dt)
        x_i, v_i = leapfrog_method(x_i, v_i, E_p_i, q_i, m_i, dt)

        # diagnostics every step
        field_energy[i] = 0.5 * eps_0 * np.sum(E**2) * dx
        kinetic[i] = 0.5 * m_e * np.sum(v_e**2) + 0.5 * m_i * np.sum(v_i**2)
        momentum[i] = m_e * v_e.sum() + m_i * v_i.sum()

        # thinned phase-space snapshot
        if i % save_every == 0:
            j = i // save_every
            x_e_hist[j] = x_e[::sub]
            v_e_hist[j] = v_e[::sub]
            x_i_hist[j] = x_i[::sub]
            v_i_hist[j] = v_i[::sub]
            t_hist[j] = (i + 1) * dt

    return {
        "x_e": x_e_hist, "v_e": v_e_hist,
        "x_i": x_i_hist, "v_i": v_i_hist,
        "t": t_hist,
        "t_diag": dt * np.arange(1, n_dt + 1),
        "field_energy": field_energy,
        "kinetic": kinetic,
        "momentum": momentum,}

if __name__ == "__main__":

    out = simulation_loop(L, x_e, x_i, v_e, v_i,
                        macro_q_e, macro_q_i, macro_m_e, macro_m_i,
                        dx, dt, n_dt=50000, save_every=50, sub=5)

    np.savez("pic_run_two_beams.npz", **out, L=L, v_th=v_th, dt=dt)

    fig, ani = animate_i_e_phase_space(out["x_e"], out["x_i"], out["v_e"], out["v_i"],
                                        out["t"], L, v_th, stride=1)
    ani.save("ion_electron__two_beams_run.gif", writer="pillow", fps=30)
    plt.show()