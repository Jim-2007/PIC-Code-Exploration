import scipy.constants as const
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from datetime import datetime
import time

# ========== CONSTANTS ==========
c = 10000 # const.c
m_e = 1 # const.m_e mass of the particle
m_i = 1836.152673

q = 1 # const.e charge of the particle
eps_0 = 1 #const.epsilon_0 vacuum permittivity
mu_0 = 1 #const.mu_0 vacuum permeability

# ========== SIMULATION PARAMETERS ==========
L = 10 # length of grid
N = 200 # number of cells
N_p = 100000 # particles
dt = 0.025
dx = L / N

# ========== INITIAL CONDITIONS ==========
n_e = 1
n_i = 1
v_th = 1

B_ext = np.array([0, 0, 0]) # external magnetic field


# NOTE: This scales with range of particles positions, if they're initially
# split between 0 and L/2 then it's multiplied by L/2. If the range is 0 to L 
# then it's multiplied by L.
macro_q_e = (L) / N_p * n_e * -q
macro_m_e = (L) / N_p * n_e * m_e

macro_q_i = (L) / N_p * n_i * q 
macro_m_i = (L) / N_p * n_i * m_i

w_p = 1 # np.sqrt(n_e * q_e**2 / (eps_0 * m_e)) # plasma frequency
debye_length = v_th / w_p # debye length

# ========== INITIAL CONDITIONS FUNCTION ==========

def get_initial_3D_velocities(N_p, v_th, random_state=42):
    rng = np.random.default_rng(random_state)
    
    v = rng.normal(0, v_th, (N_p, 3))

    return v

def get_initial_3D_velocities_vth(N_p, v_spread, v_drift=0.0, random_state=42):
    rng = np.random.default_rng(random_state)
    v = rng.normal(0, v_spread, (N_p, 3))
    v[:, 0] += v_drift
    return v

def get_initial_1D_positions(N_p, L, random_state=42):
    rng = np.random.default_rng(random_state)
    return rng.uniform(0, L, N_p)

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
def boris_algorithm(L, x0, u0, E_p, B_ext, q, m, dt):
    """Uses the boris algorithm to update velocity
    and position, due to the Lorentz force
    
    Parameters
    ----------
    L: int
        length of the domain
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
    
    q_m_ratio = q/(2*m)

    u_minus = u0 + q_m_ratio*E_p*dt
    gamma = np.sqrt(1 + np.sum(u_minus**2, axis=1)/c**2)[:, np.newaxis]
    
    t = q_m_ratio*dt*B_ext/gamma
    s = 2*t/(1 + np.sum(t**2, axis=1)[:, np.newaxis])                             
    u_prime = u_minus + np.cross(u_minus, t)
    
    u_plus  = u_minus + np.cross(u_prime, s)
    u_new = u_plus + q_m_ratio*E_p*dt
    
    gamma_new = np.sqrt(1 + np.sum(u_new**2, axis=1)/c**2)
    
    return (x0 + u_new[:, 0]/gamma_new*dt) % L, u_new  

# ========== FIELD GATHER ==========
def gather(E, cell_idx, frac, E_off = False):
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

    E_p = np.zeros((len(cell_idx), 3))

    if E_off == False:
        E_p[:, 0] = E[cell_idx] * (1 - frac) + E[(cell_idx + 1) % N] * frac
        return E_p

    else:
        return E_p

# ========== RUNNING SIMULATION ==========
def simulation_loop(L, dx,
                    x_e, x_i, 
                    v_e, v_i, 
                    q_e, q_i, 
                    m_e, m_i, 
                    dt, n_dt,
                    save_every=50, sub=5, E_off = False):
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
    E_off = False: bool
        if True, the E-field is set to zero at the particles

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

    # ====== initial set-up to get saved arrays ready ======
    n_save = (n_dt + save_every - 1) // save_every 
    n_sub_e = len(x_e[::sub])
    n_sub_i = len(x_i[::sub])

    x_e_hist = np.empty((n_save, n_sub_e), dtype=np.float32)
    v_e_hist = np.empty((n_save, n_sub_e, 3), dtype=np.float32)
    x_i_hist = np.empty((n_save, n_sub_i), dtype=np.float32)
    v_i_hist = np.empty((n_save, n_sub_i, 3), dtype=np.float32)
    t_hist = np.empty(n_save)

    field_energy = np.empty(n_dt)
    kinetic = np.empty(n_dt)
    momentum = np.empty((n_dt, 3)) 
    electric_field_k = np.empty((n_dt, N//2 + 1), dtype=complex)
    electric_field = np.empty((n_dt, N))

    # ====== initial half-step offset of the velocities before main loop ======
    rho_e, ci_e, f_e = get_charge_density(x_e, L, q_e, dx)
    rho_i, ci_i, f_i = get_charge_density(x_i, L, q_i, dx)
    rho = rho_e + rho_i

    E = compute_electric_field(rho, dx)
    E_p_e = gather(E, ci_e, f_e, E_off = E_off)
    E_p_i = gather(E, ci_i, f_i, E_off = E_off)

    _, v_e = boris_algorithm(L, x_e, v_e, E_p_e, B_ext, q_e, m_e, -dt/2)
    _, v_i = boris_algorithm(L, x_i, v_i, E_p_i, B_ext, q_i, m_i, -dt/2)

    # ====== main loop ======
    for i in range(n_dt):
        rho_e, ci_e, f_e = get_charge_density(x_e, L, q_e, dx)
        rho_i, ci_i, f_i = get_charge_density(x_i, L, q_i, dx)
        rho = rho_e + rho_i

        E = compute_electric_field(rho, dx)

        E_p_e = gather(E, ci_e, f_e, E_off = E_off)
        E_p_i = gather(E, ci_i, f_i, E_off = E_off)

        x_e, v_e = boris_algorithm(L, x_e, v_e, E_p_e, B_ext, q_e, m_e, dt)
        x_i, v_i = boris_algorithm(L, x_i, v_i, E_p_i, B_ext, q_i, m_i, dt)

        # diagnostics every step
        field_energy[i] = 0.5 * eps_0 * np.sum(E**2) * dx
        kinetic[i] = 0.5 * m_e * np.sum(v_e**2) + 0.5 * m_i * np.sum(v_i**2)
        electric_field_k[i, :] = np.fft.rfft(E)
        electric_field[i, :] = E

        momentum[i] = m_e * v_e.sum(axis=0) + m_i * v_i.sum(axis=0)

        # thinned phase-space snapshot
        if i % save_every == 0:
            j = i // save_every
            x_e_hist[j] = x_e[::sub]
            v_e_hist[j] = v_e[::sub, :]
            x_i_hist[j] = x_i[::sub]
            v_i_hist[j] = v_i[::sub, :]
            t_hist[j] = (i + 1) * dt

    return {
        "x_e": x_e_hist, "v_e": v_e_hist,
        "x_i": x_i_hist, "v_i": v_i_hist,
        "t": t_hist,
        "t_diag": dt * np.arange(1, n_dt + 1),
        "field_energy": field_energy,
        "kinetic": kinetic,
        "momentum": momentum,
        "electric_field_k": electric_field_k,
        "electric_field": electric_field,
        }

def print_run_info(n_dt, E_off, start):
    """Prints the parameters of the run and its start time."""

    print("=" * 50)
    print(f"Running simulation...  started {start:%Y-%m-%d %H:%M:%S}")
    print("=" * 50)
    print(f"Particles per species : {N_p}   ({N_p / N:.0f} per cell)")
    print(f"Grid                  : L = {L}, N = {N}, dx = {dx:.3g}  (dx/lambda_D = {dx / debye_length:.2f})")
    print(f"Time                  : dt = {dt}, steps = {n_dt}, t_end = {n_dt * dt:g}")
    print(f"B_ext                 : {B_ext}   (w_c*dt = {np.linalg.norm(B_ext) * dt:.3f})")
    print(f"E field on particles  : {'OFF' if E_off else 'ON'}")
    print(f"Mass ratio m_i/m_e    : {m_i:.2f}")
    print("-" * 50)

if __name__ == "__main__":

    n_dt = 5000
    E_off = False

    start = datetime.now()
    t0 = time.time()

    print_run_info(n_dt, E_off, start)

    rng = np.random.default_rng(42)

    x_e = get_initial_1D_positions(N_p=N_p, L=L, random_state=53)
    x_i = get_initial_1D_positions(N_p=N_p, L=L, random_state=55)

    N_p_half = N_p // 2

    v_e_n = get_initial_3D_velocities_vth(N_p=N_p_half, v_spread=0.1,
                                        v_drift=-v_th, random_state=46)
    v_e_p = get_initial_3D_velocities_vth(N_p=N_p_half, v_spread=0.1, 
                                        v_drift=v_th, random_state=45)
    v_e = np.concatenate([v_e_p, v_e_n])

    v_i_n = get_initial_3D_velocities_vth(N_p=N_p_half, v_spread=0.1*np.sqrt(m_e/m_i), 
                                        v_drift=-v_th*np.sqrt(m_e/m_i), random_state=49)
    v_i_p = get_initial_3D_velocities_vth(N_p=N_p_half, v_spread=0.1*np.sqrt(m_e/m_i), 
                                        v_drift=v_th*np.sqrt(m_e/m_i), random_state=48)
    v_i = np.concatenate([v_i_p, v_i_n])


    out = simulation_loop(L, dx, x_e, x_i, v_e, v_i,
                        macro_q_e, macro_q_i, macro_m_e, macro_m_i,
                        dt, n_dt=n_dt, save_every=50, sub=5, E_off=E_off)

    np.savez("1D3V_electrostatic_PIC/two_stream_instability.npz",
             **out, L=L, v_th=v_th, dt=dt, N=N, N_p=N_p)

    print(f"Finished {datetime.now():%H:%M:%S}  (elapsed {time.time() - t0:.1f} s)")
