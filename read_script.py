import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

v_th = 1
L = 100
m_e = 1 # const.m_e mass of the particle
m_i = 1836.152673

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

def plot_diagnostics(data):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    axes[0, 0].plot(data["t_diag"], data["kinetic"], label="Kinetic Energy")
    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("Kinetic Energy")
    axes[0, 0].legend()
    
    axes[0, 1].plot(data["t_diag"], data["field_energy"], label="Field Energy", color='orange')
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].set_ylabel("Field Energy")
    axes[0, 1].legend()
    
    axes[1, 0].plot(data["t_diag"], data["momentum"][:, 0], label="Momentum X", color='green')
    axes[1, 0].plot(data["t_diag"], data["momentum"][:, 1], label="Momentum Y", color='purple')
    axes[1, 0].plot(data["t_diag"], data["momentum"][:, 2], label="Momentum Z", color='blue')

    axes[1, 0].set_xlabel("Time")
    axes[1, 0].set_ylabel("Momentum")
    axes[1, 0].legend()
    
    E_tot = data["kinetic"] + data["field_energy"]
    rel = (E_tot - E_tot[0]) / E_tot[0]
    
    axes[1, 1].plot(data["t_diag"], rel, label="Relative Energy Change", color='red')
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("(E - E0)/E0")
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()

def plot_phase_space(x, v, v_th, t):
    
    fig = plt.figure(figsize=(6, 6))
    axes = fig.add_subplot(1, 1, 1)
    
    axes.scatter(x, v, s=1, label="Phase Space Distribution")
    
    axes.set_xlabel('Position')
    axes.set_ylabel('Velocity')
    axes.set_title(f'Phase Space Distribution - t: {t:.2f}')
    
    axes.set_xlim(0, L)
    axes.set_ylim(-4*v_th, 4*v_th)
    
    plt.grid()
    plt.show()

i = 2

data = np.load("1D3V_electrostatic_PIC/particles_split.npz")


#plot_phase_space(data["x_e"][i], data["v_e"][i, :, 0], v_th=v_th, t=data["t"][i])

#plot_phase_space(data["x_i"][i], data["v_i"][i, :, 0], v_th=v_th * np.sqrt(m_e / m_i), t=data["t"][i])

#ani_e = animate_phase_space(data["x_e"], data["v_e"][:, :, 0], data["t"], L, 2*v_th, stride=10)
#ani_i = animate_phase_space(data["x_i"], data["v_i"][:, :, 0], data["t"], L, 2*v_th * np.sqrt(m_e / m_i), stride=10)

#plot_diagnostics(data)

plt.show()
