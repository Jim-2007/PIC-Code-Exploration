# 1D Particle-in-Cell (PIC) Plasma Simulation

A small Python PIC code for a 1D electrostatic plasma with kinetic electrons and ions, plus the Boris algorithm for pushing charged particles in electric and magnetic fields. There are two versions: the original 1D (one velocity component) code, and a newer 1D3V version (see below).

## What it does

- **Model:** 1D electrostatic, two species (electrons and ions) as particles, periodic boundaries.
- **Output:** phase-space animations (`.gif`), and a `.npz` file with the saved particle snapshots

## How the PIC loop works

Each time step repeats four steps:

1. **Deposit:** spread each particle's charge onto the two nearest grid nodes with linear (cloud-in-cell, CIC) weights, then divide by the cell width `dx` to get the charge density `rho`.
2. **Solve Poisson's equation:** FFT `rho` to k-space, then `phi_k = rho_k / (eps_0 k^2)` and `E_k = -i k phi_k`, then inverse FFT to get `E(x)`. The `k = 0` mode is skipped, so the plasma must be neutral overall.
3. **Gather:** interpolate `E` from the nodes back to each particle, using the same CIC weights as the deposit.
4. **Push:** update the velocities and positions with the leapfrog method, and wrap positions around the periodic box.

Leapfrog keeps positions at whole steps and velocities at half steps:

$$v^{n+1/2}=v^{n-1/2}+\frac{q}{m}E(x^n)\,\Delta t,\qquad x^{n+1}=x^n+v^{n+1/2}\,\Delta t$$

The velocities start with a half-step offset.

## The Boris algorithm

The Boris pusher advances a charged particle in electric and magnetic fields. It splits the step into half an electric kick, a pure magnetic rotation, and the other half kick:

$$\mathbf{v}^-=\mathbf{v}^{n-1/2}+\frac{q\Delta t}{2m}\mathbf{E}$$

$$\mathbf{t}=\frac{q\Delta t}{2m}\mathbf{B},\qquad \mathbf{s}=\frac{2\mathbf{t}}{1+t^2}$$

$$\mathbf{v}'=\mathbf{v}^-+\mathbf{v}^-\times\mathbf{t},\qquad \mathbf{v}^+=\mathbf{v}^-+\mathbf{v}'\times\mathbf{s}$$

$$\mathbf{v}^{n+1/2}=\mathbf{v}^++\frac{q\Delta t}{2m}\mathbf{E},\qquad \mathbf{x}^{n+1}=\mathbf{x}^n+\mathbf{v}^{n+1/2}\Delta t$$

- The rotation conserves speed and turns the velocity by `2 arctan(qB dt / 2m)`.
- With `B = 0` it reduces to leapfrog, which is what the 1D PIC code uses. The 1D3V version uses the Boris push throughout.
- Choose `dt` so that `w_c dt` is at most about 0.3.
- **Relativistic version:** evolve `u = gamma v` instead of `v`, with `gamma = sqrt(1 + u^2/c^2)` taken from `u^-`.

## 1D3V version

The 1D3V code keeps one spatial dimension (`x`) but gives every particle all three velocity components (`vx`, `vy`, `vz`). The electric field is still electrostatic and only points along `x`, but an external magnetic field `B_ext` can now be set as a 3-vector, so the Boris rotation mixes the velocity components. With `B_ext = 0` the `vy` and `vz` components stay constant.

- **Saved every step:** field energy, kinetic energy, total momentum (3 components), the electric field `E(x, t)` and its Fourier modes. Particle snapshots are saved every `save_every` steps.
- **Example setups:** a thermal plasma, a split slab (electrons in one half of the box, ions in the other), two counter-streaming electron beams, and a magnetised run (`B_ext = [0, 0, 2]`) for the upper-hybrid frequency.

## Running it

```
pip install numpy scipy matplotlib pillow
python basic_PIC.py
```

Main parameters (set near the top of the file): `L` (box length), `N` (cells), `N_p` (particles per species), `dt`, `n_dt` (steps), `save_every` (steps between saved snapshots) and `sub` (save every `sub`-th particle).

The 1D3V script is run the same way and has the same parameters, plus `B_ext` (the external magnetic field) and the initial velocity setup in the `__main__` block. It saves its output to a `.npz` file, which the analysis scripts read.