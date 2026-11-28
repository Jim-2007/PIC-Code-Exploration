# 1D Particle-in-Cell (PIC) Plasma Simulation

A small Python PIC code for a 1D electrostatic plasma with kinetic electrons and ions, plus the Boris algorithm for pushing charged particles in electric and magnetic fields.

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
- With `B = 0` it reduces to leapfrog, which is what the 1D PIC code uses.
- Choose `dt` so that `w_c dt` is at most about 0.3.
- **Relativistic version:** evolve `u = gamma v` instead of `v`, with `gamma = sqrt(1 + u^2/c^2)` taken from `u^-`.

## Running it

```
pip install numpy scipy matplotlib pillow
python basic_PIC.py
```

Main parameters (set near the top of the file): `L` (box length), `N` (cells), `N_p` (particles per species), `dt`, `n_dt` (steps), `save_every` (steps between saved snapshots) and `sub` (save every `sub`-th particle).
