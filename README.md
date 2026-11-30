# MR-ALDF-IV (v1.1.0)

**Moriya-Renormalized Analytical Ladder Dual-Fermion & Dual-Boson Suite** for correlated 3D electron systems, powered by a dependency-light odd-symmetric Discrete Lehmann Representation (DLR) engine (`mr_aldf_dlr.py`).

## Repository Structure

```text
MR_ALDF4/
├── mr_aldf_dlr.py            # Sparse odd-symmetric DLR engine + mIPT-4 / local-TPSC impurity solver
├── mr_aldf_level3.py         # Uniform-grid Level-III MR-ALDF solver + Maki-Thompson optics
├── mr_aldf_level4.py         # Level-IV Herglotz + 3D O(3) SCSA + TU-SBE Eg + AL optics + Nevanlinna
├── mr_aldf_level4_dlr.py     # Pillar 1: Ultra-low-T DLR Level-IV 3D Hubbard solver
├── mr_aldf_neel.py           # Pillar 2a: 2x2 sublattice 3D Neel AFM ordered-phase solver
├── mr_aldf_nambu_sc.py       # Pillar 2b: 2x2 Nambu Oh Eg (d-wave) superconducting solver
├── mr_aldf_ed.py             # Pillar 3a: Deterministic Lehmann ED Anderson impurity solver
├── mr_aldf_ed_vertex.py      # Pillar 3b: Exact 4-point Rank-R SVD vertex & divergence detector
├── mr_aldf_track4b.py        # Pillar 3c: Track IV-B ED-coupled 3D dual-fermion lattice solver
├── mr_aldf_gamma6.py         # Pillar 4: 3-particle gamma^(6) spin-polaron & 2-magnon contractions
├── mr_aldf_kanamori.py       # Pillar 5 (v1.1.0 patched): M=1,2,3 Kanamori solver + Pulay/DIIS
├── mr_aldf_altermagnet.py    # NEW (v1.1.0): 2-sublattice d-wave altermagnet & bilayer-dimer Dual-Boson solver
├── run_sweeps.py             # Quick verification runner for all pillars + altermagnet Model B
├── benchmarks/               # Verified JSON benchmark checkpoints (including bench_altermagnet_v1_1.json)
├── dft/                      # Optional: Co/Mn 212-MAB CIF, VASP, and Quantum ESPRESSO starter pack
└── figures/                  # Publication figures
```

## What's New in v1.1.0

1. **2-Sublattice Altermagnetic & Bilayer-Dimer Dual-Boson Solver (`mr_aldf_altermagnet.py`):**
   * Implements both **Model A** (`MRALDFAltermagnetSolver`, 3D layered checkerboard $d$-wave altermagnet) and **Model B** (`BilayerDimerAltermagnetSolver`, 3D vertical-dimer $d$-wave altermagnet with gapped optical paramagnons and low sublattice polarization $P_{\text{SL}}$).
   * Couples non-local inter-sublattice Coulomb repulsion $V_{AB}$ self-consistently via Dual-Boson charge dressing ($\boldsymbol{\chi}_c^{\text{full}}$, CDW stability margin $D_{\text{CDW}}^{\min}$, Moriya Pauli sum rule, dynamical screened self-energy $\Sigma_V$, and frequency-/momentum-dependent $W_{\text{scr}}(\mathbf{q}, i\Omega_m)$ in the pairing kernel).
   * Includes self-consistent Migdal–Eliashberg optical phonon feedback and an Arnoldi (`scipy.sparse.linalg.eigs`) linearized Eliashberg solver for singlet, inter-sublattice $\tau_x$, and triplet channels.
2. **Patched Multi-Orbital Kanamori Solver (`mr_aldf_kanamori.py`):**
   * Fixes the off-diagonal local-TPSC charge-matrix eigenvalue cap for $M > 1$ at $J_H/U < 0.22$, adds exact $\Delta\mu$-consistent outer hybridization updates, and integrates self-contained Pulay/DIIS acceleration (`use_diis=True`).

## Quick Start

Install dependencies (`numpy`, `scipy`) and run the full verification suite:

```bash
pip install -r requirements.txt
python run_sweeps.py
```

## Example: Model B Bilayer-Dimer Cooperative Phonon Run

```python
from mr_aldf_altermagnet import BilayerDimerAltermagnetSolver

solver = BilayerDimerAltermagnetSolver(
    U=7.2, T=0.056, delta=0.10, t_perp=1.5, t_par=0.75, t_am=0.25,
    g_ph=0.85, w_ph=0.35, V_AB=0.80, Lxy=8, Lz=4
)
state = solver.run(max_outer=35, tol=2e-4)
pair = solver.compute_pairing_eigenvalues(k_eigs=3, tol=1e-4)
print(f"Z_FS={state['Z_fs_avg']:.3f}, D_CDW={state['dual']['eig_cdw_min']:.3f}, lam_S1={pair['lam_singlet_1']:+.4f}")
```