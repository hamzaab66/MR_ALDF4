# MR-ALDF-IV (v1.1.0): Moriya-Renormalized Analytical Ladder Dual-Fermion Suite

A closed, UV-finite, non-singular, and fully deterministic **QMC-free** diagrammatic extension of Dynamical Mean-Field Theory (DMFT) for three-dimensional (3D) repulsive Hubbard, multi-orbital Kanamori, and two-sublattice $d$-wave altermagnetic / bilayer-dimer models at finite temperature and hole doping.

Executing in $\mathcal{O}(N \log N)$ (uniform Matsubara) or $\mathcal{O}(r N \log N)$ (sparse DLR) time via 3D FFTs, the framework preserves exact analytical reduction to single-site DMFT ($d \to \infty$), the exact atomic limit and Heisenberg superexchange scale $T_N^{\mathrm{MF}} = zJ/4$ ($t \to 0$), and weak-coupling 3D Fermi-liquid behavior through $\mathcal{O}(U^2)$ plus exact $\mathcal{O}(U^3)$ non-local particle-hole and Kanamori particle-particle skeleton diagrams.

---

## What's New in v1.1.0

* **Pillar 6 — Two-Sublattice Altermagnetic & Bilayer-Dimer Dual-Boson Solver (`mr_aldf_altermagnet.py`):** Implements both Model~A (`MRALDFAltermagnetSolver`, checkerboard $\mathbf{q}=\mathbf{0}$ $d$-wave altermagnet) and Model~B (`BilayerDimerAltermagnetSolver`, low-$P_{\mathrm{SL}}$ vertical bilayer-dimer altermagnet) on sparse DLR grids up to $12\times 12\times 6$ ($1728$ sites), featuring full Dual-Boson inter-sublattice Coulomb $V_{AB}$ charge-ladder & CDW stability diagnostics (`eig_cdw_min`, `chi_cdw_max`), self-consistent optical-phonon normal self-energy $\Sigma_{\mathrm{ph}}(i\omega_n)$, and shifted Arnoldi (`which="LR"`) singlet/triplet Eliashberg eigenvalue extraction.
* **Pillar 5 Kanamori Convergence & Charge-Screening Patch (`mr_aldf_kanamori.py`):** Fixes spurious $\alpha_c = 0$ collapse for $M > 1, J_H/U < 0.22$ via a positive-definite local-TPSC charge matrix cap ($\le 0.90\,U$), enforces exact $+\Delta\mu$-consistent outer hybridization updates, and adds self-contained `_KanamoriPulayDIIS` acceleration (reducing $\mathrm{V_2O_3}$ residuals by $9\text{--}45\times$ while preserving exact $M=1$ parity).
* **Manuscript & Benchmarks (`MR_ALDF_4_v1.1.0.pdf`, `benchmarks/bench_altermagnet_v1_1.json`):** Rebuilds Page 35 Figure 4 natively in a crisp $3\times 2$ portrait vector layout, adds Section 7.8 (Pillar 6), Tables 13–14, Figure 5, and updates `run_sweeps.py` and `zenodo.json`.
* **DFT Verification Starter Pack (`CoMn_212MAB_DFT_StarterPack.zip`):** Cluster-ready CIF, VASP 6.x (`r2SCAN`), Quantum ESPRESSO 7.x (DFPT phonons), and Wannier90 inputs for mass-producible Co/Mn 212-MAB bilayer boride candidates.

---

## Core Physics & Capabilities

### Core Level-III / Level-IV Continuum Engine (Track IV-A)
* **QMC-Free Impurity Closure:** Exact fourth-spectral-moment interpolating perturbation theory (mIPT-4) with correlated kinetic band shift $\Delta B_{\mathrm{kin}}$, tail-subtracted Galitskii-Migdal double occupancy, and $(s, c, pp)$ local-TPSC sum rules.
* **UV-Regularized Rank-2 Vertex Closure:** Eliminates the $\mathcal{O}(\Omega_m^{+2})$ UV divergence of naive local matching, restores bare-$U$ charge asymptotics, and analytically detects charge-irreducible vertex divergence lines ($\mathcal{D}_c^{\mathrm{irr}} = 0$, crossing at $\beta U = 8$ in the atomic limit).
* **3D $O(3)$ Bosonic SCSA & Non-Singular Moriya Regularization:** Escapes spherical Berlin-Kac criticality ($\nu=1, \gamma=2, \eta=0$) via Bray's parameter-free microscopic 3D $O(3)$ SCSA ($\eta_{\mathrm{SCSA}} = 0.0790$, $\nu \approx 0.744$, $\gamma \approx 1.431$) enforced by the UV-tail-free excess Pauli sum rule.
* **Self-Consistent TU-SBE $E_g$ ($d$-Wave) Feedback:** Double-counting-free cross-channel pairing feedback on the cubic $O_h$ $E_g$ basis $\{\psi_{d_1}, \psi_{d_2}\}$ starting at $\mathcal{O}(U^4)$.
* **Smooth $C^\infty$ Dual-Inverse Herglotz Causality Control:** Eliminates Mott-insulating branch overflow ($\mathcal{C}_0 \le 0.762 < 1$) while preserving exact particle-hole symmetry and half-filling density ($n_{\mathrm{lat}} = 1.000000$).
* **Maki-Thompson + Aslamazov-Larkin Optics & 50-Digit Nevanlinna Continuation:** Captures AFM Umklapp backscattering ($\tau_{\mathrm{tr}}^{-1}/\tau_{\mathrm{sp}}^{-1} \to 2$), exact C-parity-obeying $2\times 2$ Aslamazov-Larkin optical drag ($\Pi_{xx}^{\mathrm{AL}} \sim 10^{-35}$ at $\delta=0$), and strictly causal ($\mathrm{Im}\,\Sigma^R < 0$) real-axis spectra via 50-digit Schur/Nevanlinna continuation.

### Six Production Pillars (Sparse DLR Suite)
1. **Pillar 1 — Sparse Odd-Symmetric DLR Engine:** Compresses Matsubara grids to $r_F = 22\text{--}42$ nodes, reaching $T = 0.02t$ and $L = 12$ ($N = 1728$ lattice sites) with zero tail truncation.
2. **Pillar 2 — Explicit 3D Ordered-Phase Solvers:** $2\times 2$ bipartite sublattice Néel AFM solver (capturing up to $28.8\%$ transverse-magnon suppression of $T_N^{3D}$ vs. AFM-DMFT) and $2\times 2$ Nambu-Gor'kov $O_h$ $E_g$ ($d$-wave) superconductor solver.
3. **Pillar 3 — Track IV-B Lehmann Exact Diagonalization:** Deterministic $(N_\uparrow, N_\downarrow)$ symmetry-sector ED impurity solver ($N_b = 3\text{--}5$ bath orbitals, max sector dim $\le 400$, zero sign problem) with Rank-6 SVD local vertices and multi-line $\Gamma_c^{\mathrm{irr}}$ divergence counting ($N_{\mathrm{div}} = 0 \to 10$).
4. **Pillar 4 — Deep-Mott Three-Particle $\gamma^{(6)}$ Contractions:** Analytical atomic-asymptote (Track IV-A) and source-field ED (Track IV-B) six-point cumulants capturing spin-polaron ($\mathcal{O}(\delta)$) and two-magnon feedback at $U \gg W$.
5. **Pillar 5 — Multi-Orbital Kanamori Oxide & Boride Solver:** $M = 1, 2, 3$ rotationally invariant Kanamori $(U, U', J_H, \Delta_{\mathrm{cf}})$ solver with exact $4^M$ Fock-space multiplets, $M\times M$ orbital-matrix dual ladders, positive-definite charge TPSC, and Pulay/DIIS mixing, benchmarked on $\mathrm{V_2O_3}$, OSMT, $R\mathrm{NiO_3}$, and Co/Ni $e_g$ vs. Mn boride proxies.
6. **Pillar 6 — Two-Sublattice Altermagnetic & Bilayer-Dimer Dual-Boson Superconductivity:** $2\times 2$ sublattice Dual-Boson $V_{AB}$ + optical-phonon solver contrasting soft $\mathbf{q}=\mathbf{0}$ AM-QCPs (Model A) against low-$P_{\mathrm{SL}}$ gapped bilayer-dimer $s_\pm$ pairing (Model B, $T_c = 0.0564\,E_0$, CDW-stable with $D_{\mathrm{CDW}}^{\min} \ge 0.854$ up to $V_{AB}/U = 0.222$).

---

## Quick Start

Install the required Python dependencies (Python $\ge$ 3.9):

```bash
pip install -r requirements.txt
```

Run the live six-pillar verification suite:

```bash
python run_sweeps.py
```

Run the Pillar 6 Dual-Boson bilayer-dimer altermagnet solver directly:

```python
from mr_aldf_altermagnet import BilayerDimerAltermagnetSolver

solver = BilayerDimerAltermagnetSolver(
    t_perp=1.5, t_par=0.75, tz=0.20, tz_ab=0.20, t_am=0.25,
    U=7.2, T=0.056, delta=0.10, g_ph=0.85, w_ph=0.35, V_AB=0.80,
    Lxy=8, Lz=4, full_dual_boson_VAB=True
)
state = solver.run(max_outer=35, tol=2e-4, mix=0.40)
pairing = solver.compute_pairing_eigenvalues(k_eigs=2, tol=1e-3)
print(f"Z_FS={state['Z_fs_avg']:.3f}, D_CDW={state['dual']['eig_cdw_min']:.3f}, lam_S1={pairing['lam_singlet_1']:+.4f}")
```

---

## Internal Module Map

| Workflow / Pillar | Required Suite Modules | Purpose |
| :--- | :--- | :--- |
| **Core Level-III / IV (Uniform Matsubara)** | `mr_aldf_level3.py`, `mr_aldf_level4.py` | Uniform-Matsubara Track IV-A solver: mIPT-4, Rank-2 vertices, Herglotz control, 3D $O(3)$ SCSA, TU-SBE $E_g$, MT+AL optics, and 50-digit Nevanlinna/Padé continuation. |
| **Pillar 1: Ultra-Low-$T$ Sparse DLR** | `mr_aldf_dlr.py`, `mr_aldf_level4_dlr.py`, `mr_aldf_gamma6.py` | Odd-symmetric DLR basis/interpolation engine + standalone Level-IV DLR solver ($T \ge 0.02t$, $L=12$). |
| **Pillar 2: 3D Ordered Phases** | `mr_aldf_dlr.py`, `mr_aldf_neel.py`, `mr_aldf_nambu_sc.py` | Explicit $2\times 2$ sublattice Néel AFM and $2\times 2$ Nambu $E_g$ ($d$-wave) superconducting solvers on sparse DLR grids. |
| **Pillar 3: Track IV-B Lehmann ED** | `mr_aldf_dlr.py`, `mr_aldf_ed.py`, `mr_aldf_ed_vertex.py`, `mr_aldf_track4b.py`, `mr_aldf_level4_dlr.py`, `mr_aldf_gamma6.py` | Symmetry-sector ED impurity solver, Rank-$R$ SVD local 4-point vertices, multi-line $N_{\mathrm{div}}$ counter, and Track IV-B dual-fermion driver. |
| **Pillar 4: Deep-Mott $\gamma^{(6)}$ Polarons** | `mr_aldf_dlr.py`, `mr_aldf_gamma6.py`, `mr_aldf_level4_dlr.py` | Self-consistent spin-polaron and two-magnon six-point vertex contractions coupled into the DLR loop. |
| **Pillar 5: Multi-Orbital Kanamori** | `mr_aldf_dlr.py`, `mr_aldf_kanamori.py` | Patched $M=1,2,3$ orbital-matrix dual-fermion solver with positive-definite charge TPSC and Pulay/DIIS mixing. |
| **Pillar 6: Altermagnet & Bilayer Dimer** | `mr_aldf_dlr.py`, `mr_aldf_altermagnet.py` | $2\times 2$ sublattice Dual-Boson $V_{AB}$ + cooperative optical-phonon solver and Arnoldi singlet/triplet Eliashberg eigensolver. |
| **Batch Verification** | `run_sweeps.py` | Executes the live six-pillar quick verification suite. |

---

## Repository Structure

```text
.
├── README.md
├── zenodo.json
├── requirements.txt
├── .gitignore
├── run_sweeps.py
├── mr_aldf_level3.py
├── mr_aldf_level4.py
├── mr_aldf_dlr.py
├── mr_aldf_level4_dlr.py
├── mr_aldf_neel.py
├── mr_aldf_nambu_sc.py
├── mr_aldf_ed.py
├── mr_aldf_ed_vertex.py
├── mr_aldf_track4b.py
├── mr_aldf_gamma6.py
├── mr_aldf_kanamori.py
├── mr_aldf_altermagnet.py
├── benchmarks/
│   ├── bench_*.json
│   ├── bench_altermagnet_v1_1.json
│   └── roadmap.json
├── dft/
│   └── CoMn_212MAB_DFT_StarterPack/
├── figures/
│   ├── fig1_mott_phase_diagram_600dpi.png
│   ├── fig2_optics_pairing_causality_600dpi.png
│   ├── fig3_level4_extension_600dpi.png
│   ├── fig4_five_pillars_portrait_3x2.{png,pdf}
│   └── fig5_pillar6_altermagnet_bilayer.{png,pdf}
└── papers/
    └── MR_ALDF_4_v1.1.0.pdf
```
