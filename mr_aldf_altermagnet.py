# MR-ALDF-IV v1.1.0 (drop-in module)
"""
MR-ALDF-IV 2-Sublattice d-Wave Altermagnetic & Bilayer-Dimer Dual-Fermion /
Dual-Boson Cooperative Phonon Solver (mr_aldf_altermagnet.py)

Built directly on the MR-ALDF-IV sparse odd-symmetric DLR engine (mr_aldf_dlr.py).
Supports both:
  1. Model A (MRALDFAltermagnetSolver): 3D layered checkerboard 2-sublattice (A, B)
     d-wave altermagnet:
       H_0(k) = eps_0(k) tau_0 + t_AB(k) tau_+ + t_AB*(k) tau_- + d_z(k) tau_z
       eps_0(k) = -2 t2 (cos kx + cos ky) - 2 tz cos kz
       t_AB(k)  = -t1 * (1 + e^{-ikx} + e^{-iky} + e^{-i(kx+ky)}) - 2 tz_ab cos kz
       d_z(k)   = +2 t_am * (cos kx - cos ky)
  2. Model B (BilayerDimerAltermagnetSolver): 3D vertical-dimer d-wave altermagnet
     (low sublattice polarization P_SL, gapped optical dimer paramagnon):
       eps_0(k) = -2 t_par (cos kx + cos ky) - 2 tz cos kz
       t_AB(k)  = -t_perp - 2 tz_ab cos kz
       d_z(k)   = +2 t_am * (cos kx - cos ky)

Features:
  - Single-site fourth-moment mIPT-4 + (s, c) local-TPSC on DLR (exact by C4z symmetry).
  - Full 2x2 sublattice dual-fermion spin/charge ladders with non-singular Moriya
    Pauli sum rule and smooth 2x2 Herglotz causality protection.
  - Exact Dual-Boson non-local inter-sublattice Coulomb repulsion V_AB inside:
      (a) full 2x2 charge susceptibility chi_c^full = chi_c^(U) (I + V_AB chi_c^(U))^{-1}
          and interlayer CDW stability diagnostic (eig_cdw_min, chi_cdw_max),
      (b) Moriya Pauli sum rule coupling charge and spin fluctuations,
      (c) dynamical screened Coulomb self-energy Sigma_V from dW = W_scr - V_AB, and
      (d) frequency- and momentum-dependent screened W_scr(q, iOm) in pairing kernels.
  - Self-consistent Migdal-Eliashberg in-phase optical phonon normal self-energy Sigma_ph(iwn).
  - Exact Arnoldi (scipy.sparse.linalg.eigs, which='LR') 2x2-sublattice momentum- and
    Matsubara-resolved linearized Eliashberg solver for singlet, tau_x, and triplet channels.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigs
from mr_aldf_dlr import DLRBasis, solve_mipt4_impurity_dlr


class MRALDFAltermagnetSolver:
    def __init__(
        self,
        U=5.5,
        T=0.10,
        delta=0.08,
        t1=1.0,
        t2=0.15,
        tz=0.0,
        tz_ab=0.40,
        t_am=0.15,
        Lxy=8,
        Lz=4,
        g_ph=0.0,
        w_ph=0.35,
        V_AB=0.0,
        full_dual_boson_VAB=True,
        w_max=18.0,
        eps_dlr=1e-7,
    ):
        self.U = float(U)
        self.T = float(T)
        self.beta = 1.0 / self.T
        self.delta = float(delta)
        self.n_target = 1.0 - self.delta
        self.t1 = float(t1)
        self.t2 = float(t2)
        self.tz = float(tz)
        self.tz_ab = float(tz_ab)
        self.t_am = float(t_am)
        self.Lxy = int(Lxy)
        self.Lz = int(Lz)
        self.N = self.Lxy * self.Lxy * self.Lz
        self.g_ph = float(g_ph)
        self.w_ph = float(w_ph)
        self.V_AB = float(V_AB)
        self.full_dual_boson_VAB = bool(full_dual_boson_VAB)

        self.dlr = DLRBasis(self.beta, w_max=w_max, eps=eps_dlr)
        self._build_k_grid()

        # In-phase optical Einstein phonon: V_ph(iOm) = -2 g_ph^2 w_ph / (Om^2 + w_ph^2) <= 0
        self.D_ph_iOm = -2.0 * self.w_ph / (self.dlr.Om ** 2 + self.w_ph ** 2)
        self.V_ph_iOm = (self.g_ph ** 2) * self.D_ph_iOm

    def _build_k_grid(self):
        kxy = 2.0 * np.pi * np.arange(self.Lxy) / self.Lxy
        kz = 2.0 * np.pi * np.arange(self.Lz) / self.Lz
        KX, KY, KZ = np.meshgrid(kxy, kxy, kz, indexing="ij")
        self.KX, self.KY, self.KZ = KX, KY, KZ

        self.eps0 = -2.0 * self.t2 * (np.cos(KX) + np.cos(KY)) - 2.0 * self.tz * np.cos(KZ)
        self.t_AB = (
            -self.t1 * (1.0 + np.exp(-1j * KX) + np.exp(-1j * KY) + np.exp(-1j * (KX + KY)))
            - 2.0 * self.tz_ab * np.cos(KZ)
        )
        self.d_z = 2.0 * self.t_am * (np.cos(KX) - np.cos(KY))

        H0 = np.zeros((self.Lxy, self.Lxy, self.Lz, 2, 2), dtype=np.complex128)
        H0[..., 0, 0] = self.eps0 + self.d_z
        H0[..., 1, 1] = self.eps0 - self.d_z
        H0[..., 0, 1] = self.t_AB
        H0[..., 1, 0] = np.conj(self.t_AB)
        self.H0 = H0

        E_split = np.sqrt(np.abs(self.t_AB) ** 2 + self.d_z ** 2)
        self.E_plus = self.eps0 + E_split
        self.E_minus = self.eps0 - E_split
        self.P_SL_k = np.abs(self.d_z) / np.maximum(E_split, 1e-12)

        self.neg_xy = (-np.arange(self.Lxy)) % self.Lxy
        self.neg_z = (-np.arange(self.Lz)) % self.Lz

    def _neg_r(self, arr):
        return arr[:, self.neg_xy, :, :][:, :, self.neg_xy, :][:, :, :, self.neg_z]

    def _neg_k(self, arr):
        return self._neg_r(arr)

    def _reflect_k_Q(self, arr, Q_pair=(0, 0, 0)):
        """Map momentum k -> Q_pair - k (mod L) along axes (1, 2, 3) for finite-Q Cooper pairs."""
        qx, qy, qz = (int(Q_pair[0]) % self.Lxy, int(Q_pair[1]) % self.Lxy, int(Q_pair[2]) % self.Lz)
        if qx == 0 and qy == 0 and qz == 0:
            return self._neg_k(arr)
        ix = (qx - np.arange(self.Lxy)) % self.Lxy
        iy = (qy - np.arange(self.Lxy)) % self.Lxy
        iz = (qz - np.arange(self.Lz)) % self.Lz
        return arr[:, ix, :, :][:, :, iy, :][:, :, :, iz]

    def _k_iwn_to_r_tau(self, A):
        return np.fft.ifftn(self.dlr.iwn_to_tau(A), axes=(1, 2, 3))

    def _r_tau_to_q_iOm(self, X):
        return self.dlr.tauB_to_iOm(np.fft.fftn(X, axes=(1, 2, 3)))

    def _q_iOm_to_r_tau(self, V):
        return np.fft.ifftn(self.dlr.iOm_to_tauB(V), axes=(1, 2, 3))

    def _r_tau_to_k_iwn(self, S):
        return self.dlr.tau_to_iwn(np.fft.fftn(S, axes=(1, 2, 3)))

    @staticmethod
    def _inv2x2(M):
        a, b = M[..., 0, 0], M[..., 0, 1]
        c, d = M[..., 1, 0], M[..., 1, 1]
        det = a * d - b * c
        inv = np.empty_like(M)
        inv[..., 0, 0] = d / det
        inv[..., 0, 1] = -b / det
        inv[..., 1, 0] = -c / det
        inv[..., 1, 1] = a / det
        return inv

    def _symmetrize_Sig_dual(self, Sd):
        Sd_dag = np.conj(np.swapaxes(Sd[::-1], -1, -2))
        return 0.5 * (Sd + Sd_dag)

    def _herglotz_project_2x2(self, Sd, g_iwn, c_max=0.90):
        sgn = np.sign(self.dlr.wn)[:, None, None, None]
        g_im = np.abs(np.imag(g_iwn))[:, None, None, None]
        norm_gS = np.abs(g_iwn)[:, None, None, None] * np.sqrt(np.sum(np.abs(Sd) ** 2, axis=(-2, -1)))
        if float(np.max(norm_gS)) < 0.75 * c_max:
            return Sd
        S_H = 0.5 * (Sd + np.conj(np.swapaxes(Sd, -1, -2)))
        S_A = (Sd - np.conj(np.swapaxes(Sd, -1, -2))) / (2j)
        evals, evecs = np.linalg.eigh(S_A)
        mag = np.maximum(-sgn[..., None] * evals, 0.0)
        cap = c_max / np.maximum(g_im[..., None], 1e-12)
        mag_proj = np.where(mag > 0.7 * cap, cap * np.tanh(mag / cap), mag)
        evals_proj = -sgn[..., None] * mag_proj
        S_A_proj = np.einsum("...ik,...k,...jk->...ij", evecs, evals_proj, np.conj(evecs))
        return S_H + 1j * S_A_proj

    def _build_local_vertices(self, imp):
        dlr = self.dlr
        m0 = dlr.m0_idx
        c0 = imp["chi0_loc"]
        cL = imp["chi_Lam_loc"]
        cG0 = imp["chi0_G0"]

        ratio_sq = np.where(np.abs(cL) > 1e-14, (cG0 / np.where(np.abs(cL) > 1e-14, cL, 1.0)) ** 2, 0.0)
        U_sp, U_ch = imp["U_sp"], imp["U_ch"]

        gs = (-U_sp / np.maximum(1.0 - U_sp * cG0, 1e-10)) * ratio_sq
        gc = (+U_ch / np.maximum(1.0 + U_ch * cG0, 1e-10)) * ratio_sq
        gs[m0] = (2.0 * c0[m0] - imp["chi_imp_s"][m0]) / (2.0 * max(cL[m0] ** 2, 1e-14))
        gc[m0] = (2.0 * c0[m0] - imp["chi_imp_c"][m0]) / (2.0 * max(cL[m0] ** 2, 1e-14))
        gs = np.minimum(np.real(gs), 0.0)
        gc = np.maximum(np.real(gc), 0.0)
        return {"gs": gs, "gc": gc}

    def _dual_step_2x2(self, imp, vert, G_lat, G_dual):
        dlr = self.dlr
        Lam = imp["Lam"]
        s_Lam = np.sqrt(Lam)
        gs, gc = vert["gs"], vert["gc"]

        G0_r = self._k_iwn_to_r_tau(G_lat)
        G1_r = self._k_iwn_to_r_tau(s_Lam[:, None, None, None, None, None] * G_lat)
        Gd2_r = self._k_iwn_to_r_tau(Lam[:, None, None, None, None, None] * G_dual)

        def bubble_2x2(A_r, B_r):
            B_rev = np.swapaxes(self._neg_r(B_r)[::-1], -1, -2)
            return self._r_tau_to_q_iOm(A_r * B_rev)

        chi0_lat = bubble_2x2(G0_r, G0_r)
        chiL_lat = bubble_2x2(G1_r, G1_r)
        chi_dL2 = bubble_2x2(Gd2_r, Gd2_r)

        for a in (0, 1):
            chi0_lat[..., a, a] += (imp["chi0_loc"] - np.mean(chi0_lat[..., a, a], axis=(1, 2, 3)))[:, None, None, None]
            chiL_lat[..., a, a] += (imp["chi_Lam_loc"] - np.mean(chiL_lat[..., a, a], axis=(1, 2, 3)))[:, None, None, None]
        chi0_lat = 0.5 * (chi0_lat + np.conj(np.swapaxes(chi0_lat, -1, -2)))
        chiL_lat = 0.5 * (chiL_lat + np.conj(np.swapaxes(chiL_lat, -1, -2)))
        chi_dL2 = 0.5 * (chi_dL2 + np.conj(np.swapaxes(chi_dL2, -1, -2)))

        I2 = np.eye(2, dtype=np.complex128)[None, None, None, None, :, :]
        Ds = I2 + gs[:, None, None, None, None, None] * chi_dL2
        Dc = I2 + gc[:, None, None, None, None, None] * chi_dL2

        eig_c = np.linalg.eigvalsh(Dc)
        lam_c = max(0.0, 0.15 - float(np.min(eig_c)))
        Gamma_c = gc[:, None, None, None, None, None] * self._inv2x2(Dc + lam_c * I2)
        chi_c_U = 2.0 * chi0_lat - 2.0 * (chiL_lat @ Gamma_c @ chiL_lat)
        while float(np.min(np.real(chi_c_U[..., 0, 0]))) < -1e-6 and lam_c < 20.0:
            lam_c = max(lam_c * 2.0, 0.25)
            Gamma_c = gc[:, None, None, None, None, None] * self._inv2x2(Dc + lam_c * I2)
            chi_c_U = 2.0 * chi0_lat - 2.0 * (chiL_lat @ Gamma_c @ chiL_lat)

        # ---- Exact Dual-Boson non-local V_AB charge dressing & CDW stability check ----
        m0 = dlr.m0_idx
        use_db_vab = self.full_dual_boson_VAB and (self.V_AB > 0.0)
        if use_db_vab:
            V_mat = self.V_AB * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)[None, None, None, None, :, :]
            D_cdw = I2 + chi_c_U @ V_mat
            tr_cdw = np.real(D_cdw[..., 0, 0] + D_cdw[..., 1, 1])
            det_cdw = np.real(D_cdw[..., 0, 0] * D_cdw[..., 1, 1] - D_cdw[..., 0, 1] * D_cdw[..., 1, 0])
            eig_cdw_min = float(np.min(0.5 * (tr_cdw - np.sqrt(np.maximum(tr_cdw ** 2 - 4.0 * det_cdw, 0.0)))))
            lam_cdw_reg = max(0.0, 0.02 - eig_cdw_min)
            inv_D_cdw = self._inv2x2(D_cdw + lam_cdw_reg * I2)
            chi_c_full = self._inv2x2(I2 + V_mat @ chi_c_U + lam_cdw_reg * I2) @ chi_c_U
            chi_c_full = 0.5 * (chi_c_full + np.conj(np.swapaxes(chi_c_full, -1, -2)))
            W_scr = V_mat @ inv_D_cdw
            W_scr = 0.5 * (W_scr + np.conj(np.swapaxes(W_scr, -1, -2)))
            dW_scr = W_scr - V_mat
        else:
            eig_cdw_min = 1.0
            chi_c_full = chi_c_U
            W_scr = np.zeros_like(chi_c_U)
            dW_scr = np.zeros_like(chi_c_U)

        # Static interlayer CDW susceptibility chi_CDW(q, 0) = chi_AA - Re(chi_AB)
        chi_cdw_q0 = np.real(chi_c_full[m0, ..., 0, 0] - chi_c_full[m0, ..., 0, 1])
        chi_cdw_max = float(np.max(chi_cdw_q0))
        q_cdw_max = tuple(int(x) for x in np.unravel_index(np.argmax(chi_cdw_q0), chi_cdw_q0.shape))

        # ---- Moriya Pauli sum rule (with full V_AB-dressed chi_c_full when enabled) ----
        if use_db_vab:
            rhs_q = np.real(2.0 * chi0_lat[..., 0, 0] - chi_c_full[..., 0, 0])
            rhs_excess = float(dlr.boson_sum_from_iOm(np.mean(rhs_q, axis=(1, 2, 3))))
        else:
            rhs_c_q = np.real((chiL_lat @ Gamma_c @ chiL_lat)[..., 0, 0])
            rhs_excess = 2.0 * float(dlr.boson_sum_from_iOm(np.mean(rhs_c_q, axis=(1, 2, 3))))

        eig_s = np.linalg.eigvalsh(Ds)
        min_eig_s = float(np.min(eig_s))
        lam_s_floor = max(1e-5, 1e-4 - min_eig_s)

        def spin_excess(ls):
            Gs_mat = gs[:, None, None, None, None, None] * self._inv2x2(Ds + ls * I2)
            lhs_q = np.real((chiL_lat @ Gs_mat @ chiL_lat)[..., 0, 0])
            return -2.0 * float(dlr.boson_sum_from_iOm(np.mean(lhs_q, axis=(1, 2, 3)))) - rhs_excess

        if self.U < 1e-12 or rhs_excess <= 0.0 or spin_excess(lam_s_floor) <= 0.0:
            lam_s = lam_s_floor
        else:
            ls_hi = max(lam_s_floor * 2.0, 1.0)
            while spin_excess(ls_hi) > 0.0 and ls_hi < 1e5:
                ls_hi *= 3.0
            lam_s = float(brentq(spin_excess, lam_s_floor, ls_hi, xtol=1e-9))

        Gamma_s = gs[:, None, None, None, None, None] * self._inv2x2(Ds + lam_s * I2)
        chi_s_mat = 2.0 * chi0_lat - 2.0 * (chiL_lat @ Gamma_s @ chiL_lat)

        chi_s_q0 = chi_s_mat[m0, 0, 0, 0]
        chi_AM_0 = float(np.real(chi_s_q0[0, 0] - chi_s_q0[0, 1]))
        chi_FM_0 = float(np.real(chi_s_q0[0, 0] + chi_s_q0[0, 1]))
        eigs_chi_s0 = np.linalg.eigvalsh(chi_s_mat[m0])
        chi_s_max = float(np.max(eigs_chi_s0))
        q_max_idx = tuple(int(x) for x in np.unravel_index(np.argmax(eigs_chi_s0[..., 1]), eigs_chi_s0[..., 1].shape))

        chi_AM_iOm = np.real(chi_s_mat[:, 0, 0, 0, 0, 0] - chi_s_mat[:, 0, 0, 0, 0, 1])
        r1 = chi_AM_iOm[m0 + 1] / max(chi_AM_iOm[m0], 1e-12)
        w_sf_est = float(dlr.Om[m0 + 1] * r1 / max(1.0 - r1, 1e-6)) if 0.0 < r1 < 1.0 else float(dlr.Om[m0 + 1])

        gs_m = gs[:, None, None, None, None, None] * I2
        gc_m = gc[:, None, None, None, None, None] * I2
        V_s = 1.5 * gs[:, None, None, None, None, None] * (
            0.5 * ((Gamma_s - 0.5 * gs_m) @ chi_dL2 + chi_dL2 @ (Gamma_s - 0.5 * gs_m))
        )
        V_c = 0.5 * gc[:, None, None, None, None, None] * (
            0.5 * ((Gamma_c - 0.5 * gc_m) @ chi_dL2 + chi_dL2 @ (Gamma_c - 0.5 * gc_m))
        )
        V_ph_mat = V_s + V_c
        V_r = self._q_iOm_to_r_tau(V_ph_mat)
        Sig_dual_unw = self._r_tau_to_k_iwn(self._neg_r(V_r)[::-1] * Gd2_r)
        Sig_dual = Lam[:, None, None, None, None, None] * Sig_dual_unw

        # Add dynamical screened GW-like V_AB charge-fluctuation self-energy
        if use_db_vab:
            neg_dW_r = self._q_iOm_to_r_tau(-dW_scr)
            Sig_V = self._r_tau_to_k_iwn(self._neg_r(neg_dW_r)[::-1] * G0_r)
            Sig_dual = Sig_dual + Sig_V

        Sig_dual = self._symmetrize_Sig_dual(Sig_dual)

        if self.g_ph > 0.0:
            V_ph_pos_tau = np.real(dlr.iOm_to_tauB(-self.V_ph_iOm))
            g_loc_iwn = np.mean(G_lat[..., 0, 0], axis=(1, 2, 3))
            g_loc_tau = np.real(dlr.iwn_to_tau(g_loc_iwn))
            Sig_ph_iwn = dlr.tau_to_iwn(V_ph_pos_tau[::-1] * g_loc_tau)
            Sig_ph_iwn = 0.5 * (Sig_ph_iwn + np.conj(Sig_ph_iwn[::-1]))
        else:
            Sig_ph_iwn = np.zeros(dlr.r_F, dtype=np.complex128)

        return {
            "Sig_dual": Sig_dual,
            "Sig_ph_iwn": Sig_ph_iwn,
            "Gamma_s": Gamma_s,
            "Gamma_c": Gamma_c,
            "W_scr": W_scr,
            "chi_s_mat": chi_s_mat,
            "chi_c_mat": chi_c_full,
            "lam_s": lam_s,
            "lam_c": lam_c,
            "eig_cdw_min": eig_cdw_min,
            "chi_cdw_max": chi_cdw_max,
            "q_cdw_max": q_cdw_max,
            "chi_AM_0": chi_AM_0,
            "chi_FM_0": chi_FM_0,
            "chi_s_max": chi_s_max,
            "q_max_idx": q_max_idx,
            "w_sf_est": w_sf_est,
        }

    def run(self, max_outer=40, tol=2e-4, mix=0.45, verbose=False):
        dlr = self.dlr
        iwn = dlr.iwn
        I2 = np.eye(2, dtype=np.complex128)[None, None, None, None, :, :]

        M2 = float(np.mean(np.real((self.H0 @ self.H0)[..., 0, 0])))
        Delta = M2 / (iwn + 1j * np.sign(dlr.wn) * 1.0)
        mu = 0.5 * self.U - 1.5 * self.delta
        Sig_dual = np.zeros((dlr.r_F, self.Lxy, self.Lxy, self.Lz, 2, 2), dtype=np.complex128)
        Sig_ph_iwn = np.zeros(dlr.r_F, dtype=np.complex128)

        last_dual = last_imp = last_vert = None
        err = 1.0

        for it in range(1, max_outer + 1):
            imp = solve_mipt4_impurity_dlr(dlr, Delta, self.U, mu, self.n_target)
            g_iwn = imp["g"]
            Sig_imp = imp["Sig_imp"]

            Sd_proj = self._herglotz_project_2x2(Sig_dual, g_iwn)
            Sig_nl = Sd_proj @ self._inv2x2(I2 + g_iwn[:, None, None, None, None, None] * Sd_proj)
            Sig_tot = (Sig_imp + Sig_ph_iwn)[:, None, None, None, None, None] * I2 + Sig_nl

            def lattice_G(mu_try):
                invG = (iwn + mu_try)[:, None, None, None, None, None] * I2 - self.H0[None, ...] - Sig_tot
                return self._inv2x2(invG)

            def dens_err(mu_try):
                G_try = lattice_G(mu_try)
                G_loc_A = np.mean(G_try[..., 0, 0], axis=(1, 2, 3))
                return float(dlr.density_from_G_iwn(G_loc_A)) - self.n_target

            mu = float(brentq(dens_err, -0.7 * dlr.w_max, 0.7 * dlr.w_max, xtol=1e-9))
            G_lat = lattice_G(mu)

            imp = solve_mipt4_impurity_dlr(dlr, Delta, self.U, mu, self.n_target)
            vert = self._build_local_vertices(imp)
            g_iwn = imp["g"]
            Sig_imp = imp["Sig_imp"]

            G_dmft = self._inv2x2(
                (1.0 / g_iwn + Delta - Sig_ph_iwn)[:, None, None, None, None, None] * I2 - self.H0[None, ...]
            )
            G_dual_0 = G_dmft - g_iwn[:, None, None, None, None, None] * I2
            G_dual = G_dual_0 @ self._inv2x2(I2 - Sd_proj @ G_dual_0)

            dual_res = self._dual_step_2x2(imp, vert, G_lat, G_dual)
            Sd_new = self._herglotz_project_2x2(dual_res["Sig_dual"], g_iwn)
            Sph_new = dual_res["Sig_ph_iwn"]

            G_loc_A = np.mean(G_lat[..., 0, 0], axis=(1, 2, 3))
            Delta_new = Delta + (1.0 / g_iwn - 1.0 / G_loc_A)
            Delta_new = 0.5 * (Delta_new + np.conj(Delta_new[::-1]))
            sgn = np.sign(dlr.wn)
            Delta_new = np.real(Delta_new) + 1j * np.where(sgn * np.imag(Delta_new) > 0, 0.0, np.imag(Delta_new))

            err = max(
                float(np.max(np.abs(Delta_new - Delta))),
                float(np.max(np.abs(Sd_new - Sig_dual))),
                float(np.max(np.abs(Sph_new - Sig_ph_iwn))),
            )

            Delta = (1.0 - mix) * Delta + mix * Delta_new
            Sig_dual = (1.0 - mix) * Sig_dual + mix * Sd_new
            Sig_ph_iwn = (1.0 - mix) * Sig_ph_iwn + mix * Sph_new

            last_dual, last_imp, last_vert = dual_res, imp, vert
            if verbose and (it % 5 == 0 or err < tol):
                print(
                    f"  it={it:2d} err={err:.2e} mu={mu:.4f} D={imp['D_imp']:.4f} "
                    f"chi_AM={dual_res['chi_AM_0']:.2f} chi_s_max={dual_res['chi_s_max']:.2f} "
                    f"D_CDW={dual_res['eig_cdw_min']:.3f} lam_s={dual_res['lam_s']:.3f}"
                )
            if err < tol:
                break

        w0_idx = dlr.r_half
        w0 = dlr.wn[w0_idx]
        Z_imp = float(1.0 / (1.0 - np.imag(last_imp["Sig_imp"][w0_idx]) / w0))
        Sd_proj = self._herglotz_project_2x2(Sig_dual, last_imp["g"])
        Sig_nl = Sd_proj @ self._inv2x2(I2 + last_imp["g"][:, None, None, None, None, None] * Sd_proj)
        Sig_tot = (last_imp["Sig_imp"] + Sig_ph_iwn)[:, None, None, None, None, None] * I2 + Sig_nl
        G_lat = self._inv2x2((iwn + mu)[:, None, None, None, None, None] * I2 - self.H0[None, ...] - Sig_tot)

        im_sig_w0 = np.imag(Sig_tot[w0_idx, ..., 0, 0])
        Z_k = 1.0 / (1.0 - im_sig_w0 / w0)
        lam_ph_eff = float(-np.imag(Sig_ph_iwn[w0_idx]) / w0)
        A0_k = np.maximum(-np.imag(G_lat[w0_idx, ..., 0, 0] + G_lat[w0_idx, ..., 1, 1]), 0.0)
        A0_w = A0_k / np.sum(A0_k)
        Z_fs_avg = float(np.sum(A0_w * Z_k))
        P_SL_fs = float(np.sqrt(np.sum(A0_w * (self.P_SL_k ** 2))))
        C0 = float(np.max(np.abs(np.imag(Sd_proj[w0_idx])) * abs(np.imag(last_imp["g"][w0_idx]))))

        self.state = {
            "imp": last_imp,
            "vert": last_vert,
            "dual": last_dual,
            "G_lat": G_lat,
            "Sig_tot": Sig_tot,
            "Sig_ph_iwn": Sig_ph_iwn,
            "mu": mu,
            "Z_imp": Z_imp,
            "Z_fs_avg": Z_fs_avg,
            "lam_ph_eff": lam_ph_eff,
            "P_SL_fs": P_SL_fs,
            "C0": C0,
            "converged": err < tol,
            "err": err,
        }
        return self.state

    def compute_pairing_eigenvalues(self, k_eigs=3, tol=1e-4, Q_pair=(0, 0, 0), h_am_split=0.0):
        """
        Solve the 2x2-sublattice momentum- and Matsubara-resolved linearized Eliashberg
        equation for Cooper pairs with arbitrary center-of-mass momentum Q_pair = (qx, qy, qz)
        in discrete grid units (Q = 2*pi*(qx/Lxy, qy/Lxy, qz/Lz)):
          - Q_pair = (0, 0, 0):               uniform BCS / s_+- / d-wave pairing
          - Q_pair = (Lxy//2, Lxy//2, 0):     staggered Q = (pi, pi, 0) eta-pairing
        """
        Q_pair = (int(Q_pair[0]) % self.Lxy, int(Q_pair[1]) % self.Lxy, int(Q_pair[2]) % self.Lz)
        st = self.state
        dlr = self.dlr
        imp = st["imp"]
        vert = st["vert"]
        dual = st["dual"]
        G_lat = st["G_lat"]
        Lam = imp["Lam"]
        I2 = np.eye(2, dtype=np.complex128)[None, None, None, None, :, :]
        gs, gc = vert["gs"], vert["gc"]

        V_sc_sing = (
            -1.5 * dual["Gamma_s"]
            + 0.5 * dual["Gamma_c"]
            - 0.5 * (gc - gs)[:, None, None, None, None, None] * I2
        )
        V_sc_trip = (
            +0.5 * dual["Gamma_s"]
            + 0.5 * dual["Gamma_c"]
            - 0.5 * (gc + gs)[:, None, None, None, None, None] * I2
        )

        # Split non-decaying static high-frequency asymptotes out of iOm -> tauB
        # transforms so static interactions (especially V_AB * tau_x) are evaluated
        # analytically via exact dlr.fermion_sym_sum with zero Dirac-delta Gibbs ringing.
        V_sc_sing_stat = 0.5 * (V_sc_sing[0] + V_sc_sing[-1])
        V_sc_sing_dyn = V_sc_sing - V_sc_sing_stat[None, ...]
        V_sc_trip_stat = 0.5 * (V_sc_trip[0] + V_sc_trip[-1])
        V_sc_trip_dyn = V_sc_trip - V_sc_trip_stat[None, ...]

        if self.V_AB > 0.0:
            off_diag = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
            V_coul_stat = np.broadcast_to(
                (self.V_AB * off_diag)[None, None, None, :, :],
                (self.Lxy, self.Lxy, self.Lz, 2, 2),
            ).copy()
        else:
            V_coul_stat = np.zeros((self.Lxy, self.Lxy, self.Lz, 2, 2), dtype=np.complex128)

        if self.full_dual_boson_VAB and self.V_AB > 0.0:
            dW_scr = dual["W_scr"] - V_coul_stat[None, ...]
            V_pc_dyn = self.V_ph_iOm[:, None, None, None, None, None] + dW_scr
        else:
            V_pc_dyn = np.broadcast_to(self.V_ph_iOm[:, None, None, None, None, None], V_sc_sing.shape).copy()

        h_am_split = float(h_am_split)
        if abs(h_am_split) > 0.0:
            # Rigid altermagnetic spin-splitting diagnostic: H_AM = h_am_split * tau_z * sigma_z
            # Exact opposite-spin degeneracy E_A,up(k) = E_B,dn(Q-k) is preserved at Q=(pi,pi,0)!
            tau_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)[None, None, None, None, :, :]
            invG_lat = self._inv2x2(G_lat)
            G_up = self._inv2x2(invG_lat - h_am_split * tau_z)
            G_dn = self._inv2x2(invG_lat + h_am_split * tau_z)
            G_up_neg = np.swapaxes(self._reflect_k_Q(G_up, Q_pair)[::-1], -1, -2)
            G_dn_neg = np.swapaxes(self._reflect_k_Q(G_dn, Q_pair)[::-1], -1, -2)
        else:
            G_up = G_dn = G_lat
            G_up_neg = G_dn_neg = np.swapaxes(self._reflect_k_Q(G_lat, Q_pair)[::-1], -1, -2)
        V_sc_sing_dyn_r = self._q_iOm_to_r_tau(V_sc_sing_dyn)
        V_sc_trip_dyn_r = self._q_iOm_to_r_tau(V_sc_trip_dyn)
        V_pc_dyn_r = self._q_iOm_to_r_tau(V_pc_dyn)

        V_sc_sing_stat_r = np.fft.ifftn(V_sc_sing_stat, axes=(0, 1, 2))
        V_sc_trip_stat_r = np.fft.ifftn(V_sc_trip_stat, axes=(0, 1, 2))
        V_coul_stat_r = np.fft.ifftn(V_coul_stat, axes=(0, 1, 2))

        shape = (dlr.r_F, self.Lxy, self.Lxy, self.Lz, 2, 2)
        dim = int(np.prod(shape))

        def even_freq(P):
            return 0.5 * (P + P[::-1])

        def proj_full_singlet(P):
            P = even_freq(P)
            return 0.5 * (P + np.swapaxes(self._reflect_k_Q(P, Q_pair), -1, -2))

        def proj_inter_singlet(P):
            P = even_freq(P)
            out = np.zeros_like(P)
            P_ab = 0.5 * (P[..., 0, 1] + self._reflect_k_Q(P[..., 1, 0], Q_pair))
            out[..., 0, 1] = P_ab
            out[..., 1, 0] = self._reflect_k_Q(P_ab, Q_pair)
            return out

        def proj_triplet(P):
            P = even_freq(P)
            return 0.5 * (P - np.swapaxes(self._reflect_k_Q(P, Q_pair), -1, -2))

        def solve_sector(projector, is_triplet=False):
            V_sc_dyn_r = V_sc_trip_dyn_r if is_triplet else V_sc_sing_dyn_r
            V_sc_stat_r = V_sc_trip_stat_r if is_triplet else V_sc_sing_stat_r

            def matvec(v):
                Phi = projector(v.reshape(shape))
                if abs(h_am_split) > 0.0:
                    F_pos = 0.5 * (G_up @ Phi @ G_dn_neg + G_dn @ Phi @ G_up_neg)
                else:
                    F_pos = G_up @ Phi @ G_dn_neg
                F_lam = Lam[:, None, None, None, None, None] * F_pos

                F_r = self._k_iwn_to_r_tau(F_pos)
                F_lam_r = self._k_iwn_to_r_tau(F_lam)
                Phi_sc_dyn = -Lam[:, None, None, None, None, None] * self._r_tau_to_k_iwn(V_sc_dyn_r * F_lam_r)
                Phi_pc_dyn = -self._r_tau_to_k_iwn(V_pc_dyn_r * F_r)

                F_sum_k = dlr.fermion_sym_sum(F_pos)
                F_lam_sum_k = dlr.fermion_sym_sum(F_lam)
                Phi_coul_stat = -np.fft.fftn(
                    V_coul_stat_r * np.fft.ifftn(F_sum_k, axes=(0, 1, 2)),
                    axes=(0, 1, 2),
                )
                Phi_sc_stat = -Lam[:, None, None, None, None, None] * np.fft.fftn(
                    V_sc_stat_r * np.fft.ifftn(F_lam_sum_k, axes=(0, 1, 2)),
                    axes=(0, 1, 2),
                )[None, ...]

                return projector(Phi_sc_dyn + Phi_sc_stat + Phi_pc_dyn + Phi_coul_stat[None, ...]).ravel()

            op = LinearOperator((dim, dim), matvec=matvec, dtype=np.complex128)
            rng = np.random.default_rng(42)
            v0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
            v0 = projector(v0.reshape(shape)).ravel()
            vals, vecs = eigs(op, k=k_eigs, which="LR", v0=v0, tol=tol, maxiter=80)
            idx = np.argsort(-np.real(vals))
            vals = vals[idx]
            vecs = vecs[:, idx]
            Phi_top = vecs[:, 0].reshape(shape)
            return vals, Phi_top

        vals_s, Phi_s = solve_sector(proj_full_singlet, is_triplet=False)
        vals_inter, _ = solve_sector(proj_inter_singlet, is_triplet=False)
        vals_t, _ = solve_sector(proj_triplet, is_triplet=True)

        w_inter = float(np.sum(np.abs(Phi_s[..., 0, 1]) ** 2 + np.abs(Phi_s[..., 1, 0]) ** 2))
        w_intra = float(np.sum(np.abs(Phi_s[..., 0, 0]) ** 2 + np.abs(Phi_s[..., 1, 1]) ** 2))
        inter_frac = w_inter / max(w_inter + w_intra, 1e-15)

        if Q_pair[0] == Q_pair[1]:
            Phi_c4 = np.swapaxes(Phi_s, 1, 2).copy()
            Phi_c4 = Phi_c4[..., [1, 0], :][..., :, [1, 0]]
            c4_parity = float(np.real(np.vdot(Phi_s, Phi_c4)) / max(np.vdot(Phi_s, Phi_s).real, 1e-15))
        else:
            c4_parity = float("nan")

        return {
            "Q_pair": Q_pair,
            "h_am_split": h_am_split,
            "lam_singlet_1": float(np.real(vals_s[0])),
            "lam_singlet_2": float(np.real(vals_s[1])),
            "inter_sublattice_frac": inter_frac,
            "c4_parity": c4_parity,
            "lam_inter_tau_x": float(np.real(vals_inter[0])),
            "lam_triplet_1": float(np.real(vals_t[0])),
        }



    def scan_pair_momenta(self, Q_list=None, k_eigs=2, tol=1e-3, h_am_split=0.0):
        """
        Evaluate leading pairing eigenvalues across a list of pair center-of-mass momenta
        Q_pair on the already-converged normal state (zero extra normal-state iterations).
        Defaults to high-symmetry in-plane momenta: Gamma=(0,0,0), X=(pi,0,0), M=(pi,pi,0).
        """
        if Q_list is None:
            half = self.Lxy // 2
            Q_list = [(0, 0, 0), (half, 0, 0), (half, half, 0)]
        results = []
        for Q in Q_list:
            results.append(
                self.compute_pairing_eigenvalues(k_eigs=k_eigs, tol=tol, Q_pair=Q, h_am_split=h_am_split)
            )
        return results

class BilayerDimerAltermagnetSolver(MRALDFAltermagnetSolver):
    """
    Model B: 3D Vertical-Dimer d-Wave Altermagnet with gapped optical A-B dimer
    paramagnons, low sublattice polarization P_SL, and full Dual-Boson V_AB screening.
      eps_0(k) = -2 t_par (cos kx + cos ky) - 2 tz cos kz
      t_AB(k)  = -t_perp - 2 tz_ab cos kz
      d_z(k)   = +2 t_am (cos kx - cos ky)
    """

    def __init__(self, t_perp=1.5, t_par=0.75, tz_ab=0.20, tz=0.20, t_am=0.25, **kwargs):
        self.t_perp = float(t_perp)
        self.t_par = float(t_par)
        super().__init__(t1=0.0, t2=t_par, tz=tz, tz_ab=tz_ab, t_am=t_am, **kwargs)

    def _build_k_grid(self):
        kxy = 2.0 * np.pi * np.arange(self.Lxy) / self.Lxy
        kz = 2.0 * np.pi * np.arange(self.Lz) / self.Lz
        KX, KY, KZ = np.meshgrid(kxy, kxy, kz, indexing="ij")
        self.KX, self.KY, self.KZ = KX, KY, KZ

        self.eps0 = -2.0 * self.t_par * (np.cos(KX) + np.cos(KY)) - 2.0 * self.tz * np.cos(KZ)
        self.t_AB = -self.t_perp - 2.0 * self.tz_ab * np.cos(KZ) + 0.0j
        self.d_z = 2.0 * self.t_am * (np.cos(KX) - np.cos(KY))

        H0 = np.zeros((self.Lxy, self.Lxy, self.Lz, 2, 2), dtype=np.complex128)
        H0[..., 0, 0] = self.eps0 + self.d_z
        H0[..., 1, 1] = self.eps0 - self.d_z
        H0[..., 0, 1] = self.t_AB
        H0[..., 1, 0] = np.conj(self.t_AB)
        self.H0 = H0

        E_split = np.sqrt(np.abs(self.t_AB) ** 2 + self.d_z ** 2)
        self.E_plus = self.eps0 + E_split
        self.E_minus = self.eps0 - E_split
        self.P_SL_k = np.abs(self.d_z) / np.maximum(E_split, 1e-12)

        self.neg_xy = (-np.arange(self.Lxy)) % self.Lxy
        self.neg_z = (-np.arange(self.Lz)) % self.Lz
