"""
MR-ALDF-IV (v1.1.0) Pillar 6 Altermagnetic & Bilayer-Dimer Benchmark Runner
(run_altermagnet_benchmarks.py)

Reproduces the core Pillar 6 validation checks reported in Section 7.8 of
MR_ALDF_4_v1.1.0.pdf using mr_aldf_altermagnet.py and mr_aldf_dlr.py:
  1. Model A (checkerboard q=0 altermagnet) SLP anisotropy check
  2. Model B (low-P_SL vertical bilayer-dimer + optical phonon) T-descent & Tc
  3. Full Dual-Boson V_AB charge-ladder & CDW stability audit (8x8x4)
  4. Altermagnetic anisotropy t_am control check

Run locally with:
  python run_altermagnet_benchmarks.py --mode quick
  python run_altermagnet_benchmarks.py --mode full
"""

import argparse
import json
import time
from mr_aldf_altermagnet import MRALDFAltermagnetSolver, BilayerDimerAltermagnetSolver


def run_quick():
    t0 = time.time()
    out = {}

    print("=== [1/3] Model A (Checkerboard q=0 Altermagnet, U=5.5, T=0.12, 8x8x4) ===")
    sA = MRALDFAltermagnetSolver(
        U=5.5, T=0.12, delta=0.08, t1=1.0, t2=0.15, tz=0.0, tz_ab=0.55,
        t_am=0.12, Lxy=8, Lz=4, g_ph=0.0, V_AB=0.0
    )
    stA = sA.run(max_outer=35, tol=2e-4)
    pA = sA.compute_pairing_eigenvalues(k_eigs=2, tol=1e-3)
    out["model_A_baseline"] = {
        "Z_fs_avg": stA["Z_fs_avg"],
        "P_SL_fs": stA["P_SL_fs"],
        "chi_AM_0": stA["dual"]["chi_AM_0"],
        "C0": stA["C0"],
        "converged": stA["converged"],
        **pA,
    }
    print(
        f"  Z_FS={stA['Z_fs_avg']:.3f}, P_SL={stA['P_SL_fs']:.3f}, "
        f"chi_AM={stA['dual']['chi_AM_0']:.2f}, lam_S1={pA['lam_singlet_1']:+.4f}"
    )

    print("=== [2/3] Model B1 (Bilayer-Dimer + Phonon + Dual-Boson V_AB=0.8, T=0.056, 8x8x4) ===")
    sB = BilayerDimerAltermagnetSolver(
        t_perp=1.5, t_par=0.75, tz=0.20, tz_ab=0.20, t_am=0.25,
        U=7.2, T=0.056, delta=0.10, g_ph=0.85, w_ph=0.35, V_AB=0.80,
        Lxy=8, Lz=4, full_dual_boson_VAB=True
    )
    stB = sB.run(max_outer=40, tol=2e-4, mix=0.40)
    pB = sB.compute_pairing_eigenvalues(k_eigs=2, tol=1e-3)
    dB = stB["dual"]
    out["model_B1_dual_boson_VAB08"] = {
        "Z_fs_avg": stB["Z_fs_avg"],
        "P_SL_fs": stB["P_SL_fs"],
        "chi_s_max": dB["chi_s_max"],
        "chi_cdw_max": dB["chi_cdw_max"],
        "eig_cdw_min": dB["eig_cdw_min"],
        "C0": stB["C0"],
        "converged": stB["converged"],
        **pB,
    }
    print(
        f"  Z_FS={stB['Z_fs_avg']:.3f}, P_SL={stB['P_SL_fs']:.3f}, "
        f"D_CDW={dB['eig_cdw_min']:.3f}, chi_CDW={dB['chi_cdw_max']:.2f}, "
        f"lam_S1={pB['lam_singlet_1']:+.4f} (inter={100*pB['inter_sublattice_frac']:.1f}%)"
    )

    print("=== [3/3] Model B Control (t_am=0.00 Pure Bilayer Dimer, V_AB=0.40, T=0.056, 8x8x4) ===")
    sC = BilayerDimerAltermagnetSolver(
        t_perp=1.5, t_par=0.75, tz=0.20, tz_ab=0.20, t_am=0.00,
        U=7.2, T=0.056, delta=0.10, g_ph=0.85, w_ph=0.35, V_AB=0.40,
        Lxy=8, Lz=4, full_dual_boson_VAB=True
    )
    stC = sC.run(max_outer=40, tol=2e-4, mix=0.40)
    pC = sC.compute_pairing_eigenvalues(k_eigs=2, tol=1e-3)
    out["model_B_control_tam0"] = {
        "Z_fs_avg": stC["Z_fs_avg"],
        "P_SL_fs": stC["P_SL_fs"],
        "C0": stC["C0"],
        "converged": stC["converged"],
        **pC,
    }
    print(
        f"  Z_FS={stC['Z_fs_avg']:.3f}, P_SL={stC['P_SL_fs']:.3f}, "
        f"lam_S1={pC['lam_singlet_1']:+.4f} (inter={100*pC['inter_sublattice_frac']:.1f}%)"
    )

    with open("altermagnet_quick_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Completed quick Pillar 6 check in {time.time() - t0:.1f}s -> altermagnet_quick_check.json")


def run_full():
    t0 = time.time()
    out = {"T_descent_B1": [], "V_AB_audit_B1": []}

    print("=== [1/2] Model B1 Temperature Descent (T = 0.12 -> 0.045, 8x8x4) ===")
    for T in [0.12, 0.08, 0.06, 0.045]:
        s = BilayerDimerAltermagnetSolver(
            t_perp=1.5, t_par=0.75, tz=0.20, tz_ab=0.20, t_am=0.25,
            U=7.2, T=T, delta=0.10, g_ph=0.85, w_ph=0.35, V_AB=0.40,
            Lxy=8, Lz=4, full_dual_boson_VAB=True
        )
        st = s.run(max_outer=40, tol=2e-4, mix=0.40)
        p = s.compute_pairing_eigenvalues(k_eigs=2, tol=1e-3)
        rec = {
            "T": T, "Z_fs_avg": st["Z_fs_avg"], "P_SL_fs": st["P_SL_fs"],
            "chi_s_max": st["dual"]["chi_s_max"], "eig_cdw_min": st["dual"]["eig_cdw_min"],
            "C0": st["C0"], "converged": st["converged"], **p
        }
        out["T_descent_B1"].append(rec)
        print(f"  T={T:.3f} | Z_FS={rec['Z_fs_avg']:.3f} | D_CDW={rec['eig_cdw_min']:.3f} | lam_S1={rec['lam_singlet_1']:+.4f}")

    print("=== [2/2] Full Dual-Boson V_AB Sweep at T = 0.056 (8x8x4) ===")
    for vab in [0.0, 0.4, 0.8, 1.2, 1.6]:
        s = BilayerDimerAltermagnetSolver(
            t_perp=1.5, t_par=0.75, tz=0.20, tz_ab=0.20, t_am=0.25,
            U=7.2, T=0.056, delta=0.10, g_ph=0.85, w_ph=0.35, V_AB=vab,
            Lxy=8, Lz=4, full_dual_boson_VAB=True
        )
        st = s.run(max_outer=40, tol=2e-4, mix=0.40)
        p = s.compute_pairing_eigenvalues(k_eigs=2, tol=1e-3)
        rec = {
            "V_AB": vab, "V_over_U": round(vab / 7.2, 3),
            "Z_fs_avg": st["Z_fs_avg"], "chi_cdw_max": st["dual"]["chi_cdw_max"],
            "eig_cdw_min": st["dual"]["eig_cdw_min"], "C0": st["C0"],
            "converged": st["converged"], **p
        }
        out["V_AB_audit_B1"].append(rec)
        print(f"  V_AB={vab:.1f} | D_CDW={rec['eig_cdw_min']:.3f} | chi_CDW={rec['chi_cdw_max']:.2f} | lam_S1={rec['lam_singlet_1']:+.4f}")

    with open("altermagnet_full_sweep.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Completed full Pillar 6 sweep in {time.time() - t0:.1f}s -> altermagnet_full_sweep.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MR-ALDF-IV Pillar 6 Altermagnet Benchmark Runner")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = parser.parse_args()
    if args.mode == "quick":
        run_quick()
    else:
        run_full()
