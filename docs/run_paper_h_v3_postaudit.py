"""Post-audit additive v3 scoring fixing H-R11 non-CV degeneracy screen for Paper H under H-D2.

Preserves paper_h/, outputs/score_v1/, outputs/score_v2/, and figures_v2/ 100% untouched.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import pickle
import sys
import time

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Users/hungpham/2026/Repro/paper_H_safe_transfer_gate_2026-12-06")
sys.path.insert(0, str(ROOT))

from paper_h import PROBE_BUDGETS, PROBE_DRAWS, file_sha256, write_json
from paper_h.methods import predict_arm
from paper_h.score_paper_h import verify_lock
from docs.run_paper_h_v2_postaudit import (
    _cluster_bootstrap_v2,
    _validate_dipls_vs_reference,
    _write_deterministic_csv_gz,
)


def run_v3_postaudit() -> dict:
    t0 = time.time()
    task_dir = ROOT / "outputs/tasks_v1"
    fit_dir = ROOT / "outputs/fit_v1"
    v3_dir = ROOT / "outputs/score_v3"
    v3_dir.mkdir(parents=True, exist_ok=True)

    lock, manifest = verify_lock(task_dir, fit_dir)
    v1_lock_sha = file_sha256(fit_dir / "pre_scoring_lock.json")

    l0_arms = ["H00_BestSource_BCV", "H01_KeepSource_PLS_raw", "H02_KeepSource_SNV_PLS", "H03_Always_diPLS_U", "H04_OrthGate_diPLS_U"]
    l_prefixes = ["H05_PlainBias", "H06_PlainSBC", "H07_Spiking", "H08_EB_ShrinkBias", "H09_ValGuard", "H10_SURE_SafeGate"]

    cell_rows = []
    agg_rows = []
    diag_rows = []

    for sp in manifest["splits"]:
        sid = sp["split_id"]
        fam = sp["family_id"]
        fi = np.load(task_dir / sp["fit_input_rel"], allow_pickle=True)
        td = np.load(task_dir / sp["heldout_T_rel"], allow_pickle=True)
        ckpt = pickle.loads((fit_dir / f"{sid}.pkl").read_bytes())

        Y_B = fi["Y_B"].astype(np.float64)
        Y_Adapt = fi["Y_Adapt"].astype(np.float64)
        groups_B = [str(g) for g in fi["groups_B"]]
        n_uniq_src_groups = len(set(groups_B))
        src_cv_mode = "5fold_grouped" if (n_uniq_src_groups >= 5 and n_uniq_src_groups < len(groups_B)) else "5fold_sample_deterministic"

        X_T, Y_T = td["X_T"].astype(np.float64), td["Y_T"].astype(np.float64)
        t_names = [str(x) for x in td["target_names"]]

        for j, tname in enumerate(t_names):
            y_true = Y_T[:, j]
            tb = ckpt["tasks"][tname]
            tid = tb["task_id"]
            arms = tb["arms"]

            pred_bcv = predict_arm(X_T, arms["H00_BestSource_BCV"])
            rmse_bcv = float(np.sqrt(np.mean((pred_bcv - y_true) ** 2)))
            sd_t = float(np.std(y_true, ddof=1))
            sd_b = float(np.std(Y_B[:, j], ddof=1))
            sst_t = float(np.sum((y_true - y_true.mean()) ** 2))
            r2_t_uncal = float(1.0 - np.sum((pred_bcv - y_true) ** 2) / max(sst_t, 1e-12))

            if sd_t > 1e-12 and np.std(pred_bcv) > 1e-12:
                r_within = float(np.corrcoef(pred_bcv, y_true)[0, 1])
                corr_r2_within = r_within * r_within if r_within > 0 else 0.0
            else:
                r_within, corr_r2_within = 0.0, 0.0

            zero_frac_t = float(np.mean(np.abs(y_true) < 1e-9))
            # H-R11 fix: flag on zero-inflation, source-relative dispersion sd_T < 0.02*sd_B, or sub-resolution trace floor sd_T < 0.005 (NOT |mean_B|)
            is_degenerate = bool((sd_t < 0.02 * sd_b) or (sd_t < 0.005) or (zero_frac_t >= 0.40))
            is_skill_qualified = bool((not is_degenerate) and (corr_r2_within >= 0.25))
            is_strict_uncal_skill = bool((not is_degenerate) and (r2_t_uncal >= 0.25))

            diag_rows.append({
                "family_id": fam, "split_id": sid, "task_id": tid, "target": tname, "unit": tb["unit"],
                "source_cv_fold_mode": src_cv_mode,
                "n_unique_source_groups": n_uniq_src_groups,
                "sd_y_B": sd_b, "sd_y_T": sd_t, "zero_frac_y_T": zero_frac_t,
                "H00_uncalibrated_R2_T": r2_t_uncal,
                "H00_within_T_pearson_r": r_within,
                "H00_within_T_pos_corr_r2": corr_r2_within,
                "is_degenerate_target": is_degenerate,
                "is_primary_skill_qualified_r2_ge_025": is_skill_qualified,
                "is_strict_uncalibrated_R2_ge_025": is_strict_uncal_skill,
                "phi_perp": tb["orth_gate"]["phi_perp"],
                "phi_par": tb["orth_gate"]["phi_par"],
                "activate_dipls": tb["orth_gate"]["activate_dipls"],
            })

            ybar_B = float(np.mean(Y_B[:, j]))
            l0_preds = {"H_Null_Mean_L0": np.full_like(y_true, ybar_B)}
            for a0 in l0_arms:
                l0_preds[a0] = predict_arm(X_T, arms[a0])

            for mname, yp in l0_preds.items():
                rmse = float(np.sqrt(np.mean((yp - y_true) ** 2)))
                rel_pct = 100.0 * (rmse - rmse_bcv) / max(rmse_bcv, 1e-12)
                nrmse_sdT = float(rmse / max(sd_t, 1e-12))
                cell_rows.append({
                    "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                    "method_group": mname, "draw": 0, "budget_L": 0,
                    "rmsep": rmse, "nrmse_sdT": nrmse_sdT, "rel_rmsep_pct_vs_source": rel_pct,
                    "harm_gt_2pct": int(rel_pct > 2.0),
                })
                agg_rows.append({
                    "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                    "method_group": mname, "budget_L": 0,
                    "is_degenerate_target": is_degenerate,
                    "is_primary_skill_qualified": is_skill_qualified,
                    "is_strict_uncal_skill": is_strict_uncal_skill,
                    "rmsep_mean": rmse, "nrmse_sdT_mean": nrmse_sdT,
                    "rel_rmsep_pct_vs_source": rel_pct, "harm_gt_2pct_rate": float(rel_pct > 2.0),
                })

            for L in PROBE_BUDGETS:
                null_rmses, null_nrmses, null_rels, null_harms = [], [], [], []
                for dr in PROBE_DRAWS:
                    order_dr = fi[f"draw_{dr}_order"].astype(int)
                    ybar_L = float(np.mean(Y_Adapt[order_dr[:L], j]))
                    rmse_nl = float(np.sqrt(np.mean((ybar_L - y_true) ** 2)))
                    rel_nl = 100.0 * (rmse_nl - rmse_bcv) / max(rmse_bcv, 1e-12)
                    nrmse_nl = float(rmse_nl / max(sd_t, 1e-12))
                    null_rmses.append(rmse_nl); null_nrmses.append(nrmse_nl); null_rels.append(rel_nl); null_harms.append(float(rel_nl > 2.0))
                    cell_rows.append({
                        "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                        "method_group": f"H_Null_Mean_L{L}", "draw": dr, "budget_L": L,
                        "rmsep": rmse_nl, "nrmse_sdT": nrmse_nl, "rel_rmsep_pct_vs_source": rel_nl,
                        "harm_gt_2pct": int(rel_nl > 2.0),
                    })
                agg_rows.append({
                    "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                    "method_group": f"H_Null_Mean_L{L}", "budget_L": L,
                    "is_degenerate_target": is_degenerate,
                    "is_primary_skill_qualified": is_skill_qualified,
                    "is_strict_uncal_skill": is_strict_uncal_skill,
                    "rmsep_mean": float(np.mean(null_rmses)), "nrmse_sdT_mean": float(np.mean(null_nrmses)),
                    "rel_rmsep_pct_vs_source": float(np.mean(null_rels)), "harm_gt_2pct_rate": float(np.mean(null_harms)),
                })

                for pref in l_prefixes:
                    rmses, nrmses, rels, harms = [], [], [], []
                    for dr in PROBE_DRAWS:
                        yp = predict_arm(X_T, arms[f"{pref}_d{dr}_L{L}"])
                        rmse = float(np.sqrt(np.mean((yp - y_true) ** 2)))
                        rel_pct = 100.0 * (rmse - rmse_bcv) / max(rmse_bcv, 1e-12)
                        nrmse = float(rmse / max(sd_t, 1e-12))
                        rmses.append(rmse); nrmses.append(nrmse); rels.append(rel_pct); harms.append(float(rel_pct > 2.0))
                        cell_rows.append({
                            "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                            "method_group": f"{pref}_L{L}", "draw": dr, "budget_L": L,
                            "rmsep": rmse, "nrmse_sdT": nrmse, "rel_rmsep_pct_vs_source": rel_pct,
                            "harm_gt_2pct": int(rel_pct > 2.0),
                        })
                    agg_rows.append({
                        "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                        "method_group": f"{pref}_L{L}", "budget_L": L,
                        "is_degenerate_target": is_degenerate,
                        "is_primary_skill_qualified": is_skill_qualified,
                        "is_strict_uncal_skill": is_strict_uncal_skill,
                        "rmsep_mean": float(np.mean(rmses)), "nrmse_sdT_mean": float(np.mean(nrmses)),
                        "rel_rmsep_pct_vs_source": float(np.mean(rels)), "harm_gt_2pct_rate": float(np.mean(harms)),
                    })

    cell_df = pd.DataFrame(cell_rows)
    agg_df = pd.DataFrame(agg_rows)
    diag_df = pd.DataFrame(diag_rows)

    cell_gz_sha = _write_deterministic_csv_gz(cell_df, v3_dir / "cell_metrics_v3.csv.gz")
    agg_df.to_csv(v3_dir / "task_summary_metrics_v3.csv", index=False)
    diag_df.to_csv(v3_dir / "task_diagnostics_and_skill_flags_v3.csv", index=False)

    strata = {
        "S1_Primary_SkillQualified_r2ge025": agg_df[agg_df["is_primary_skill_qualified"]],
        "S2_Strict_Uncalibrated_R2ge025": agg_df[agg_df["is_strict_uncal_skill"]],
        "S3_InstrumentAndSoil_F1_F2_F6": agg_df[agg_df["family_id"].isin(["F1_Corn_Instrument", "F2_Tablet_Shootout", "F6_LUCAS_Soil"])],
        "S4_All_NonDegenerate": agg_df[~agg_df["is_degenerate_target"]],
        "S5_Full_106_Tasks_Raw": agg_df,
    }
    stratum_rows = []
    for sname, sdf in strata.items():
        n_tasks = int(sdf["task_id"].nunique())
        for mg, msub in sdf.groupby("method_group", sort=False):
            rels = msub["rel_rmsep_pct_vs_source"].to_numpy()
            stratum_rows.append({
                "stratum": sname, "n_tasks": n_tasks, "method_group": mg,
                "mean_rel_rmsep_pct": float(np.mean(rels)),
                "median_rel_rmsep_pct": float(np.median(rels)),
                "median_nrmse_sdT": float(msub["nrmse_sdT_mean"].median()),
                "harm_gt_2pct_rate_pct": float(100.0 * msub["harm_gt_2pct_rate"].mean()),
                "p95_rel_rmsep_pct": float(np.percentile(rels, 95)),
                "worst_rel_rmsep_pct": float(np.max(rels)),
            })
    pd.DataFrame(stratum_rows).to_csv(v3_dir / "stratum_gain_harm_summary_v3.csv", index=False)

    boot_prim = _cluster_bootstrap_v2(strata["S1_Primary_SkillQualified_r2ge025"], n_boot=5000, seed=20261207)
    boot_s4 = _cluster_bootstrap_v2(strata["S4_All_NonDegenerate"], n_boot=5000, seed=20261209)
    write_json(v3_dir / "bootstrap_contrasts_v3.json", {
        "primary_skill_qualified_r2ge025": boot_prim,
        "all_non_degenerate_S4": boot_s4,
    })

    dipls_val = _validate_dipls_vs_reference(task_dir, fit_dir, manifest)
    write_json(v3_dir / "dipls_reference_validation_v3.json", dipls_val)

    fig_dir = ROOT / "figures_v3"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

    prim_sub = strata["S1_Primary_SkillQualified_r2ge025"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), layout="constrained")
    series = [
        ("Null Mean y_bar_L", ["H_Null_Mean_L3", "H_Null_Mean_L5", "H_Null_Mean_L10"], "#666666", "X", ":"),
        ("PlainBias (H05)", ["H05_PlainBias_L3", "H05_PlainBias_L5", "H05_PlainBias_L10"], "#E69F00", "s", "--"),
        ("PlainSBC (H06)", ["H06_PlainSBC_L3", "H06_PlainSBC_L5", "H06_PlainSBC_L10"], "#D55E00", "^", ":"),
        ("EB-ShrinkBias (H08)", ["H08_EB_ShrinkBias_L3", "H08_EB_ShrinkBias_L5", "H08_EB_ShrinkBias_L10"], "#009E73", "D", "-"),
        ("SURE-SafeGate (H10)", ["H10_SURE_SafeGate_L3", "H10_SURE_SafeGate_L5", "H10_SURE_SafeGate_L10"], "#0072B2", "o", "-"),
        ("ValGuard (H09)", ["H09_ValGuard_L3", "H09_ValGuard_L5", "H09_ValGuard_L10"], "#CC79A7", "v", "-."),
        ("PLS Spiking (H07)", ["H07_Spiking_L3", "H07_Spiking_L5", "H07_Spiking_L10"], "#111111", "P", "-"),
    ]
    n_sq = int(prim_sub["task_id"].nunique())
    for lbl, mids, col, mk, ls in series:
        ms = [float(prim_sub[prim_sub["method_group"] == m]["rel_rmsep_pct_vs_source"].mean()) for m in mids]
        hs = [float(prim_sub[prim_sub["method_group"] == m]["harm_gt_2pct_rate"].mean() * 100.0) for m in mids]
        ax1.plot([3, 5, 10], ms, color=col, marker=mk, linestyle=ls, linewidth=1.35, markersize=4.8, label=lbl)
        ax2.plot([3, 5, 10], hs, color=col, marker=mk, linestyle=ls, linewidth=1.35, markersize=4.8, label=lbl)
    ax1.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax1.set_xticks([3, 5, 10])
    ax1.set_xlabel("Target probe budget L (3 draws/task)")
    ax1.set_ylabel("Mean rel. RMSEP vs H00 (%)")
    ax1.set_title(f"(a) Skill-qualified tasks (n = {n_sq}, r^2 >= 0.25)")
    ax2.set_xticks([3, 5, 10])
    ax2.set_xlabel("Target probe budget L (3 draws/task)")
    ax2.set_ylabel("Material harm > +2% rate (%)")
    ax2.set_title(f"(b) Harm rate incl. Null Mean (n = {n_sq})")
    ax2.legend(loc="best", fontsize=6.0, frameon=True)
    fig.savefig(fig_dir / "fig1_v3_skill_qualified_trajectories.png", dpi=300)
    fig.savefig(fig_dir / "fig1_v3_skill_qualified_trajectories.pdf", dpi=300)
    plt.close(fig)

    receipt = {
        "stage": "score_v3_postaudit_H_R11",
        "elapsed_sec": round(time.time() - t0, 3),
        "verified_v1_pre_scoring_lock_sha256": v1_lock_sha,
        "deterministic_mtime0_cell_gz_sha256": cell_gz_sha,
        "n_total_tasks": int(diag_df["task_id"].nunique()),
        "n_degenerate_targets": int(diag_df["is_degenerate_target"].sum()),
        "n_primary_skill_qualified_r2ge025": int(diag_df["is_primary_skill_qualified_r2_ge_025"].sum()),
        "n_strict_uncalibrated_R2ge025": int(diag_df["is_strict_uncalibrated_R2_ge_025"].sum()),
        "s1_family_counts": diag_df[diag_df["is_primary_skill_qualified_r2_ge_025"]].groupby("family_id").size().to_dict(),
        "s2_family_counts": diag_df[diag_df["is_strict_uncalibrated_R2_ge_025"]].groupby("family_id").size().to_dict(),
        "s4_family_counts": diag_df[~diag_df["is_degenerate_target"]].groupby("family_id").size().to_dict(),
        "script_sha256": file_sha256(Path(__file__)),
        "outputs": {p.name: file_sha256(p) for p in sorted(v3_dir.glob("*"))},
        "figures_v3": {p.name: file_sha256(p) for p in sorted(fig_dir.glob("*"))},
    }
    write_json(v3_dir / "scoring_v3_receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    r = run_v3_postaudit()
    print(json.dumps(r, indent=2))
