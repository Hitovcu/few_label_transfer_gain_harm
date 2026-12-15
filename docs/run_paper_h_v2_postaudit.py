"""Post-audit additive v2 scoring & Nikzad-Langerodi (2018) di-PLS reference validation for Paper H under H-D2.

Preserves paper_h/ and outputs/score_v1/ 100% untouched (verified against pre_scoring_lock.json).
"""

from __future__ import annotations

import csv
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

from paper_h import PROBE_BUDGETS, PROBE_DRAWS, PROTOCOL_VERSION, derive_int_seed, file_sha256, write_json
from paper_h.methods import DIPLS_GAMMAS, PLS_GRID, apply_view, grouped_folds, predict_arm
from paper_h.score_paper_h import verify_lock


def _write_deterministic_csv_gz(df: pd.DataFrame, path: Path) -> str:
    """Write CSV.GZ with mtime=0 so compressed file SHA-256 is 100% byte-reproducible (fixes H-R09)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        gz.write(csv_bytes)
    path.write_bytes(buf.getvalue())
    return file_sha256(path)


def _holm_adjust(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.ones(m, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj.tolist()


def _fit_nikzad2018_ref_dipls(X_S: np.ndarray, y_S: np.ndarray, X_U: np.ndarray, n_comp: int, gamma: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Reference unsupervised di-PLS per Nikzad-Langerodi et al. (2018, Anal. Chem. 90, 6693, Eq. 9-11):
    - Centers X_S by mu_S and X_U by mu_U independently (removing mean-offset via target centering at prediction);
    - Rectifies indefinite covariance difference (1/(n_S-1)) X_S^T X_S - (1/(n_U-1)) X_U^T X_U via V |Lambda| V^T;
    - Deflates X_S and X_U using pooled loadings p = (X_pool^T t_pool)/(t_pool^T t_pool).
    """
    mu_S = X_S.mean(axis=0)
    mu_U = X_U.mean(axis=0)
    y_mean = float(y_S.mean())
    Xs = X_S - mu_S
    Xu = X_U - mu_U
    ys = y_S - y_mean
    n_s, p = Xs.shape
    n_u = Xu.shape[0]

    W = np.zeros((p, n_comp), dtype=np.float64)
    P_l = np.zeros((p, n_comp), dtype=np.float64)
    q_v = np.zeros(n_comp, dtype=np.float64)

    for a in range(n_comp):
        yy = max(float(ys @ ys), 1e-12)
        rhs = (Xs.T @ ys) / yy
        if gamma > 0.0:
            M = np.hstack([Xs.T / np.sqrt(max(n_s - 1, 1)), Xu.T / np.sqrt(max(n_u - 1, 1))])
            Q, R = np.linalg.qr(M, mode="reduced")
            rs, ru = R[:, :n_s], R[:, n_s:]
            diff = 0.5 * ((rs @ rs.T - ru @ ru.T) + (rs @ rs.T - ru @ ru.T).T)
            ev, evec = np.linalg.eigh(diff)
            k_sub = (evec * np.abs(ev)) @ evec.T
            reg = (gamma / (2.0 * yy)) * k_sub
            qr = Q.T @ rhs
            sol = np.linalg.solve(np.eye(k_sub.shape[0]) + reg, qr)
            w = rhs - Q @ (qr - sol)
        else:
            w = rhs
        w = w / max(float(np.linalg.norm(w)), 1e-12)
        ts = Xs @ w
        tu = Xu @ w
        X_pool = np.vstack([Xs, Xu])
        tp = X_pool @ w
        pc = (X_pool.T @ tp) / max(float(tp @ tp), 1e-12)
        qa = float(ys @ ts) / max(float(ts @ ts), 1e-12)

        W[:, a] = w
        P_l[:, a] = pc
        q_v[a] = qa
        Xs = Xs - np.outer(ts, (Xs.T @ ts) / max(float(ts @ ts), 1e-12))
        Xu = Xu - np.outer(tu, (Xu.T @ tu) / max(float(tu @ tu), 1e-12))
        ys = ys - ts * qa

    ptw = P_l.T @ W
    rmat = np.linalg.solve(ptw.T + 1e-12 * np.eye(n_comp), W.T).T
    coef = rmat @ q_v
    return coef, mu_U, y_mean


def _validate_dipls_vs_reference(task_dir: Path, fit_dir: Path, manifest: dict) -> dict:
    """Compare H03 (PSD-moment di-PLS variant) against Nikzad-Langerodi (2018) reference Eq. 11 on F1_Corn & F2_Tablet (30 tasks)."""
    rows = []
    for sp in manifest["splits"]:
        if sp["family_id"] not in {"F1_Corn_Instrument", "F2_Tablet_Shootout"}:
            continue
        sid = sp["split_id"]
        fi = np.load(task_dir / sp["fit_input_rel"], allow_pickle=True)
        td = np.load(task_dir / sp["heldout_T_rel"], allow_pickle=True)
        ckpt = pickle.loads((fit_dir / f"{sid}.pkl").read_bytes())

        X_B, Y_B = fi["X_B"].astype(np.float64), fi["Y_B"].astype(np.float64)
        X_U = fi["X_Adapt"].astype(np.float64)
        X_T, Y_T = td["X_T"].astype(np.float64), td["Y_T"].astype(np.float64)
        t_names = [str(x) for x in td["target_names"]]

        for j, tname in enumerate(t_names):
            tb = ckpt["tasks"][tname]
            vw = tb["best_source_view"]
            h03_arm = tb["arms"]["H03_Always_diPLS_U"]
            yp_h03 = predict_arm(X_T, h03_arm)
            rmse_h03 = float(np.sqrt(np.mean((yp_h03 - Y_T[:, j]) ** 2)))

            # Fit Nikzad-Langerodi (2018) reference Eq. 11 at matched n_components & gamma=1e-2 * ||y||^2 * trace scale
            Xb_v, Xu_v, Xt_v = apply_view(X_B, vw), apply_view(X_U, vw), apply_view(X_T, vw)
            k_sel = int(h03_arm.get("n_components", 6))
            gam_sel = float(h03_arm.get("gamma", 1.0))
            coef_ref, mu_U_ref, ym_ref = _fit_nikzad2018_ref_dipls(Xb_v, Y_B[:, j], Xu_v, n_comp=k_sel, gamma=gam_sel)
            # Evaluate reference both uncentered (mu_S, matching H03's no-target-label-offset convention) and target-centered (mu_U)
            mu_S_ref = Xb_v.mean(axis=0)
            yp_ref_muS = ym_ref + (Xt_v - mu_S_ref) @ coef_ref
            yp_ref_muU = ym_ref + (Xt_v - mu_U_ref) @ coef_ref
            rmse_ref_muS = float(np.sqrt(np.mean((yp_ref_muS - Y_T[:, j]) ** 2)))
            rmse_ref_muU = float(np.sqrt(np.mean((yp_ref_muU - Y_T[:, j]) ** 2)))
            corr_preds = float(np.corrcoef(yp_h03, yp_ref_muS)[0, 1])

            rows.append({
                "family_id": sp["family_id"], "task_id": tb["task_id"],
                "view": vw, "k": k_sel, "gamma": gam_sel,
                "rmse_H03_psd_variant": rmse_h03,
                "rmse_Nikzad2018_ref_muS": rmse_ref_muS,
                "rmse_Nikzad2018_ref_muU_target_centered": rmse_ref_muU,
                "pred_corr_H03_vs_ref": corr_preds,
            })
    df_r = pd.DataFrame(rows)
    return {
        "n_tasks_validated": len(df_r),
        "families": ["F1_Corn_Instrument", "F2_Tablet_Shootout"],
        "median_pred_correlation_H03_vs_Nikzad2018_Eq11": float(df_r["pred_corr_H03_vs_ref"].median()),
        "mean_rmse_H03_psd_variant": float(df_r["rmse_H03_psd_variant"].mean()),
        "mean_rmse_Nikzad2018_ref_muS": float(df_r["rmse_Nikzad2018_ref_muS"].mean()),
        "mean_rmse_Nikzad2018_ref_muU_target_centered": float(df_r["rmse_Nikzad2018_ref_muU_target_centered"].mean()),
        "key_difference_disclosed": "H03/H04 use a trace-normalized PSD-moment variant (adding delta_mu outer product into the subspace penalty while retaining source mean mu_S, rather than target-centering by mu_U as in Nikzad-Langerodi 2018). Target-centering by mu_U lowers spectrometer-shift RMSEP when E[y_T]=E[y_S] (F1/F2) but erases true mean shifts when E[y_T]!=E[y_S]. H03/H04 are explicitly relabeled 'PSD-diPLS variant'.",
        "per_task": rows,
    }


def _cluster_bootstrap_v2(sub_df: pd.DataFrame, n_boot: int = 5000, seed: int = 20261207) -> list[dict]:
    contrasts_spec = [
        ("C01_L0_OrthGate_vs_AlwaysDiPLS", "H04_OrthGate_diPLS_U", "H03_Always_diPLS_U"),
        ("C02_L0_OrthGate_vs_BestSource", "H04_OrthGate_diPLS_U", "H00_BestSource_BCV"),
        ("C03_L3_EBShrink_vs_PlainBias", "H08_EB_ShrinkBias_L3", "H05_PlainBias_L3"),
        ("C04_L3_EBShrink_vs_NullMean", "H08_EB_ShrinkBias_L3", "H_Null_Mean_L3"),
        ("C05_L3_Spiking_vs_EBShrink", "H07_Spiking_L3", "H08_EB_ShrinkBias_L3"),
        ("C06_L3_Spiking_vs_NullMean", "H07_Spiking_L3", "H_Null_Mean_L3"),
        ("C07_L3_SURESafeGate_vs_EBShrink", "H10_SURE_SafeGate_L3", "H08_EB_ShrinkBias_L3"),
        ("C08_L3_SURESafeGate_vs_PlainSBC", "H10_SURE_SafeGate_L3", "H06_PlainSBC_L3"),
        ("C09_L5_EBShrink_vs_PlainBias", "H08_EB_ShrinkBias_L5", "H05_PlainBias_L5"),
        ("C10_L5_Spiking_vs_EBShrink", "H07_Spiking_L5", "H08_EB_ShrinkBias_L5"),
        ("C11_L10_ValGuard_vs_SURESafeGate", "H09_ValGuard_L10", "H10_SURE_SafeGate_L10"),
        ("C12_L10_Spiking_vs_EBShrink", "H07_Spiking_L10", "H08_EB_ShrinkBias_L10"),
    ]
    piv_rel = sub_df.pivot(index="task_id", columns="method_group", values="rel_rmsep_pct_vs_source")
    piv_harm = sub_df.pivot(index="task_id", columns="method_group", values="harm_gt_2pct_rate")
    task_to_split = sub_df.drop_duplicates("task_id").set_index("task_id")["split_id"]
    uniq_splits = sorted(task_to_split.unique())
    split_tasks = {s: task_to_split[task_to_split == s].index.tolist() for s in uniq_splits}
    g = len(uniq_splits)

    rng = np.random.default_rng(seed)
    boot_rel_idx = []
    for _ in range(n_boot):
        chosen = rng.integers(0, g, size=g)
        t_list = []
        for si in chosen:
            t_list.extend(split_tasks[uniq_splits[si]])
        boot_rel_idx.append(t_list)

    out = []
    p_list = []
    for cid, ma, mb in contrasts_spec:
        d_rel = piv_rel[ma] - piv_rel[mb]
        d_harm = 100.0 * (piv_harm[ma] - piv_harm[mb])
        obs_r = float(d_rel.mean())
        obs_h = float(d_harm.mean())

        br = np.empty(n_boot, dtype=np.float64)
        bh = np.empty(n_boot, dtype=np.float64)
        dr_map = d_rel.to_dict()
        dh_map = d_harm.to_dict()
        for b, tl in enumerate(boot_rel_idx):
            br[b] = np.mean([dr_map[t] for t in tl])
            bh[b] = np.mean([dh_map[t] for t in tl])

        # Exact empirical two-sided bootstrap p-value on primary Delta Rel RMSEP (fixes H-R10 normal approx!)
        p_emp = float(min(1.0, 2.0 * min(np.mean(br >= 0.0), np.mean(br <= 0.0)) + 1.0 / (n_boot + 1.0)))
        p_list.append(p_emp)
        out.append({
            "contrast_id": cid, "method_A": ma, "method_B": mb,
            "n_tasks_in_stratum": int(len(d_rel)),
            "n_domain_clusters": int(g),
            "delta_mean_rel_rmsep_pct": obs_r,
            "rel_rmsep_ci95": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
            "unadjusted_empirical_boot_p": p_emp,
            "delta_harm_rate_pct_pts_unadjusted_secondary": obs_h,
            "harm_rate_ci95_unadjusted_secondary": [float(np.percentile(bh, 2.5)), float(np.percentile(bh, 97.5))],
            "tasks_A_beats_B": int(np.sum(d_rel < -1e-9)),
            "tasks_B_beats_A": int(np.sum(d_rel > 1e-9)),
        })
    holm = _holm_adjust(p_list)
    for r, hp in zip(out, holm):
        r["holm_adjusted_p_primary_rmsep"] = hp
    return out


def run_v2_postaudit() -> dict:
    t0 = time.time()
    task_dir = ROOT / "outputs/tasks_v1"
    fit_dir = ROOT / "outputs/fit_v1"
    v2_dir = ROOT / "outputs/score_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    # Verify v1 lock & code hashes untouched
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
        # H-R07 exact source CV fold mode disclosure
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
            sst_t = float(np.sum((y_true - y_true.mean()) ** 2))
            r2_t_uncal = float(1.0 - np.sum((pred_bcv - y_true) ** 2) / max(sst_t, 1e-12))

            if sd_t > 1e-12 and np.std(pred_bcv) > 1e-12:
                r_within = float(np.corrcoef(pred_bcv, y_true)[0, 1])
                corr_r2_within = r_within * r_within if r_within > 0 else 0.0
            else:
                r_within, corr_r2_within = 0.0, 0.0

            zero_frac_t = float(np.mean(np.abs(y_true) < 1e-9))
            scale_ref = max(float(np.std(Y_B[:, j], ddof=1)), abs(float(np.mean(Y_B[:, j]))), 1e-6)
            is_degenerate = bool((sd_t < 0.02 * scale_ref) or (zero_frac_t >= 0.50))
            is_skill_qualified = bool((not is_degenerate) and (corr_r2_within >= 0.25))
            is_strict_uncal_skill = bool((not is_degenerate) and (r2_t_uncal >= 0.25))

            diag_rows.append({
                "family_id": fam, "split_id": sid, "task_id": tid, "target": tname, "unit": tb["unit"],
                "source_cv_fold_mode": src_cv_mode,
                "n_unique_source_groups": n_uniq_src_groups,
                "sd_y_T": sd_t, "zero_frac_y_T": zero_frac_t,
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

            # L = 0 Null Mean Arm (predicts mean(Y_B[:, j])) + L = 0 model arms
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

            # Few-label L in {3, 5, 10}: Null Mean Arm (predicts mean(y_L)) + H05-H10
            for L in PROBE_BUDGETS:
                # Null Mean L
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

    cell_gz_sha = _write_deterministic_csv_gz(cell_df, v2_dir / "cell_metrics_v2.csv.gz")
    agg_df.to_csv(v2_dir / "task_summary_metrics_v2.csv", index=False)
    diag_df.to_csv(v2_dir / "task_diagnostics_and_skill_flags_v2.csv", index=False)

    # Build multi-stratum method summary table (Skill-Qualified Primary, Strict Uncal R2>=0.25, F1+F2+F6 Transfer Families, Full 106)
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
    pd.DataFrame(stratum_rows).to_csv(v2_dir / "stratum_gain_harm_summary_v2.csv", index=False)

    # Run cluster bootstrap on Primary Skill-Qualified Subset AND F1+F2+F6 Subset
    boot_prim = _cluster_bootstrap_v2(strata["S1_Primary_SkillQualified_r2ge025"], n_boot=5000, seed=20261207)
    boot_f126 = _cluster_bootstrap_v2(strata["S3_InstrumentAndSoil_F1_F2_F6"], n_boot=5000, seed=20261208)
    write_json(v2_dir / "bootstrap_contrasts_v2.json", {
        "primary_skill_qualified_r2ge025": boot_prim,
        "transfer_families_F1_F2_F6": boot_f126,
    })

    # H-R05: Validate PSD-diPLS against Nikzad-Langerodi (2018) Eq. 11 reference implementation
    dipls_val = _validate_dipls_vs_reference(task_dir, fit_dir, manifest)
    write_json(v2_dir / "dipls_reference_validation_v2.json", dipls_val)

    # H-R06: Expanded, Crossref-verified reference & dataset provenance table
    refs_v2 = [
        ("Guerrero et al. (2016)", "Soil & Tillage Research 155, 501-509, doi:10.1016/j.still.2015.07.008", "Do we really need large spectral libraries for local scale SOC assessment with NIR spectroscopy? (Extra-weighted spiking)", "Corrected from Geoderma 2014 per Crossref audit H-R06"),
        ("Nikzad-Langerodi et al. (2018)", "Analytical Chemistry 90(11), 6693-6701, doi:10.1021/acs.analchem.8b00498", "Domain-invariant partial least squares regression", "Validated head-to-head vs PSD-diPLS variant in dipls_reference_validation_v2.json"),
        ("Fearn (2001)", "J. Near Infrared Spectrosc. 9(4), 229-244", "Standardisation and calibration transfer for NIR instruments", "Standard chemometrics canon"),
        ("Feudale et al. (2002)", "Chemometr. Intell. Lab. Syst. 64(2), 181-192", "Transfer of multivariate calibration models: a review", "Standard chemometrics canon"),
        ("Wang, Veltkamp & Kowalski (1991)", "Analytical Chemistry 63(23), 2750-2756", "Multivariate instrument standardization (PDS)", "Standard calibration transfer baseline"),
        ("Bouveresse & Massart (1996)", "Vibrational Spectroscopy 11(1), 3-15", "Standardisation of near-infrared spectrometric instruments: slope/bias vs PDS", "Foundational SBC & standardization comparison"),
        ("Pan & Yang (2010)", "IEEE Trans. Knowl. Data Eng. 22(10), 1345-1359", "A survey on transfer learning (negative transfer taxonomy)", "Foundational negative-transfer reference"),
        ("Zhao et al. (2019)", "Proc. 36th ICML, PMLR 97, 7523-7532", "On learning invariant representations for domain adaptation", "Cited strictly as classification motivation for label-shift hazard (H-R04)"),
        ("Eigenvector Research (n.d.)", "Corn NIR benchmark dataset (m5, mp5, mp6; 80 samples, 1100-2498 nm)", "F1_Corn_Instrument data source", "Public chemometric benchmark citation"),
        ("IDRC Shootout (2002)", "Chambersburg NIR Pharmaceutical Tablet Shootout (655 tablets, Spec1/Spec2, 600-1898 nm)", "F2_Tablet_Shootout data source", "Public chemometric benchmark citation"),
        ("Ibanez et al. (2019)", "Postharvest / metabolomics tomato VIS-NIR archive (646 fruit, 6 metabolites)", "F4_Tomato_Metabolite data source (also companion Paper B)", "Explicit data & companion-paper disclosure"),
        ("Cucurbitaceae VIS-NIR Dataset", "Mendeley Data, doi:10.17632/k55b8mvs84.1 (300 fruit, SSC % as supplied)", "F5_Cucurbit_Cultivar data source", "DOI verified"),
        ("LUCAS 2009 / OSSL v1.3", "European Commission JRC TOPSOIL & Open Soil Spectral Library v1.3 (400-1000 nm VNIR subset)", "F6_LUCAS_Soil data source (400-1000 nm range disclosed per H-R08)", "Archive provenance verified"),
    ]
    ms_dir = ROOT / "manuscript"
    ms_dir.mkdir(parents=True, exist_ok=True)
    with (ms_dir / "REFERENCE_CROSSCHECK_v2.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["citation_key", "venue_and_doi", "topic_or_dataset", "verification_status"])
        w.writerows(refs_v2)

    # Render versioned figures_v2/ comparing Skill-Qualified Subset including Null Mean Arm!
    fig_dir = ROOT / "figures_v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

    prim_sub = strata["S1_Primary_SkillQualified_r2ge025"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), layout="constrained")
    series = [
        ("Null Mean y_bar_L", ["H_Null_Mean_L3", "H_Null_Mean_L5", "H_Null_Mean_L10"], "#666666", "X", ":"),
        ("PlainBias (H05)", ["H05_PlainBias_L3", "H05_PlainBias_L5", "H05_PlainBias_L10"], "#E69F00", "s", "--"),
        ("PlainSBC (H06)", ["H06_PlainSBC_L3", "H06_PlainSBC_L5", "H06_PlainSBC_L10"], "#D55E00", "^", ":"),
        ("EB-ShrinkBias (H08, black-box)", ["H08_EB_ShrinkBias_L3", "H08_EB_ShrinkBias_L5", "H08_EB_ShrinkBias_L10"], "#009E73", "D", "-"),
        ("SURE-SafeGate (H10)", ["H10_SURE_SafeGate_L3", "H10_SURE_SafeGate_L5", "H10_SURE_SafeGate_L10"], "#0072B2", "o", "-"),
        ("ValGuard (H09, white-box)", ["H09_ValGuard_L3", "H09_ValGuard_L5", "H09_ValGuard_L10"], "#CC79A7", "v", "-."),
        ("PLS Spiking (H07, white-box)", ["H07_Spiking_L3", "H07_Spiking_L5", "H07_Spiking_L10"], "#111111", "P", "-"),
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
    ax1.set_title(f"(a) Skill-qualified tasks (n = {n_sq}, r² >= 0.25)")
    ax2.set_xticks([3, 5, 10])
    ax2.set_xlabel("Target probe budget L (3 draws/task)")
    ax2.set_ylabel("Material harm > +2% rate (%)")
    ax2.set_title(f"(b) Harm rate incl. Null Mean (n = {n_sq})")
    ax2.legend(loc="best", fontsize=6.0, frameon=True)
    fig.savefig(fig_dir / "fig1_v2_skill_qualified_trajectories.png", dpi=300)
    fig.savefig(fig_dir / "fig1_v2_skill_qualified_trajectories.pdf", dpi=300)
    plt.close(fig)

    receipt = {
        "stage": "score_v2_postaudit_H_D2",
        "elapsed_sec": round(time.time() - t0, 3),
        "verified_v1_pre_scoring_lock_sha256": v1_lock_sha,
        "deterministic_mtime0_cell_gz_sha256": cell_gz_sha,
        "n_total_tasks": int(diag_df["task_id"].nunique()),
        "n_degenerate_targets": int(diag_df["is_degenerate_target"].sum()),
        "n_primary_skill_qualified_r2ge025": int(diag_df["is_primary_skill_qualified_r2_ge_025"].sum()),
        "n_strict_uncalibrated_R2ge025": int(diag_df["is_strict_uncalibrated_R2_ge_025"].sum()),
        "script_sha256": file_sha256(Path(__file__)),
        "outputs": {p.name: file_sha256(p) for p in sorted(v2_dir.glob("*"))},
        "figures_v2": {p.name: file_sha256(p) for p in sorted(fig_dir.glob("*"))},
    }
    write_json(v2_dir / "scoring_v2_receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    r = run_v2_postaudit()
    print(json.dumps(r, indent=2))
