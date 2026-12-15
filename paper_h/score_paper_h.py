"""Verify pre_scoring_lock.json and deterministically score Paper H across all 106 held-out T tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_h import (
    PROBE_BUDGETS,
    PROBE_DRAWS,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    compute_code_hashes,
    file_sha256,
    write_json,
)
from paper_h.methods import predict_arm
from paper_h.prepare_tasks import verify_task_manifest


def verify_lock(task_dir: Path, fit_dir: Path) -> tuple[dict, dict]:
    lock_p = fit_dir / "pre_scoring_lock.json"
    if not lock_p.exists():
        raise RuntimeError("Missing pre_scoring_lock.json")
    lock = json.loads(lock_p.read_text())
    if lock.get("protocol_version") != PROTOCOL_VERSION or lock.get("heldout_t_accessed_during_fit") is not False:
        raise RuntimeError("Invalid lock metadata")

    manifest = verify_task_manifest(task_dir, check_heldout_t=True)
    pkg_dir = Path(__file__).resolve().parent
    if compute_code_hashes(pkg_dir) != lock["code_sha256"]:
        raise RuntimeError("Code SHA-256 drifted since fit")

    for rel, exp in lock["fit_input_sha256"].items():
        if file_sha256(task_dir / rel) != exp:
            raise RuntimeError(f"Fit input drifted: {rel}")

    for sid, exp in lock["checkpoint_sha256"].items():
        if file_sha256(fit_dir / f"{sid}.pkl") != exp:
            raise RuntimeError(f"Checkpoint tampered: {sid}")
    return lock, manifest


def cluster_bootstrap_contrasts(task_summary_df: pd.DataFrame, n_boot: int = 5000, seed: int = 20261206) -> list[dict]:
    """Paired cluster-bootstrap (clustered by the 29 domain splits) + Holm step-down across contrasts."""
    contrasts_spec = [
        ("C01_L0_OrthGate_vs_AlwaysDiPLS", "H04_OrthGate_diPLS_U", "H03_Always_diPLS_U"),
        ("C02_L0_OrthGate_vs_BestSource", "H04_OrthGate_diPLS_U", "H00_BestSource_BCV"),
        ("C03_L3_SURESafeGate_vs_PlainBias", "H10_SURE_SafeGate_L3", "H05_PlainBias_L3"),
        ("C04_L3_SURESafeGate_vs_PlainSBC", "H10_SURE_SafeGate_L3", "H06_PlainSBC_L3"),
        ("C05_L3_SURESafeGate_vs_Spiking", "H10_SURE_SafeGate_L3", "H07_Spiking_L3"),
        ("C06_L3_SURESafeGate_vs_EBShrinkOnly", "H10_SURE_SafeGate_L3", "H08_EB_ShrinkBias_L3"),
        ("C07_L3_SURESafeGate_vs_ValGuard", "H10_SURE_SafeGate_L3", "H09_ValGuard_L3"),
        ("C08_L5_SURESafeGate_vs_PlainBias", "H10_SURE_SafeGate_L5", "H05_PlainBias_L5"),
        ("C09_L5_SURESafeGate_vs_PlainSBC", "H10_SURE_SafeGate_L5", "H06_PlainSBC_L5"),
        ("C10_L5_SURESafeGate_vs_ValGuard", "H10_SURE_SafeGate_L5", "H09_ValGuard_L5"),
        ("C11_L10_SURESafeGate_vs_PlainBias", "H10_SURE_SafeGate_L10", "H05_PlainBias_L10"),
        ("C12_L10_SURESafeGate_vs_PlainSBC", "H10_SURE_SafeGate_L10", "H06_PlainSBC_L10"),
        ("C13_L10_SURESafeGate_vs_ValGuard", "H10_SURE_SafeGate_L10", "H09_ValGuard_L10"),
    ]

    piv_rel = task_summary_df.pivot(index="task_id", columns="method_group", values="rel_rmsep_pct_vs_source")
    piv_harm = task_summary_df.pivot(index="task_id", columns="method_group", values="harm_gt_2pct_rate")
    split_for_task = task_summary_df.drop_duplicates("task_id").set_index("task_id")["split_id"]

    uniq_splits = sorted(split_for_task.unique())
    split_to_rows = [np.where(split_for_task.values == s)[0] for s in uniq_splits]
    g = len(uniq_splits)

    rng = np.random.RandomState(seed)
    draws = rng.randint(0, g, size=(n_boot, g))
    # Task-level weights per bootstrap draw: shape (n_boot, n_tasks)
    n_tasks = len(piv_rel)
    task_weights = np.zeros((n_boot, n_tasks), dtype=np.float64)
    for b in range(n_boot):
        counts = np.bincount(draws[b], minlength=g)
        for s_i, c in enumerate(counts):
            if c > 0:
                task_weights[b, split_to_rows[s_i]] = c
        task_weights[b] /= task_weights[b].sum()

    rows = []
    raw_p = []
    for cid, m_a, m_b in contrasts_spec:
        diff_rel = (piv_rel[m_a] - piv_rel[m_b]).to_numpy(dtype=np.float64)
        diff_harm = (piv_harm[m_a] - piv_harm[m_b]).to_numpy(dtype=np.float64)

        pt_rel = float(np.mean(diff_rel))
        pt_harm = float(np.mean(diff_harm)) * 100.0  # percentage points
        boot_rel = task_weights @ diff_rel
        boot_harm = (task_weights @ diff_harm) * 100.0

        lo_r, hi_r = np.quantile(boot_rel, [0.025, 0.975])
        lo_h, hi_h = np.quantile(boot_harm, [0.025, 0.975])
        se_r = max((hi_r - lo_r) / (2.0 * 1.959964), 1e-8)
        pval = float(2.0 * norm.sf(abs(pt_rel / se_r)))
        raw_p.append(pval)

        rows.append(
            {
                "contrast_id": cid,
                "method_A": m_a,
                "method_B": m_b,
                "delta_mean_rel_rmsep_pct": pt_rel,
                "rel_rmsep_ci95": [float(lo_r), float(hi_r)],
                "delta_harm_rate_pct_pts": pt_harm,
                "harm_rate_ci95": [float(lo_h), float(hi_h)],
                "tasks_A_beats_B": int(np.sum(diff_rel < -1e-9)),
                "tasks_B_beats_A": int(np.sum(diff_rel > 1e-9)),
                "unadjusted_p": pval,
            }
        )

    order = np.argsort(raw_p)
    m = len(rows)
    run_max = 0.0
    holm = [0.0] * m
    for rank, idx in enumerate(order):
        run_max = max(run_max, min(1.0, raw_p[idx] * (m - rank)))
        holm[idx] = run_max
    for i, hp in enumerate(holm):
        rows[i]["holm_adjusted_p"] = round(float(hp), 6)
    return rows


def score_all(task_dir: Path, fit_dir: Path, score_dir: Path, n_boot: int = 5000) -> dict:
    t0 = time.time()
    task_dir, fit_dir, score_dir = Path(task_dir), Path(fit_dir), Path(score_dir)
    score_dir.mkdir(parents=True, exist_ok=True)

    lock, manifest = verify_lock(task_dir, fit_dir)
    lock_sha = file_sha256(fit_dir / "pre_scoring_lock.json")

    cell_rows = []
    task_agg_rows = []
    gate_diag_rows = []

    l0_arms = [
        "H00_BestSource_BCV",
        "H01_KeepSource_PLS_raw",
        "H02_KeepSource_SNV_PLS",
        "H03_Always_diPLS_U",
        "H04_OrthGate_diPLS_U",
    ]
    l_prefixes = [
        "H05_PlainBias",
        "H06_PlainSBC",
        "H07_Spiking",
        "H08_EB_ShrinkBias",
        "H09_ValGuard",
        "H10_SURE_SafeGate",
    ]

    for sp in manifest["splits"]:
        sid = sp["split_id"]
        fam = sp["family_id"]
        ckpt = pickle.loads((fit_dir / f"{sid}.pkl").read_bytes())
        td = np.load(task_dir / sp["heldout_T_rel"], allow_pickle=True)
        X_T = td["X_T"]
        Y_T = td["Y_T"]
        t_names = [str(x) for x in td["target_names"]]

        for j, tname in enumerate(t_names):
            y_true = Y_T[:, j]
            t_bundle = ckpt["tasks"][tname]
            tid = t_bundle["task_id"]
            arms = t_bundle["arms"]

            pred_bcv = predict_arm(X_T, arms["H00_BestSource_BCV"])
            rmse_bcv = float(np.sqrt(np.mean((pred_bcv - y_true) ** 2)))
            err_bcv = pred_bcv - y_true
            bias_share = float((np.mean(err_bcv) ** 2) / max(np.mean(err_bcv ** 2), 1e-12))

            gate_diag_rows.append(
                {
                    "family_id": fam,
                    "split_id": sid,
                    "task_id": tid,
                    "target": tname,
                    "unit": t_bundle["unit"],
                    "best_source_view": t_bundle["best_source_view"],
                    "source_oof_rmse": t_bundle["source_oof_rmse"],
                    "target_bcv_rmsep": rmse_bcv,
                    "target_bias_share_of_mse": bias_share,
                    "phi_perp": t_bundle["orth_gate"]["phi_perp"],
                    "phi_par": t_bundle["orth_gate"]["phi_par"],
                    "activate_dipls": t_bundle["orth_gate"]["activate_dipls"],
                }
            )

            for a0 in l0_arms:
                yp = predict_arm(X_T, arms[a0])
                rmse = float(np.sqrt(np.mean((yp - y_true) ** 2)))
                mae = float(np.mean(np.abs(yp - y_true)))
                rel_pct = 100.0 * (rmse - rmse_bcv) / max(rmse_bcv, 1e-12)
                cell_rows.append(
                    {
                        "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                        "method_group": a0, "draw": 0, "budget_L": 0,
                        "rmsep": rmse, "mae": mae, "rel_rmsep_pct_vs_source": rel_pct,
                        "harm_gt_2pct": int(rel_pct > 2.0),
                    }
                )
                task_agg_rows.append(
                    {
                        "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                        "method_group": a0, "budget_L": 0,
                        "rmsep_mean": rmse, "rel_rmsep_pct_vs_source": rel_pct,
                        "harm_gt_2pct_rate": float(rel_pct > 2.0),
                    }
                )

            for L in PROBE_BUDGETS:
                for pref in l_prefixes:
                    rmses, rels, harms = [], [], []
                    for dr in PROBE_DRAWS:
                        ak = f"{pref}_d{dr}_L{L}"
                        yp = predict_arm(X_T, arms[ak])
                        rmse = float(np.sqrt(np.mean((yp - y_true) ** 2)))
                        mae = float(np.mean(np.abs(yp - y_true)))
                        rel_pct = 100.0 * (rmse - rmse_bcv) / max(rmse_bcv, 1e-12)
                        rmses.append(rmse)
                        rels.append(rel_pct)
                        harms.append(float(rel_pct > 2.0))
                        cell_rows.append(
                            {
                                "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                                "method_group": f"{pref}_L{L}", "draw": dr, "budget_L": L,
                                "rmsep": rmse, "mae": mae, "rel_rmsep_pct_vs_source": rel_pct,
                                "harm_gt_2pct": int(rel_pct > 2.0),
                            }
                        )
                    task_agg_rows.append(
                        {
                            "family_id": fam, "split_id": sid, "task_id": tid, "target": tname,
                            "method_group": f"{pref}_L{L}", "budget_L": L,
                            "rmsep_mean": float(np.mean(rmses)),
                            "rel_rmsep_pct_vs_source": float(np.mean(rels)),
                            "harm_gt_2pct_rate": float(np.mean(harms)),
                        }
                    )

    cell_df = pd.DataFrame(cell_rows)
    agg_df = pd.DataFrame(task_agg_rows)
    gate_df = pd.DataFrame(gate_diag_rows)
    contrasts = cluster_bootstrap_contrasts(agg_df, n_boot=n_boot)

    p_cell = score_dir / "cell_metrics.csv.gz"
    p_agg = score_dir / "task_summary_metrics.csv"
    p_gate = score_dir / "stage1_shift_and_gate_diagnostics.csv"
    p_cont = score_dir / "bootstrap_contrasts_and_holm.json"

    cell_df.to_csv(p_cell, index=False, compression="gzip")
    agg_df.to_csv(p_agg, index=False)
    gate_df.to_csv(p_gate, index=False)
    write_json(p_cont, {"n_bootstrap": n_boot, "contrasts": contrasts})

    receipt = {
        "protocol_version": PROTOCOL_VERSION,
        "verified_pre_scoring_lock_sha256": lock_sha,
        "n_cell_evaluations": int(len(cell_df)),
        "n_task_summary_rows": int(len(agg_df)),
        "score_file_sha256": {
            p_cell.name: file_sha256(p_cell),
            p_agg.name: file_sha256(p_agg),
            p_gate.name: file_sha256(p_gate),
            p_cont.name: file_sha256(p_cont),
        },
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    r_sha = write_json(score_dir / "scoring_receipt.json", receipt)
    return {"scoring_receipt_sha256": r_sha, **receipt}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", type=Path, default=PROJECT_ROOT / "outputs/tasks_v1")
    ap.add_argument("--fit-dir", type=Path, default=PROJECT_ROOT / "outputs/fit_v1")
    ap.add_argument("--score-dir", type=Path, default=PROJECT_ROOT / "outputs/score_v1")
    a = ap.parse_args()
    print(json.dumps(score_all(a.task_dir, a.fit_dir, a.score_dir), indent=2))


if __name__ == "__main__":
    main()
