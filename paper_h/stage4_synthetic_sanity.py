"""Stage 4 (novel-method-design) synthetic sanity suite for Paper H SURE-SafeGate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_h import PROJECT_ROOT, write_json
from paper_h.methods import fit_single_task_all_arms, predict_arm


def run_synthetic_sanity(n_trials: int = 40) -> dict:
    rng = np.random.RandomState(20261206)
    p = 120
    w = np.linspace(-1.0, 1.0, p)
    sig_c1 = np.exp(-20.0 * (w + 0.25) ** 2) + 0.4 * np.exp(-15.0 * (w - 0.10) ** 2)
    sig_c2 = np.exp(-15.0 * (w - 0.10) ** 2) - 0.3 * np.exp(-20.0 * (w - 0.45) ** 2)  # correlated interferent
    sig_orth = np.sin(8.0 * np.pi * w)
    # Orthogonalize sig_orth to span(sig_c1, sig_c2)
    B_chem, _ = np.linalg.qr(np.column_stack([sig_c1, sig_c2]), mode="reduced")
    sig_orth = sig_orth - B_chem @ (B_chem.T @ sig_orth)

    scenarios = {
        "S1_zero_shift_no_harm": {"inst_orth": 0.0, "inst_bias": 0.0, "conc_shift": 0.0},
        "S2_orthogonal_instrument_shift": {"inst_orth": 0.45, "inst_bias": 2.5, "conc_shift": 0.0},
        "S3_pure_concentration_shift_dipls_trap": {"inst_orth": 0.0, "inst_bias": 0.0, "conc_shift": 2.8},
    }
    results = {}

    for sname, cfg in scenarios.items():
        rel_errs = {k: [] for k in ("H03_Always_diPLS_U", "H04_OrthGate_diPLS_U", "H05_PlainBias_d101_L3", "H06_PlainSBC_d101_L3", "H10_SURE_SafeGate_d101_L3")}
        harms = {k: 0 for k in rel_errs}
        gate_activations = 0

        for tr in range(n_trials):
            c1_B = rng.randn(100)
            c2_B = rng.randn(100)
            X_B = np.outer(c1_B, sig_c1) + 0.8 * np.outer(c2_B, sig_c2) + rng.normal(0.0, 0.04, size=(100, p))
            y_B = 10.0 + 2.0 * c1_B + 0.5 * c2_B + rng.normal(0.0, 0.45, size=100)

            c1_T = rng.randn(120) + cfg["conc_shift"]
            c2_T = rng.randn(120)
            # Realistic uncalibrated spectrometer shift combines orthogonal shape distortion + slight interferent coupling
            inst_vec = sig_orth + (0.18 * sig_c2 if cfg["inst_orth"] > 0.0 else 0.0)
            nuis_T = (1.0 + 0.8 * rng.randn(120, 1)) * (cfg["inst_orth"] * inst_vec[None, :])
            X_T_all = np.outer(c1_T, sig_c1) + 0.8 * np.outer(c2_T, sig_c2) + nuis_T + rng.normal(0.0, 0.04, size=(120, p))
            y_T_all = 10.0 + 2.0 * c1_T + 0.5 * c2_T + cfg["inst_bias"] + rng.normal(0.0, 0.45, size=120)

            X_Ad, y_Ad = X_T_all[:20], y_T_all[:20]
            X_Te, y_Te = X_T_all[20:], y_T_all[20:]
            draws = {f"draw_{d}_order": np.arange(20) for d in (101, 102, 103)}

            fit = fit_single_task_all_arms(
                X_B, y_B, [f"g_{i%10}" for i in range(100)], X_Ad, y_Ad, draws, f"{sname}_{tr}"
            )
            if fit["orth_gate"]["activate_dipls"]:
                gate_activations += 1

            r0 = float(np.sqrt(np.mean((predict_arm(X_Te, fit["arms"]["H00_BestSource_BCV"]) - y_Te) ** 2)))
            for mk in rel_errs:
                rm = float(np.sqrt(np.mean((predict_arm(X_Te, fit["arms"][mk]) - y_Te) ** 2)))
                rel = 100.0 * (rm - r0) / r0
                rel_errs[mk].append(rel)
                if rel > 2.0:
                    harms[mk] += 1

        results[sname] = {
            "orth_gate_activation_rate": gate_activations / n_trials,
            "mean_rel_rmsep_pct": {k: round(float(np.mean(v)), 3) for k, v in rel_errs.items()},
            "harm_gt_2pct_rate": {k: round(harms[k] / n_trials, 3) for k in harms},
        }

    # Verify all 3 planted Stage 4 sanity assertions
    s1, s2, s3 = results["S1_zero_shift_no_harm"], results["S2_orthogonal_instrument_shift"], results["S3_pure_concentration_shift_dipls_trap"]
    checks = {
        "s1_sure_cuts_plain_bias_harm_under_zero_shift": bool(s1["harm_gt_2pct_rate"]["H10_SURE_SafeGate_d101_L3"] < s1["harm_gt_2pct_rate"]["H05_PlainBias_d101_L3"]),
        "s2_orth_gate_activates_and_recovers_offset": bool(s2["orth_gate_activation_rate"] >= 0.85 and s2["mean_rel_rmsep_pct"]["H10_SURE_SafeGate_d101_L3"] < -30.0),
        "s3_orth_gate_vetoes_dipls_concentration_shift_trap": bool(
            s3["orth_gate_activation_rate"] <= 0.10
            and s3["harm_gt_2pct_rate"]["H04_OrthGate_diPLS_U"] < s3["harm_gt_2pct_rate"]["H03_Always_diPLS_U"]
            and s3["mean_rel_rmsep_pct"]["H04_OrthGate_diPLS_U"] < s3["mean_rel_rmsep_pct"]["H03_Always_diPLS_U"]
        ),
    }
    return {"note": "Stage 4 synthetic sanity evidence ONLY.", "n_trials_per_scenario": n_trials, "scenarios": results, "sanity_assertions": checks}


def main() -> None:
    out = run_synthetic_sanity()
    write_json(PROJECT_ROOT / "outputs/receipts/00b_stage4_synthetic_sanity.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
