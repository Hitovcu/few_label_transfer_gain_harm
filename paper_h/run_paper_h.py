"""Fit all Paper H arms across all 106 tasks strictly from fit_inputs/*.npz (NEVER opening heldout_T)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_h import PROBE_DRAWS, PROJECT_ROOT, PROTOCOL_VERSION, compute_code_hashes, file_sha256, write_json
from paper_h.methods import fit_single_task_all_arms
from paper_h.prepare_tasks import verify_task_manifest


def run_all_fits(task_dir: Path, fit_dir: Path) -> dict:
    t0 = time.time()
    task_dir = Path(task_dir)
    fit_dir = Path(fit_dir)
    fit_dir.mkdir(parents=True, exist_ok=True)

    # Verify fit_inputs ONLY (never opening heldout_T during fit!)
    manifest = verify_task_manifest(task_dir, check_heldout_t=False)
    pkg_dir = Path(__file__).resolve().parent
    code_hashes = compute_code_hashes(pkg_dir)
    proto_p = pkg_dir.parent / "PROTOCOL_v1.0.md"
    proto_sha = file_sha256(proto_p) if proto_p.exists() else "test_fixture"

    fit_input_hashes = {}
    checkpoints = {}

    for sp in manifest["splits"]:
        sid = sp["split_id"]
        rel = sp["fit_input_rel"]
        fit_input_hashes[rel] = file_sha256(task_dir / rel)
        d = np.load(task_dir / rel, allow_pickle=True)

        X_B = d["X_B"]
        Y_B = d["Y_B"]
        grps_B = [str(x) for x in d["groups_B"]]
        X_Adapt = d["X_Adapt"]
        Y_Adapt = d["Y_Adapt"]
        t_names = [str(x) for x in d["target_names"]]
        t_units = [str(x) for x in d["target_units"]]
        draws = {f"draw_{dr}_order": d[f"draw_{dr}_order"] for dr in PROBE_DRAWS}

        split_tasks = {}
        for j, (tname, tunit) in enumerate(zip(t_names, t_units)):
            task_id = f"{sid}__{tname}"
            res = fit_single_task_all_arms(
                X_B, Y_B[:, j], grps_B, X_Adapt, Y_Adapt[:, j], draws, task_id
            )
            split_tasks[tname] = {"task_id": task_id, "unit": tunit, **res}

        ckpt_path = fit_dir / f"{sid}.pkl"
        ckpt_path.write_bytes(pickle.dumps({"split_id": sid, "family_id": sp["family_id"], "tasks": split_tasks}, protocol=4))
        checkpoints[sid] = file_sha256(ckpt_path)

    lock = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_md_sha256": proto_sha,
        "code_sha256": code_hashes,
        "fit_input_sha256": fit_input_hashes,
        "checkpoint_sha256": checkpoints,
        "heldout_t_accessed_during_fit": False,
        "n_domain_splits": len(checkpoints),
        "n_total_tasks": int(manifest["n_total_tasks"]),
    }
    lock_sha = write_json(fit_dir / "pre_scoring_lock.json", lock)
    return {"pre_scoring_lock_sha256": lock_sha, "n_total_tasks": int(manifest["n_total_tasks"]), "elapsed_seconds": round(time.time() - t0, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", type=Path, default=PROJECT_ROOT / "outputs/tasks_v1")
    ap.add_argument("--fit-dir", type=Path, default=PROJECT_ROOT / "outputs/fit_v1")
    a = ap.parse_args()
    print(json.dumps(run_all_fits(a.task_dir, a.fit_dir), indent=2))


if __name__ == "__main__":
    main()
