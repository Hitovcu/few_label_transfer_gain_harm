"""Build 29 leak-free domain splits (106 target tasks) across 6 physical matrices.

Strictly separates fit_inputs/<split_id>.npz (NO T data!) from heldout_T/<split_id>.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
from scipy.io import loadmat

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_h import (
    PROBE_DRAWS,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    REPRO_ROOT,
    derive_int_seed,
    file_sha256,
    write_json,
)


def _make_draw_orders(n_adapt: int, split_id: str) -> dict[str, np.ndarray]:
    orders = {}
    for d in PROBE_DRAWS:
        rng = random.Random(derive_int_seed(PROTOCOL_VERSION, "probe_draw", split_id, d))
        idx = list(range(n_adapt))
        rng.shuffle(idx)
        orders[f"draw_{d}_order"] = np.array(idx, dtype=np.int64)
    return orders


def _save_split_pair(
    out_dir: Path,
    family_id: str,
    split_id: str,
    X_B: np.ndarray,
    Y_B: np.ndarray,
    ids_B: np.ndarray,
    groups_B: np.ndarray,
    X_Adapt: np.ndarray,
    Y_Adapt: np.ndarray,
    ids_Adapt: np.ndarray,
    X_T: np.ndarray,
    Y_T: np.ndarray,
    ids_T: np.ndarray,
    target_names: list[str],
    target_units: list[str],
) -> dict:
    # Enforce zero ID overlap across B, Adapt, and T
    s_b = set(str(x) for x in ids_B)
    s_a = set(str(x) for x in ids_Adapt)
    s_t = set(str(x) for x in ids_T)
    if (s_b & s_a) or (s_b & s_t) or (s_a & s_t):
        raise ValueError(f"Physical sample ID overlap detected in {split_id}!")
    if len(X_Adapt) < 12 or len(X_T) < 15 or len(X_B) < 35:
        raise ValueError(f"Insufficient split sizes in {split_id}: B={len(X_B)}, A={len(X_Adapt)}, T={len(X_T)}")
    if not (np.isfinite(X_B).all() and np.isfinite(Y_B).all() and np.isfinite(X_Adapt).all() and np.isfinite(Y_Adapt).all() and np.isfinite(X_T).all() and np.isfinite(Y_T).all()):
        raise ValueError(f"Non-finite values in {split_id}")

    fit_dir = out_dir / "fit_inputs"
    t_dir = out_dir / "heldout_T"
    fit_dir.mkdir(parents=True, exist_ok=True)
    t_dir.mkdir(parents=True, exist_ok=True)

    draws = _make_draw_orders(len(X_Adapt), split_id)
    fit_p = fit_dir / f"{split_id}.npz"
    t_p = t_dir / f"{split_id}.npz"

    np.savez_compressed(
        fit_p,
        family_id=np.array(family_id),
        split_id=np.array(split_id),
        X_B=np.asarray(X_B, dtype=np.float64),
        Y_B=np.asarray(Y_B, dtype=np.float64),
        ids_B=np.asarray([str(x) for x in ids_B]),
        groups_B=np.asarray([str(x) for x in groups_B]),
        X_Adapt=np.asarray(X_Adapt, dtype=np.float64),
        Y_Adapt=np.asarray(Y_Adapt, dtype=np.float64),
        ids_Adapt=np.asarray([str(x) for x in ids_Adapt]),
        target_names=np.asarray(target_names),
        target_units=np.asarray(target_units),
        **draws,
    )
    np.savez_compressed(
        t_p,
        family_id=np.array(family_id),
        split_id=np.array(split_id),
        X_T=np.asarray(X_T, dtype=np.float64),
        Y_T=np.asarray(Y_T, dtype=np.float64),
        ids_T=np.asarray([str(x) for x in ids_T]),
        target_names=np.asarray(target_names),
        target_units=np.asarray(target_units),
    )

    return {
        "family_id": family_id,
        "split_id": split_id,
        "n_B": int(len(X_B)),
        "n_Adapt": int(len(X_Adapt)),
        "n_T": int(len(X_T)),
        "n_bands": int(X_B.shape[1]),
        "targets": target_names,
        "units": target_units,
        "n_tasks": len(target_names),
        "fit_input_rel": f"fit_inputs/{split_id}.npz",
        "fit_input_sha256": file_sha256(fit_p),
        "heldout_T_rel": f"heldout_T/{split_id}.npz",
        "heldout_T_sha256": file_sha256(t_p),
    }


def build_all_tasks(repro_root: Path, out_dir: Path) -> dict:
    repro_root = Path(repro_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_paths = {
        "corn_mat": repro_root / "data_external/paired_instrument_benchmarks/corn/corn.mat",
        "shootout_mat": repro_root / "data_external/paired_instrument_benchmarks/shootout2002/nir_shootout_2002.mat",
        "uvvis_npz": repro_root / "wa_ms_mamba/data/uvvis_chemical.npz",
        "tomato_npz": repro_root / "wa_ms_mamba/data/tomato_ibanez.npz",
        "cucurbit_npz": repro_root / "wa_ms_mamba/data/cucurbitaceae.npz",
        "lucas_npz": repro_root / "wa_ms_mamba/data/lucas4800.npz",
    }
    raw_hashes = {k: file_sha256(p) for k, p in raw_paths.items()}
    splits_meta = []

    # 1. F1_Corn_Instrument (80 physical samples -> 40 B / 15 Adapt / 25 T across 6 directed instrument pairs)
    corn = loadmat(raw_paths["corn_mat"])
    Y_corn = np.asarray(corn["propvals"]["data"][0, 0], dtype=np.float64)
    specs_corn = {
        "m5": np.asarray(corn["m5spec"]["data"][0, 0], dtype=np.float64),
        "mp5": np.asarray(corn["mp5spec"]["data"][0, 0], dtype=np.float64),
        "mp6": np.asarray(corn["mp6spec"]["data"][0, 0], dtype=np.float64),
    }
    corn_targets = ["Moisture", "Oil", "Protein", "Starch"]
    corn_units = ["wt.%", "wt.%", "wt.%", "wt.%"]
    for src_i in ("m5", "mp5", "mp6"):
        for tgt_i in ("m5", "mp5", "mp6"):
            if src_i == tgt_i:
                continue
            sid = f"F1_Corn__{src_i}_to_{tgt_i}"
            rng = random.Random(derive_int_seed(PROTOCOL_VERSION, "corn_split", sid))
            order = list(range(80))
            rng.shuffle(order)
            b_i = order[:40]
            a_i = order[40:55]
            t_i = order[55:80]
            ids_all = np.array([f"corn_{i:03d}" for i in range(80)])
            splits_meta.append(
                _save_split_pair(
                    out_dir, "F1_Corn_Instrument", sid,
                    specs_corn[src_i][b_i], Y_corn[b_i], ids_all[b_i], ids_all[b_i],
                    specs_corn[tgt_i][a_i], Y_corn[a_i], ids_all[a_i],
                    specs_corn[tgt_i][t_i], Y_corn[t_i], ids_all[t_i],
                    corn_targets, corn_units,
                )
            )

    # 2. F2_Tablet_Shootout (Official IDRC 2002 split: 155 calibrate B / 40 validate Adapt / 460 test T)
    shoot = loadmat(raw_paths["shootout_mat"])

    def _sh_arr(key: str) -> np.ndarray:
        v = shoot[key]
        return np.asarray(v["data"][0, 0] if (v.dtype.names and "data" in v.dtype.names) else v, dtype=np.float64)

    cal_1, cal_2 = _sh_arr("calibrate_1"), _sh_arr("calibrate_2")
    val_1, val_2 = _sh_arr("validate_1"), _sh_arr("validate_2")
    tst_1, tst_2 = _sh_arr("test_1"), _sh_arr("test_2")
    cal_Y, val_Y, tst_Y = _sh_arr("calibrate_Y"), _sh_arr("validate_Y"), _sh_arr("test_Y")
    sh_targets = ["Weight", "Hardness", "Assay"]
    sh_units = ["mg", "kp", "mg"]
    ids_cal = np.array([f"tab_cal_{i:03d}" for i in range(len(cal_Y))])
    ids_val = np.array([f"tab_val_{i:03d}" for i in range(len(val_Y))])
    ids_tst = np.array([f"tab_tst_{i:03d}" for i in range(len(tst_Y))])

    for s_lbl, Xb, Xa, Xt in [
        ("Spec1_to_Spec2", cal_1, val_2, tst_2),
        ("Spec2_to_Spec1", cal_2, val_1, tst_1),
    ]:
        sid = f"F2_Tablet__{s_lbl}"
        splits_meta.append(
            _save_split_pair(
                out_dir, "F2_Tablet_Shootout", sid,
                Xb, cal_Y, ids_cal, ids_cal,
                Xa, val_Y, ids_val,
                Xt, tst_Y, ids_tst,
                sh_targets, sh_units,
            )
        )

    # 3-6. Leave-one-group-out across multi-output VIS-NIR & UV-Vis benchmarks
    logo_specs = [
        ("F3_UVVis_Solution", raw_paths["uvvis_npz"], ["Bromide", "Fluopyram", "Diflufenican", "Mesosulfuron"], ["conc.", "conc.", "conc.", "conc."], 30),
        ("F4_Tomato_Metabolite", raw_paths["tomato_npz"], ["SSC", "Malic", "Citric", "Glutamic", "Fructose", "Glucose"], ["Brix", "g/kg", "g/kg", "g/kg", "g/kg", "g/kg"], 30),
        ("F5_Cucurbit_Cultivar", raw_paths["cucurbit_npz"], ["Water_content", "SSC"], ["%", "%"], 15),
        ("F6_LUCAS_Soil", raw_paths["lucas_npz"], ["OC", "Clay", "pH"], ["wt.%", "wt.%", "pH"], 30),
    ]

    for fam_id, npz_path, t_names, t_units, n_adapt in logo_specs:
        d = np.load(npz_path, allow_pickle=True)
        X = np.asarray(d["X"], dtype=np.float64)
        Y = np.asarray(d["Y"], dtype=np.float64)
        ids = np.asarray([f"{fam_id}_{x}" for x in d["ids"]])
        grps = np.asarray([str(g) for g in d["groups"]])
        uniq_grps = sorted(set(grps))

        for g_tgt in uniq_grps:
            safe_g = "".join(ch if ch.isalnum() else "_" for ch in g_tgt)
            sid = f"{fam_id}__tgt_{safe_g}"
            tgt_mask = grps == g_tgt
            src_mask = ~tgt_mask

            tgt_indices = np.where(tgt_mask)[0].tolist()
            rng = random.Random(derive_int_seed(PROTOCOL_VERSION, "logo_adapt", sid))
            rng.shuffle(tgt_indices)
            a_idx = np.array(tgt_indices[:n_adapt], dtype=int)
            t_idx = np.array(tgt_indices[n_adapt:], dtype=int)
            b_idx = np.where(src_mask)[0]

            splits_meta.append(
                _save_split_pair(
                    out_dir, fam_id, sid,
                    X[b_idx], Y[b_idx], ids[b_idx], grps[b_idx],
                    X[a_idx], Y[a_idx], ids[a_idx],
                    X[t_idx], Y[t_idx], ids[t_idx],
                    t_names, t_units,
                )
            )

    total_tasks = sum(m["n_tasks"] for m in splits_meta)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "n_families": 6,
        "n_domain_splits": len(splits_meta),
        "n_total_tasks": total_tasks,
        "raw_input_sha256": raw_hashes,
        "splits": splits_meta,
    }
    m_sha = write_json(out_dir / "task_manifest.json", manifest)
    return {"manifest_sha256": m_sha, "n_domain_splits": len(splits_meta), "n_total_tasks": total_tasks}


def verify_task_manifest(out_dir: Path, check_heldout_t: bool = True) -> dict:
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "task_manifest.json").read_text())
    for sp in manifest["splits"]:
        if file_sha256(out_dir / sp["fit_input_rel"]) != sp["fit_input_sha256"]:
            raise RuntimeError(f"Fit input tampered: {sp['split_id']}")
        if check_heldout_t and file_sha256(out_dir / sp["heldout_T_rel"]) != sp["heldout_T_sha256"]:
            raise RuntimeError(f"Held-out T tampered: {sp['split_id']}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro-root", type=Path, default=REPRO_ROOT)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs/tasks_v1")
    a = ap.parse_args()
    print(json.dumps(build_all_tasks(a.repro_root, a.out_dir), indent=2))


if __name__ == "__main__":
    main()
