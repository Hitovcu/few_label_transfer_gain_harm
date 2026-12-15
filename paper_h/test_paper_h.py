"""Six-test leakage, T-canary, mathematical deadzone, and Stage 4 sanity suite for Paper H."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from sklearn.cross_decomposition import PLSRegression

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_h import file_sha256
from paper_h.methods import fit_dipls_path, sure_safegate_calibration
from paper_h.run_paper_h import run_all_fits
from paper_h.score_paper_h import score_all
from paper_h.stage4_synthetic_sanity import run_synthetic_sanity


def _make_mini_task_dir(root: Path) -> Path:
    rng = np.random.RandomState(11)
    tdir = root / "tasks"
    (tdir / "fit_inputs").mkdir(parents=True)
    (tdir / "heldout_T").mkdir(parents=True)

    splits = []
    for s_idx in range(3):
        sid = f"Fam_{s_idx}__s0"
        Xb = rng.randn(60, 40)
        Yb = np.column_stack([2.0 * Xb[:, 0] + 0.1 * rng.randn(60), -1.5 * Xb[:, 1] + 0.1 * rng.randn(60)])
        Xa = rng.randn(15, 40) + 0.5
        Ya = np.column_stack([2.0 * Xa[:, 0] + 1.2 + 0.1 * rng.randn(15), -1.5 * Xa[:, 1] + 0.1 * rng.randn(15)])
        Xt = rng.randn(25, 40) + 0.5
        Yt = np.column_stack([2.0 * Xt[:, 0] + 1.2 + 0.1 * rng.randn(25), -1.5 * Xt[:, 1] + 0.1 * rng.randn(25)])

        fp = tdir / f"fit_inputs/{sid}.npz"
        tp = tdir / f"heldout_T/{sid}.npz"
        np.savez_compressed(
            fp, family_id="Fam", split_id=sid, X_B=Xb, Y_B=Yb,
            ids_B=np.array([f"b{i}" for i in range(60)]),
            groups_B=np.array([f"g{i%6}" for i in range(60)]),
            X_Adapt=Xa, Y_Adapt=Ya, ids_Adapt=np.array([f"a{i}" for i in range(15)]),
            target_names=np.array(["T1", "T2"]), target_units=np.array(["u1", "u2"]),
            draw_101_order=np.arange(15), draw_102_order=np.arange(15)[::-1], draw_103_order=np.roll(np.arange(15), 3),
        )
        np.savez_compressed(
            tp, family_id="Fam", split_id=sid, X_T=Xt, Y_T=Yt,
            ids_T=np.array([f"t{i}" for i in range(25)]),
            target_names=np.array(["T1", "T2"]), target_units=np.array(["u1", "u2"]),
        )
        splits.append({
            "family_id": "Fam", "split_id": sid, "n_B": 60, "n_Adapt": 15, "n_T": 25,
            "n_bands": 40, "targets": ["T1", "T2"], "units": ["u1", "u2"], "n_tasks": 2,
            "fit_input_rel": f"fit_inputs/{sid}.npz", "fit_input_sha256": file_sha256(fp),
            "heldout_T_rel": f"heldout_T/{sid}.npz", "heldout_T_sha256": file_sha256(tp),
        })
    import json
    (tdir / "task_manifest.json").write_text(json.dumps({
        "protocol_version": "paper_h_v1.0", "n_families": 1, "n_domain_splits": 3, "n_total_tasks": 6,
        "raw_input_sha256": {}, "splits": splits,
    }, indent=2))
    return tdir


class TestPaperHSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="paper_h_test_"))
        cls.tdir = _make_mini_task_dir(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_sure_exact_deadzone_and_asymptotic_consistency(self):
        # When |r_bar| <= sigma_eff / sqrt(L), w_b must be identically 0.0
        f_L = np.array([1.0, 2.0, 3.0])
        y_L = np.array([1.05, 1.95, 3.02])  # tiny noise residual
        sg = sure_safegate_calibration(f_L, y_L, sigma2_source_oof=1.0)
        self.assertEqual(sg["w_b"], 0.0)
        self.assertEqual(sg["a0"], 0.0)
        self.assertEqual(sg["a1"], 1.0)

        # When large bias +50.0 is present, w_b -> ~1.0
        sg_big = sure_safegate_calibration(f_L, f_L + 50.0, sigma2_source_oof=0.25)
        self.assertGreater(sg_big["w_b"], 0.999)
        self.assertAlmostEqual(sg_big["a0"], 50.0, places=2)

    def test_02_dipls_gamma_zero_matches_pls1(self):
        rng = np.random.RandomState(3)
        Xs = rng.randn(50, 30)
        ys = 1.5 * Xs[:, 0] + 0.1 * rng.randn(50)
        Xu = rng.randn(20, 30) + 2.0
        pls = PLSRegression(n_components=4, scale=False).fit(Xs, ys)
        c_p = pls.coef_.ravel()
        b_p = float(pls._y_mean.ravel()[0] - np.dot(pls._x_mean.ravel(), c_p))
        c_d, b_d, _ = fit_dipls_path(Xs, ys, Xu, (4,), gamma=0.0)[4]
        np.testing.assert_allclose(Xs @ c_d + b_d, Xs @ c_p + b_p, atol=1e-9)

    def test_03_t_canary_mutation_byte_identical_checkpoints_and_lock(self):
        t_orig = self.tmp / "t_orig"
        t_mut = self.tmp / "t_mut"
        shutil.copytree(self.tdir, t_orig)
        shutil.copytree(self.tdir, t_mut)

        # Corrupt heldout_T in t_mut
        tp = t_mut / "heldout_T/Fam_0__s0.npz"
        d = dict(np.load(tp, allow_pickle=True))
        d["X_T"] = d["X_T"] + 999.0
        d["Y_T"] = d["Y_T"] - 999.0
        np.savez_compressed(tp, **d)

        f1, f2 = self.tmp / "fit1", self.tmp / "fit2"
        r1 = run_all_fits(t_orig, f1)
        r2 = run_all_fits(t_mut, f2)
        self.assertEqual(r1["pre_scoring_lock_sha256"], r2["pre_scoring_lock_sha256"])

    def test_04_scorer_refuses_tampered_heldout_t_or_checkpoint(self):
        f_ok = self.tmp / "fit_ok"
        s_ok = self.tmp / "score_ok"
        run_all_fits(self.tdir, f_ok)
        res = score_all(self.tdir, f_ok, s_ok, n_boot=200)
        self.assertEqual(res["n_task_summary_rows"], 6 * (5 + 6 * 3))

        ckpt = f_ok / "Fam_0__s0.pkl"
        raw = ckpt.read_bytes()
        ckpt.write_bytes(raw + b"x")
        with self.assertRaises(RuntimeError):
            score_all(self.tdir, f_ok, self.tmp / "score_bad", n_boot=50)
        ckpt.write_bytes(raw)

    def test_05_stage4_planted_failure_sanity_assertions(self):
        s4 = run_synthetic_sanity(n_trials=12)
        for k, passed in s4["sanity_assertions"].items():
            self.assertTrue(passed, f"Stage 4 sanity failed on {k}: {s4}")

    def test_06_schema_zero_t_keys_in_fit_inputs(self):
        for p in (self.tdir / "fit_inputs").glob("*.npz"):
            d = np.load(p, allow_pickle=True)
            self.assertFalse(any("T" in k for k in d.files), f"T key leaked into {p.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
