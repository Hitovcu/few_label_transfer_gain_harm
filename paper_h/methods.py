"""First-principles SURE-SafeGate, Orthogonal Shift Gate, di-PLS, Spiking, and ValGuard baselines."""

from __future__ import annotations

from pathlib import Path
import random
import sys

import numpy as np
from sklearn.cross_decomposition import PLSRegression

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_h import PROBE_BUDGETS, PROBE_DRAWS, PROTOCOL_VERSION, derive_int_seed

PLS_GRID = (2, 4, 6, 8, 10, 12, 15)
DIPLS_GAMMAS = (0.0, 0.1, 1.0, 10.0, 100.0, 500.0)


def apply_view(X: np.ndarray, view: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if view == "raw":
        return X
    if view == "snv":
        mu = X.mean(axis=1, keepdims=True)
        sd = np.maximum(X.std(axis=1, keepdims=True), 1e-8)
        return (X - mu) / sd
    raise ValueError(f"Unknown view: {view}")


def grouped_folds(groups: list[str], n_splits: int = 5, seed_tok: str = "cv") -> np.ndarray:
    uniq = sorted(set(groups))
    if len(uniq) < n_splits:
        # Sample-level deterministic folds when source has fewer than 5 distinct group labels
        rng = random.Random(derive_int_seed(PROTOCOL_VERSION, "sample_folds", seed_tok))
        order = list(range(len(groups)))
        rng.shuffle(order)
        out = np.zeros(len(groups), dtype=int)
        for rank, idx in enumerate(order):
            out[idx] = rank % n_splits
        return out

    rng = random.Random(derive_int_seed(PROTOCOL_VERSION, "grp_folds", seed_tok))
    rng.shuffle(uniq)
    counts = {}
    for g in groups:
        counts[g] = counts.get(g, 0) + 1
    ordered = sorted(range(len(uniq)), key=lambda i: -counts[uniq[i]])
    totals = [0] * n_splits
    g2f = {}
    for i in ordered:
        g = uniq[i]
        bf = min(range(n_splits), key=lambda f: (totals[f], f))
        g2f[g] = bf
        totals[bf] += counts[g]
    return np.array([g2f[g] for g in groups], dtype=int)


def fit_pls1_cv_with_basis(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> dict:
    best_k = 2
    best_mse = float("inf")
    best_oof = None
    max_allowed = min(X.shape[0] - int(np.max(np.bincount(folds))) - 1, X.shape[1], 15)
    grid = [k for k in PLS_GRID if k <= max_allowed] or [2]

    for k in grid:
        oof = np.zeros_like(y, dtype=np.float64)
        for f in range(int(folds.max()) + 1):
            va = folds == f
            tr = ~va
            pls = PLSRegression(n_components=k, scale=False)
            pls.fit(X[tr], y[tr])
            oof[va] = pls.predict(X[va]).ravel()
        mse = float(np.mean((y - oof) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_k = k
            best_oof = oof

    pls_full = PLSRegression(n_components=best_k, scale=False)
    pls_full.fit(X, y)
    coef = pls_full.coef_.ravel().astype(np.float64)
    mu_S = pls_full._x_mean.ravel().astype(np.float64)
    intercept = float(pls_full._y_mean.ravel()[0] - np.dot(mu_S, coef))

    # Orthonormal basis V_parallel of X-loadings P_S (plus regression vector coef)
    basis_cols = np.column_stack([pls_full.x_loadings_, coef[:, None]])
    V_par, _ = np.linalg.qr(basis_cols, mode="reduced")

    # Compute OOF orthogonal residual energy ||(x_i - mu_tr) P_perp||^2 per fold
    oof_orth_sq = np.zeros(len(X), dtype=np.float64)
    for f in range(int(folds.max()) + 1):
        va = folds == f
        tr = ~va
        pls_f = PLSRegression(n_components=best_k, scale=False).fit(X[tr], y[tr])
        cf = pls_f.coef_.ravel()
        Vc, _ = np.linalg.qr(np.column_stack([pls_f.x_loadings_, cf[:, None]]), mode="reduced")
        Xc_va = X[va] - pls_f._x_mean.ravel()[None, :]
        proj = (Xc_va @ Vc) @ Vc.T
        oof_orth_sq[va] = np.sum((Xc_va - proj) ** 2, axis=1)

    return {
        "n_components": int(best_k),
        "oof_mse": float(best_mse),
        "oof_sigma2": float(np.var(y - best_oof, ddof=1)),
        "coef": coef,
        "intercept": intercept,
        "mu_S": mu_S,
        "V_par": V_par,
        "oof_orth_median": float(np.median(oof_orth_sq)),
        "y_mean_S": float(np.mean(y)),
        "y_sd_S": float(max(np.std(y, ddof=1), 1e-8)),
    }


def _solve_dipls_w(Xs: np.ndarray, ys: np.ndarray, Xu: np.ndarray, delta_mu: np.ndarray, gamma: float) -> np.ndarray:
    rhs = (Xs.T @ ys) / max(float(ys @ ys), 1e-12)
    if gamma <= 0.0:
        return rhs
    n_s, p = Xs.shape
    n_u = Xu.shape[0]
    if n_s + n_u + 1 < p:
        M = np.hstack([Xs.T / np.sqrt(max(n_s - 1, 1)), Xu.T / np.sqrt(max(n_u - 1, 1)), delta_mu[:, None]])
        Q, R = np.linalg.qr(M, mode="reduced")
        rs = R[:, :n_s]
        ru = R[:, n_s : n_s + n_u]
        rd = R[:, -1]
        diff = 0.5 * ((rs @ rs.T - ru @ ru.T) + (rs @ rs.T - ru @ ru.T).T)
        ev, evec = np.linalg.eigh(diff)
        k_sub = (evec * np.abs(ev)) @ evec.T + np.outer(rd, rd)
        c = gamma / max(float(np.trace(k_sub)) / p, 1e-10)
        qr = Q.T @ rhs
        sol = np.linalg.solve(np.eye(k_sub.shape[0]) + c * k_sub, qr)
        return rhs - Q @ (qr - sol)

    cov_s = (Xs.T @ Xs) / max(n_s - 1, 1)
    cov_u = (Xu.T @ Xu) / max(n_u - 1, 1)
    diff = 0.5 * ((cov_s - cov_u) + (cov_s - cov_u).T)
    ev, evec = np.linalg.eigh(diff)
    k_disc = (evec * np.abs(ev)) @ evec.T + np.outer(delta_mu, delta_mu)
    c = gamma / max(float(np.trace(k_disc)) / p, 1e-10)
    return np.linalg.solve(np.eye(p) + c * k_disc, rhs)


def fit_dipls_path(
    X_S: np.ndarray, y_S: np.ndarray, X_U: np.ndarray, comp_list: tuple[int, ...], gamma: float
) -> dict[int, tuple[np.ndarray, float, float]]:
    max_k = max(comp_list)
    mu_S0 = X_S.mean(axis=0)
    mu_U0 = X_U.mean(axis=0)
    y_mean = float(y_S.mean())

    Xs = X_S - mu_S0
    Xu = X_U - mu_U0
    ys = y_S - y_mean
    d_mu = (mu_S0 - mu_U0).copy()
    p = Xs.shape[1]

    W = np.zeros((p, max_k), dtype=np.float64)
    P_l = np.zeros((p, max_k), dtype=np.float64)
    q_v = np.zeros(max_k, dtype=np.float64)
    discs = []
    out = {}
    cset = set(comp_list)

    for a in range(max_k):
        w = _solve_dipls_w(Xs, ys, Xu, d_mu, gamma)
        wn = float(np.linalg.norm(w))
        if wn < 1e-12:
            break
        w = w / wn
        ts = Xs @ w
        tu = Xu @ w
        ds = max(float(ts @ ts), 1e-12)
        du = max(float(tu @ tu), 1e-12)
        ps = (Xs.T @ ts) / ds
        pu = (Xu.T @ tu) / du
        qa = float(ys @ ts) / ds
        if gamma > 0.0:
            X_pool = np.vstack([Xs, Xu])
            tp = X_pool @ w
            pc = (X_pool.T @ tp) / max(float(tp @ tp), 1e-12)
        else:
            pc = ps

        ts0 = (X_S - mu_S0) @ w
        tu0 = (X_U - mu_S0) @ w
        discs.append(float(tu0.mean() ** 2 + abs(np.var(ts0, ddof=1) - np.var(tu0, ddof=1))))

        W[:, a] = w
        P_l[:, a] = pc
        q_v[a] = qa

        Xs = Xs - np.outer(ts, ps)
        Xu = Xu - np.outer(tu, pu)
        d_mu = d_mu - float(d_mu @ w) * pc
        ys = ys - ts * qa

        kc = a + 1
        if kc in cset:
            ptw = P_l[:, :kc].T @ W[:, :kc]
            rmat = np.linalg.solve(ptw.T + 1e-12 * np.eye(kc), W[:, :kc].T).T
            coef = rmat @ q_v[:kc]
            intercept = float(y_mean - np.dot(mu_S0, coef))
            out[kc] = (coef, intercept, float(np.mean(discs)))

    for kr in comp_list:
        if kr not in out:
            out[kr] = out[max(out.keys())]
    return out


def fit_dipls_cv(X_S: np.ndarray, y_S: np.ndarray, folds: np.ndarray, X_U: np.ndarray) -> dict:
    max_allowed = min(X_S.shape[0] - int(np.max(np.bincount(folds))) - 1, X_S.shape[1], 12)
    comps = tuple(k for k in (2, 4, 6, 8, 10, 12) if k <= max_allowed) or (2,)
    recs = []
    for gamma in DIPLS_GAMMAS:
        oof = {k: np.zeros_like(y_S) for k in comps}
        for f in range(int(folds.max()) + 1):
            va = folds == f
            tr = ~va
            pf = fit_dipls_path(X_S[tr], y_S[tr], X_U, comps, gamma)
            for k in comps:
                c, b, _ = pf[k]
                oof[k][va] = X_S[va] @ c + b
        full = fit_dipls_path(X_S, y_S, X_U, comps, gamma)
        for k in comps:
            mse = float(np.mean((y_S - oof[k]) ** 2))
            recs.append((mse, full[k][2], k, gamma, full[k]))
    min_mse = min(r[0] for r in recs)
    elig = [r for r in recs if r[0] <= 1.05 * min_mse]
    best = min(elig, key=lambda r: (r[1], r[0]))
    return {
        "coef": best[4][0],
        "intercept": best[4][1],
        "n_components": int(best[2]),
        "gamma": float(best[3]),
        "oof_mse": float(best[0]),
    }


def compute_orth_shift_gate(X_U_view: np.ndarray, base_pls: dict) -> dict:
    """Analytical zero-label gate separating orthogonal instrument/matrix shift from concentration shift."""
    Xc = X_U_view - base_pls["mu_S"][None, :]
    V_par = base_pls["V_par"]
    proj = (Xc @ V_par) @ V_par.T
    orth_sq = np.sum((Xc - proj) ** 2, axis=1)
    phi_perp = float(np.median(orth_sq) / max(base_pls["oof_orth_median"], 1e-12))

    y_hat_U = X_U_view @ base_pls["coef"] + base_pls["intercept"]
    phi_par = float(abs(np.mean(y_hat_U) - base_pls["y_mean_S"]) / base_pls["y_sd_S"])

    activate_dipls = bool((phi_perp > 1.50) and (phi_par / np.sqrt(max(phi_perp, 1e-8)) < 1.0))
    return {
        "phi_perp": phi_perp,
        "phi_par": phi_par,
        "activate_dipls": activate_dipls,
    }


def sure_safegate_calibration(
    f_base_L: np.ndarray, y_L: np.ndarray, sigma2_source_oof: float
) -> dict:
    """Exact Positive-Part James-Stein / Empirical-Bayes SURE Risk Gate for few-label updates."""
    L = len(y_L)
    r = y_L - f_base_L
    r_bar = float(np.mean(r))
    s2_L = float(np.var(r, ddof=1)) if L > 1 else 0.0

    # Empirical-Bayes pooled variance floor (guards small L = 3 against sample-variance underflow)
    sigma2_eff = ((L - 1.0) * s2_L + 2.0 * sigma2_source_oof) / (L + 1.0)
    sigma2_eff = max(sigma2_eff, 1e-12)

    w_b = max(0.0, 1.0 - (sigma2_eff / L) / max(r_bar ** 2, 1e-12))
    b_sure = w_b * r_bar

    f_bar = float(np.mean(f_base_L))
    z = f_base_L - f_bar
    s_zz = float(np.dot(z, z))

    if L >= 8 and s_zz > 1e-10:
        delta_ols = float(np.clip(np.dot(z, r - r_bar) / s_zz, -0.5, 0.5))
        w_s = max(0.0, 1.0 - (2.0 * sigma2_eff) / max(s_zz * (delta_ols ** 2), 1e-12))
        slope_adj = w_s * delta_ols
    else:
        w_s = 0.0
        slope_adj = 0.0

    # Express y_hat = a0 + a1 * f_base(x):
    # f_base + b_sure + slope_adj * (f_base - f_bar) = (b_sure - slope_adj * f_bar) + (1 + slope_adj) * f_base
    a1 = 1.0 + slope_adj
    a0 = b_sure - slope_adj * f_bar
    return {
        "a0": float(a0),
        "a1": float(a1),
        "w_b": float(w_b),
        "w_s": float(w_s),
        "r_bar": r_bar,
        "sigma2_eff": float(sigma2_eff),
    }


def plain_sbc_calibration(f_L: np.ndarray, y_L: np.ndarray) -> tuple[float, float]:
    """Unshrunk OLS slope + bias correction y = a0 + a1 * f(x)."""
    f_bar = float(np.mean(f_L))
    y_bar = float(np.mean(y_L))
    z = f_L - f_bar
    s_zz = float(np.dot(z, z))
    if s_zz < 1e-10:
        return y_bar - f_bar, 1.0
    a1 = float(np.dot(z, y_L - y_bar) / s_zz)
    a0 = float(y_bar - a1 * f_bar)
    return a0, a1


def fit_spiking_pls(X_S: np.ndarray, y_S: np.ndarray, X_L: np.ndarray, y_L: np.ndarray, n_comp: int) -> tuple[np.ndarray, float]:
    L = len(y_L)
    rep = max(1, int(round(len(y_S) / (4.0 * L))))
    X_aug = np.vstack([X_S] + [X_L] * rep)
    y_aug = np.concatenate([y_S] + [y_L] * rep)
    k = min(n_comp, len(y_aug) - 2, X_aug.shape[1])
    pls = PLSRegression(n_components=k, scale=False).fit(X_aug, y_aug)
    coef = pls.coef_.ravel().astype(np.float64)
    intercept = float(pls._y_mean.ravel()[0] - np.dot(pls._x_mean.ravel(), coef))
    return coef, intercept


def fit_loo_valguard_selector(
    X_S_v: np.ndarray,
    y_S: np.ndarray,
    X_L_v: np.ndarray,
    y_L: np.ndarray,
    base_coef: np.ndarray,
    base_intercept: float,
    n_comp: int,
) -> dict:
    """Discrete LOO validation guard on L choosing {keep_base, plain_bias, plain_sbc, spiking}."""
    L = len(y_L)
    f_L = X_L_v @ base_coef + base_intercept
    candidates = ("keep_base", "plain_bias", "plain_sbc", "spiking")
    loo_sq = {c: 0.0 for c in candidates}

    for i in range(L):
        tr = np.arange(L) != i
        f_tr, y_tr = f_L[tr], y_L[tr]
        fi, yi = float(f_L[i]), float(y_L[i])

        loo_sq["keep_base"] += (yi - fi) ** 2
        b_tr = float(np.mean(y_tr - f_tr))
        loo_sq["plain_bias"] += (yi - (fi + b_tr)) ** 2
        a0_s, a1_s = plain_sbc_calibration(f_tr, y_tr)
        loo_sq["plain_sbc"] += (yi - (a0_s + a1_s * fi)) ** 2
        c_sp, b_sp = fit_spiking_pls(X_S_v, y_S, X_L_v[tr], y_tr, n_comp)
        loo_sq["spiking"] += (yi - float(X_L_v[i] @ c_sp + b_sp)) ** 2

    best_c = min(candidates, key=lambda c: (loo_sq[c], candidates.index(c)))
    if best_c == "keep_base":
        return {"selected": best_c, "coef": base_coef, "intercept": base_intercept, "a0": 0.0, "a1": 1.0}
    if best_c == "plain_bias":
        return {"selected": best_c, "coef": base_coef, "intercept": base_intercept, "a0": float(np.mean(y_L - f_L)), "a1": 1.0}
    if best_c == "plain_sbc":
        a0, a1 = plain_sbc_calibration(f_L, y_L)
        return {"selected": best_c, "coef": base_coef, "intercept": base_intercept, "a0": a0, "a1": a1}
    c_sp, b_sp = fit_spiking_pls(X_S_v, y_S, X_L_v, y_L, n_comp)
    return {"selected": best_c, "coef": c_sp, "intercept": b_sp, "a0": 0.0, "a1": 1.0}


def fit_single_task_all_arms(
    X_B: np.ndarray,
    y_B: np.ndarray,
    groups_B: list[str],
    X_Adapt: np.ndarray,
    y_Adapt: np.ndarray,
    draw_orders: dict[str, np.ndarray],
    task_seed_tok: str,
) -> dict:
    """Fit all 10 arms (H01..H10) strictly on (B, AdaptPool) without touching T."""
    folds = grouped_folds(groups_B, n_splits=5, seed_tok=task_seed_tok)

    X_B_raw = apply_view(X_B, "raw")
    X_B_snv = apply_view(X_B, "snv")
    X_U_raw = apply_view(X_Adapt, "raw")
    X_U_snv = apply_view(X_Adapt, "snv")

    pls_raw = fit_pls1_cv_with_basis(X_B_raw, y_B, folds)
    pls_snv = fit_pls1_cv_with_basis(X_B_snv, y_B, folds)

    # B-OOF selected source winner (baseline reference for relative % RMSEP and Harm>2%)
    if pls_snv["oof_mse"] < pls_raw["oof_mse"]:
        best_view = "snv"
        base_pls = pls_snv
        X_B_best, X_U_best = X_B_snv, X_U_snv
    else:
        best_view = "raw"
        base_pls = pls_raw
        X_B_best, X_U_best = X_B_raw, X_U_raw

    dipls_best = fit_dipls_cv(X_B_best, y_B, folds, X_U_best)
    orth_gate = compute_orth_shift_gate(X_U_best, base_pls)

    if orth_gate["activate_dipls"]:
        orth_coef = dipls_best["coef"]
        orth_int = dipls_best["intercept"]
        orth_sigma2 = max(dipls_best["oof_mse"], base_pls["oof_sigma2"])
    else:
        orth_coef = base_pls["coef"]
        orth_int = base_pls["intercept"]
        orth_sigma2 = base_pls["oof_sigma2"]

    arms = {
        "H00_BestSource_BCV": {"view": best_view, "coef": base_pls["coef"], "intercept": base_pls["intercept"], "a0": 0.0, "a1": 1.0},
        "H01_KeepSource_PLS_raw": {"view": "raw", "coef": pls_raw["coef"], "intercept": pls_raw["intercept"], "a0": 0.0, "a1": 1.0},
        "H02_KeepSource_SNV_PLS": {"view": "snv", "coef": pls_snv["coef"], "intercept": pls_snv["intercept"], "a0": 0.0, "a1": 1.0},
        "H03_Always_diPLS_U": {"view": best_view, "coef": dipls_best["coef"], "intercept": dipls_best["intercept"], "a0": 0.0, "a1": 1.0},
        "H04_OrthGate_diPLS_U": {"view": best_view, "coef": orth_coef, "intercept": orth_int, "a0": 0.0, "a1": 1.0},
    }

    few_label_meta = {}
    for d in PROBE_DRAWS:
        order = draw_orders[f"draw_{d}_order"]
        for L in PROBE_BUDGETS:
            sub = order[:L]
            XL = X_U_best[sub]
            yL = y_Adapt[sub]
            f_base_bcv = XL @ base_pls["coef"] + base_pls["intercept"]
            f_orth = XL @ orth_coef + orth_int

            tag = f"d{d}_L{L}"
            # H05: Plain bias on B-CV source
            b_plain = float(np.mean(yL - f_base_bcv))
            arms[f"H05_PlainBias_{tag}"] = {"view": best_view, "coef": base_pls["coef"], "intercept": base_pls["intercept"], "a0": b_plain, "a1": 1.0}

            # H06: Plain OLS SBC on B-CV source
            a0_sbc, a1_sbc = plain_sbc_calibration(f_base_bcv, yL)
            arms[f"H06_PlainSBC_{tag}"] = {"view": best_view, "coef": base_pls["coef"], "intercept": base_pls["intercept"], "a0": a0_sbc, "a1": a1_sbc}

            # H07: Spiking PLS
            c_sp, b_sp = fit_spiking_pls(X_B_best, y_B, XL, yL, base_pls["n_components"])
            arms[f"H07_Spiking_{tag}"] = {"view": best_view, "coef": c_sp, "intercept": b_sp, "a0": 0.0, "a1": 1.0}

            # H08: EB positive-part Stein bias ONLY (no OrthGate, no slope term)
            eb_only = sure_safegate_calibration(f_base_bcv, yL, base_pls["oof_sigma2"])
            arms[f"H08_EB_ShrinkBias_{tag}"] = {
                "view": best_view,
                "coef": base_pls["coef"],
                "intercept": base_pls["intercept"],
                "a0": eb_only["w_b"] * eb_only["r_bar"],
                "a1": 1.0,
            }

            # H09: Discrete LOO Validation-Guard Selector
            vg = fit_loo_valguard_selector(X_B_best, y_B, XL, yL, base_pls["coef"], base_pls["intercept"], base_pls["n_components"])
            arms[f"H09_ValGuard_{tag}"] = {"view": best_view, "coef": vg["coef"], "intercept": vg["intercept"], "a0": vg["a0"], "a1": vg["a1"]}

            # H10: Full Proposed SURE-SafeGate (OrthGate base + Positive-Part Stein Bias & Gated Slope)
            sg = sure_safegate_calibration(f_orth, yL, orth_sigma2)
            arms[f"H10_SURE_SafeGate_{tag}"] = {
                "view": best_view,
                "coef": orth_coef,
                "intercept": orth_int,
                "a0": sg["a0"],
                "a1": sg["a1"],
            }
            few_label_meta[tag] = {
                "valguard_choice": vg["selected"],
                "sure_w_b": sg["w_b"],
                "sure_w_s": sg["w_s"],
            }

    return {
        "best_source_view": best_view,
        "source_oof_rmse": float(np.sqrt(base_pls["oof_mse"])),
        "orth_gate": orth_gate,
        "dipls_gamma": dipls_best["gamma"],
        "arms": arms,
        "few_label_meta": few_label_meta,
    }


def predict_arm(X_raw_eval: np.ndarray, arm_dict: dict) -> np.ndarray:
    Xv = apply_view(X_raw_eval, arm_dict["view"])
    base = Xv @ arm_dict["coef"] + arm_dict["intercept"]
    return arm_dict["a0"] + arm_dict["a1"] * base
