# PROTOCOL v1.0 — Pre-Label Shift Decomposition & SURE Risk-Controlled Calibration Transfer (`PROTOCOL_v1.0.md`)

- **Version:** `paper_h_v1.0` (locked prior to any fit or `T` access; `2026-12-06`)
- **Design framework:** `/Users/hungpham/.claude/skills/novel-method-design/SKILL.md` (`learning_paradigms.md` §4 *Adaptation with risk control* + `loss_patterns.md` §3–4).

## 1. First-Principles Derivation of `SURE-SafeGate`
Let source training data be $(\mathbf{X}_S, \mathbf{y}_S)$ ($N_S \times p$), unlabelled target pool be $\mathbf{X}_U$ ($N_U \times p$, disjoint from $T$), and few-label target probe be $(\mathbf{X}_L, \mathbf{y}_L)$ ($L \in \{3, 5, 10\}$, nested within `AdaptPool`, disjoint from $T$).

### 1.1 Zero-Label Orthogonal-Shift Pre-Label Gate (`H04_OrthGate_diPLS`, $L = 0$)
Choose the source base representation $v^* \in \{\text{raw}, \text{SNV}\}$ minimizing 5-fold grouped OOF MSE on $\mathbf{X}_S$, yielding base predictor $f_0(\mathbf{x})$ with OOF residual variance $\hat{\sigma}_{S,\text{OOF}}^2$ and orthonormal $k$-component PLS X-loading basis $\mathbf{V}_{\parallel} \in \mathbb{R}^{p \times k}$ ($\mathbf{P}_{\perp} = \mathbf{I}_p - \mathbf{V}_{\parallel}\mathbf{V}_{\parallel}^\top$). Define two label-free shift diagnostics on $\mathbf{X}_U$:
$$\phi_{\perp} = \frac{\text{median}_{i \in U} \|(\tilde{\mathbf{x}}_{U,i} - \boldsymbol{\mu}_S)\mathbf{P}_{\perp}\|_2^2}{\max(\text{median}_{i \in S,\text{OOF}} \|(\tilde{\mathbf{x}}_{S,i} - \boldsymbol{\mu}_S)\mathbf{P}_{\perp}\|_2^2,\; 10^{-12})}, \qquad \phi_{\parallel} = \frac{|\text{mean}(f_0(\mathbf{X}_U)) - \bar{y}_S|}{\max(\text{SD}(\mathbf{y}_S),\; 10^{-8})}$$
- **Mechanism:** $\phi_{\perp} > 1.50$ indicates out-of-manifold instrument/matrix shift orthogonal to source chemical loadings, whereas large $\phi_{\parallel}$ with $\phi_{\perp} \approx 1$ indicates **on-manifold concentration-distribution shift** where blind domain-invariant alignment (`di-PLS`) provably distorts predictions (Zhao et al., 2019).
- **Analytical Zero-Label Gate:** Select `di-PLS` (fitted on $(v^*(\mathbf{X}_S), \mathbf{y}_S, v^*(\mathbf{X}_U))$) if $\phi_{\perp} > 1.50$ and $\phi_{\parallel} / \sqrt{\phi_{\perp}} < 1.0$; otherwise retain $f_0$ (`Veto`). Denote the resulting zero-label predictor $f_{\text{base}}$.

### 1.2 Positive-Part Stein / Empirical-Bayes Few-Label Risk Gate (`H10_SURE_SafeGate`, $L \in \{3, 5, 10\}$)
On the $L$ labelled probe samples, let residuals be $r_i = y_{L,i} - f_{\text{base}}(\mathbf{x}_{L,i})$ with mean $\bar{r}_L$ and sample variance $s_{r,L}^2$ ($0$ if $L=1$). Plain bias updating ($\hat{b} = \bar{r}_L$) incurs expected error $\sigma_T^2 / L$, harming transfer whenever true bias $b^2 < \sigma_T^2 / L$.
1. **Empirical-Bayes Pooled Variance Floor (prevents small-$L$ variance under-estimation):**
   $$\hat{\sigma}_{\text{eff}}^2 = \frac{L - 1}{L + 1} s_{r,L}^2 + \frac{2}{L + 1} \hat{\sigma}_{S,\text{OOF}}^2$$
2. **Positive-Part James–Stein / SURE Shrinkage Weights:**
   $$w_b = \max\!\left(0,\; 1 - \frac{\hat{\sigma}_{\text{eff}}^2 / L}{\max(\bar{r}_L^2,\; 10^{-12})}\right), \qquad w_s = \mathbb{I}(L \ge 8)\,\max\!\left(0,\; 1 - \frac{2\,\hat{\sigma}_{\text{eff}}^2}{\max(S_{zz}\hat{\delta}_{\text{OLS}}^2,\; 10^{-12})}\right)$$
   where $z_i = f_{\text{base}}(\mathbf{x}_{L,i}) - \bar{f}_L$, $S_{zz} = \sum_{i=1}^L z_i^2$, and $\hat{\delta}_{\text{OLS}} = \frac{\sum_{i=1}^L z_i (r_i - \bar{r}_L)}{\max(S_{zz}, 10^{-12})}$, clamped to $\hat{\delta}_{\text{OLS}} \in [-0.5, +0.5]$ for physical stability.
3. **Final Risk-Controlled Predictor:**
   $$\hat{y}_{\text{SURE}}(\mathbf{x}) = f_{\text{base}}(\mathbf{x}) + w_b \bar{r}_L + w_s \hat{\delta}_{\text{OLS}}\big(f_{\text{base}}(\mathbf{x}) - \bar{f}_L\big)$$
   *Exact reductions:* When $|\bar{r}_L| \le \hat{\sigma}_{\text{eff}}/\sqrt{L}$ and $L < 8$, $w_b = w_s = 0$, reducing **identically** to $f_{\text{base}}$ (`exact deadzone / zero noise injection`). As $L \to \infty$, $(w_b, w_s) \to (1, 1)$.

## 2. Ten Access-Matched Arms (`H01`–`H10`)
- **Zero-Label (`L = 0`):** `H01_KeepSource_PLS` (`raw`), `H02_KeepSource_SNV_PLS` (`SNV`), `H03_Always_diPLS` (`U` unlabelled target), `H04_OrthGate_diPLS` (proposed pre-label orthogonal gate on `U`).
- **Few-Label (`L ∈ {3, 5, 10}` × `3` draws `101, 102, 103`):**
  - `H05_Always_PlainBias`: `B`-CV best source PLS + $\bar{r}_L$.
  - `H06_Always_PlainSBC`: `B`-CV best source PLS + unshrunk OLS slope & bias on $L$.
  - `H07_Always_Spiking`: Refit PLS on `B` + upweighted $L$ target samples (`w = max(1, round(N_B / (4L)))`).
  - `H08_EB_ShrinkBias`: `B`-CV best source PLS + positive-part Stein bias $w_b \bar{r}_L$ (isolates Stein shrinkage without `OrthGate` or $w_s$).
  - `H09_ValGuard_Select`: Discrete LOO validation-guard selector on $L$ choosing `{Keep-Base, PlainBias, PlainSBC, Spiking}`.
  - `H10_SURE_SafeGate`: Proposed `OrthGate` base + positive-part Stein bias & gated slope (`§1.1 + §1.2`).

## 3. Primary Endpoints, Uncertainty, and Harm Criteria (`score_paper_h.py` Only)
Across all `106` tasks (and stratified by all `6` dataset families; averaged over `3` draws per task for `L`-arms before task-level paired bootstrap so the `106` tasks are never double-counted!):
1. **Normalized Relative `RMSEP` Change (`%` vs `KeepSource` `B`-CV baseline):** $\Delta\%_t(m) = 100 \times (\text{RMSEP}_{t,m} - \text{RMSEP}_{t,\text{base}}) / \text{RMSEP}_{t,\text{base}}$.
2. **Material Harm Rate (`Harm>2%`):** Fraction of the `106` tasks with $\Delta\%_t(m) > +2.0\%$.
3. **Tail Harm (`P95 Δ%` and `Worst Δ%`):** 95th-percentile and worst-case relative `RMSEP` degradation across the `106` tasks.
4. **Uncertainty & Multiplicity:** `5,000`-replicate paired cluster-bootstrap (`clustered by the 29 domain splits` so correlated targets on the same split stay clustered!) `95%` CIs + Holm step-down adjusted $p$-values across all prespecified contrasts (`H04 vs H03`, `H04 vs Base`, `H10 vs H05`, `H10 vs H06`, `H10 vs H07`, `H10 vs H08`, `H10 vs H09` at `L = 3, 5, 10`).
