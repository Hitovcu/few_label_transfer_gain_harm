# Method Card — Multi-Matrix Calibration Transfer Benchmark: Soft-Threshold Shrinkage, PSD-diPLS Gating, and Extra-Weighted Spiking (`Paper H`, v2.0 post-audit under `H-D2`, 2026-12-07)

Updated under Author Decision **`H-D2`** (`DECISIONS.md`) and Claude Audit `R01` (`reviews/R01_claude_2026-12-06.md`). Preserves `paper_h/`, `outputs/fit_v1/pre_scoring_lock.json` (`e82fc853`), and `outputs/score_v1/` untouched; all post-audit primary results reference `outputs/score_v2/`.

---

## 1. Companion-Paper Disclosures & Endpoint Qualification (`H-R01`, `H-R02`, `H-R07`, `H-R08`)
- **Explicit Related-Manuscript & Prior-Exposure Disclosures (`H-R02`):**
  - `F1_Corn_Instrument` and `F2_Tablet_Shootout` were external replication benchmarks in companion **Paper A**.
  - `F4_Tomato_Metabolite` (`Ibáñez et al., 2019`) was evaluated as a negative-skill check in companion **Paper B**, and **`H08_EB_ShrinkBias` directly applies/extends Paper B's variance-shrunk bias update**.
  - `F6_LUCAS_Soil` (**`400–1000 nm` VNIR only**, `4,618` European soils; `H-R08`) is drawn from `OSSL v1.3` (`ossl_soilsite_v1.3`), whose US NeoSpectra (`1350–2550 nm`) tables appear in companion **Papers F and G**. `F3_UVVis_Solution` (`concentration units unknown at source`) and `F6_LUCAS_Soil` also appear in companion **Paper I** under within-distribution SSL curves (`L = 10–140`). `F5_Cucurbit_Cultivar` (`doi:10.17632/k55b8mvs84.1`) reports SSC in `% as supplied`.
- **Source CV Fold Rule (`H-R07`):** `grouped_folds` uses `5`-fold grouped CV when unique source groups `>= 5` and `< N_B` (`F5_Cucurbit`, `F6_LUCAS`), and deterministic `5`-fold sample-level CV when source groups `< 5` (`F3_UVVis` has `3` source groups; `F4_Tomato` has `4`) or `= N_B` (`F1_Corn`, `F2_Tablet`). Recorded per task in `outputs/score_v2/task_diagnostics_and_skill_flags_v2.csv`.
- **Null Mean Baseline & Skill Qualification (`H-R01`):**
  - Across all `106` raw tasks, `16` tasks are degenerate/zero-inflated (`e.g. F3 Mesosulfuron, Diflufenican`), and `H00_BestSource_BCV` lacks target correlation skill (`within-T r² < 0.25`, including `28/30` `F4_Tomato` tasks where `median r = 0.04`) on `62/106` tasks.
  - **`H-D2` Primary Stratum (`S1_Primary_SkillQualified_r2ge025`, `n = 44` non-degenerate tasks with `within-T r²(H00) >= 0.25`):** Isolates genuine calibration-transfer tasks where `H_Null_Mean` (`ȳ_B` at `L=0`, `ȳ_L` at `L=3,5,10`) is **`+33.16%`, `+19.27%`, `+13.59%`, and `+11.35%` worse** than `H00`, alongside `S2` (`uncalibrated R²_T >= 0.25`, `n = 20`), `S3` (`F1+F2+F6`, `n = 48`), `S4` (`non-degenerate`, `n = 90`), and `S5` (`full 106` transparency table) in `stratum_gain_harm_summary_v2.csv`.

---

## 2. Corrected Theory & Competitor Fidelity (`H-R04`, `H-R05`, `H-R10`)
- **Heuristic Soft-Threshold Shrinkage (`H-R04`):** Because scalar offset $b \in \mathbb{R}^1$ has dimension $d = 1 < 3$, classical James–Stein quadratic risk dominance does **not** apply, and $\hat{\sigma}_{\text{eff}}^2$ is plugged in from pooled source OOF + $L$-probe residuals rather than minimizing exact SURE. Both `H08` and `H10` are **prespecified heuristic soft-threshold shrinkage rules** with fixed protocol hyperparameters (`φ_⊥ > 1.50`, `φ_∥/√φ_⊥ < 1`, pooling weight `2/(L+1)`, `L >= 8` slope gate, `±0.5` slope clamp, `5%` OOF tolerance). Zhao et al. (2019) is cited solely as conceptual motivation for label-shift hazards.
- **Validation of `PSD-diPLS` Variant vs Nikzad-Langerodi (2018) Eq. 11 (`H-R05`, `dipls_reference_validation_v2.json`):** `H03`/`H04` implement a trace-scaled PSD-moment `di-PLS` variant (`|eig|` covariance difference + `Δμ Δμ^T` penalty while predicting around `μ_S`). Validated across all `30` `F1_Corn + F2_Tablet` spectrometer-shift tasks against Nikzad-Langerodi (2018) Eq. 11, predictions correlate at **`median r = 0.9434`** (`mean RMSEP`: `1.4005` for `H03` vs `1.8173` for `μ_S`-centered Eq. 11 and `1.1445` for `μ_U`-target-centered Eq. 11). `H03`/`H04` are explicitly labeled **`PSD-diPLS variant`**.
- **Exact Bootstrap $p$-Values & Secondary Harm CIs (`H-R10`):** `bootstrap_contrasts_v2.json` uses exact empirical two-sided cluster-bootstrap $p$-values (`Holm-adjusted` across the `12` primary `Δ% RMSEP` contrasts); `ΔHarm>2%` intervals are labeled **unadjusted secondary endpoints**.

---

## 3. Revised Stage 6 Decisions on Primary Skill-Qualified Tasks (`n = 44`, `H-R03`)
- **KILL `H10_SURE_SafeGate` as an Improvement Over Plain `H08_EB_ShrinkBias`:** On the `44` skill-qualified tasks, `H10` (`OrthGate + shrinkage + slope gate`) provides **no accuracy gain over `H08_EB_ShrinkBias`** (`C07` at `L=3`: `+0.90% [-0.36, +2.29]`, Holm $p = 0.6488$) and **increases material harm by `+5.30 pp`** (`18.18%` vs `12.88%`).
- **ADOPT (`White-Box` with Source Spectra `X_B`): Extra-Weighted `PLS Spiking` (`H07`, Guerrero et al., 2016):** Statistically significant winner over `H08_EB_ShrinkBias` at **every budget** (`L=3`: `-29.12%` vs `-23.42%`, **`Δ = -5.69% [-9.32, -2.80]`, Holm $p = 0.0024$**; `L=5`: **`-5.85%`, Holm $p = 0.0024$**; `L=10`: **`-6.85%`, Holm $p = 0.0024$**, `6.06%` harm) and over `H_Null_Mean` (`-48.39%`, Holm $p = 0.0024$).
- **ADOPT (`Black-Box` Prediction-Only Access, No `X_B`): Soft-Threshold Bias Shrinkage (`H08_EB_ShrinkBias`):** Beats `H_Null_Mean` (`-42.69%`, Holm $p = 0.0024$) and cuts `PlainBias` (`H05`) harm from **`30.30% → 12.88%` (`-17.42 pp`)** at `L=3`, `24.24% → 11.36%` at `L=5`, and `19.70% → 6.82%` at `L=10`.
- **NARROW (`Zero-Label U`): `H04_OrthGate_diPLS_U` (`PSD-diPLS` Variant + Orthogonal Veto):** Lowers mean error vs `H00_BestSource` (`-9.37% [-16.99, -2.52]`, **Holm $p = 0.0372$**) and halves `H03` harm (`25.00% → 11.36%`, `-13.64 pp` unadjusted secondary), while still degrading `11.36%` of tasks vs leaving `H00` untouched.
