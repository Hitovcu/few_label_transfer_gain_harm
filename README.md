# Paper I reproducibility materials

Companion archive for *Leave it, re-centre it, or re-spike it? A gain–harm benchmark of few-label calibration-transfer updates for spectroscopic models*.

The archive contains the analysis source (`paper_h/`), the locked protocol (`PROTOCOL_v1.0.md`, `METHOD_CARD.md`), the pre-scoring lock (`outputs/fit_v1/pre_scoring_lock.json`), the post-audit scoring scripts (`docs/`), all scored result tables (`outputs/score_v1`, `score_v2`, `score_v3`), run receipts, the figure and audit hashes (`state/anchors.json`). The internal folder name `paper_h` is the project code name; the manuscript is tracker Paper I.

## Data (not redistributed)

No raw spectra, task arrays, per-sample predictions or fitted models are included. Obtain the six benchmark families from their sources (see `DATA_CONTRACT.md` for the files used):

- F1 corn NIR (m5, mp5, mp6): Eigenvector Research data sets, https://eigenvector.com/resources/data-sets/ (no redistribution licence stated).
- F2 IDRC 2002 shoot-out pharmaceutical tablets: Eigenvector Research data sets (no redistribution licence stated).
- F3 UV–Vis water samples: Howe (2026), Zenodo, https://doi.org/10.5281/zenodo.19324549 (CC BY 4.0).
- F4 tomato NIR: Ibáñez et al. (2019), Zenodo, https://doi.org/10.5281/zenodo.10633732 (CC BY-SA 4.0).
- F5 cucurbit Vis–NIR: Kusumiyati et al. (2021), Mendeley Data, https://doi.org/10.17632/k55b8mvs84.1 (CC BY 4.0).
- F6 LUCAS 2009 topsoil (OSSL v1.3 subset): Orgiazzi et al. (2018), https://doi.org/10.1111/ejss.12499; Safanelli et al. (2025), https://doi.org/10.1371/journal.pone.0296545. The LUCAS topsoil dataset used in this work was made available by the European Commission through the European Soil Data Centre managed by the Joint Research Centre (JRC), http://esdac.jrc.ec.europa.eu/. Use is subject to the JRC LUCAS 2009 licence (no sub-licensing).

## Environment

The local build used Python 3.9.6 with numpy 1.26.4, pandas 2.3.3, scipy 1.13.1, scikit-learn 1.6.1 and matplotlib 3.9.4.

## Recreate the analysis

Scripts use absolute default paths from the original workstation; pass the documented arguments to point them at your copies.

1. `python -m unittest paper_h.test_paper_h` (leakage, lock-tamper and synthetic sanity tests).
2. `python -m paper_h.prepare_tasks --repro-root /path/to/data --out-dir outputs/tasks_v1` (builds the 106 transfer tasks from the source files).
3. `python -m paper_h.run_paper_h` (fits every arm and writes a fresh pre-scoring lock; the archived lock documents the original run).
4. `python -m paper_h.score_paper_h` (v1 scoring), then `python docs/run_paper_h_v2_postaudit.py` and `python docs/run_paper_h_v3_postaudit.py` (post-audit scoring used in the manuscript).
5. Compare regenerated outputs with `outputs/score_v3` (primary), `outputs/score_v2` (S3 contrasts) and `outputs/score_v1` in a separate extraction.

`SHA256SUMS` lists checksums for every file in this package.
