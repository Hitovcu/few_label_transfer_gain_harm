# DATA CONTRACT — Paper H (`DATA_CONTRACT.md`, v1.0)

## 1. Read-Only Benchmark Families (`6` Physical Matrices, `106` Directed Shift Tasks)
All source files are read-only on local disk:

| Family ID | Source File (Read-Only) | Modality & Bands | Samples & Independent Unit | Shift Mechanism & Directed Domains | Assays (`Targets`) | Tasks |
|---|---|---|---:|---|---|---:|
| `F1_Corn_Instrument` | `Repro/data_external/paired_instrument_benchmarks/corn/corn.mat` | NIR (`700` bands, `1100–2498 nm`) | `80` physical corn samples (`40 B / 15 Adapt / 25 T`) | Paired spectrometer shift across `m5`, `mp5`, `mp6` (`6` directed pairs) | `Moisture`, `Oil`, `Protein`, `Starch` (`wt.%`) | `24` |
| `F2_Tablet_Shootout` | `Repro/data_external/paired_instrument_benchmarks/shootout2002/nir_shootout_2002.mat` | NIR (`650` bands, `600–1898 nm`) | `655` tablets (`155 B / 40 Adapt / 460 T`, official split) | Paired spectrometer shift `Spec1 ↔ Spec2` (`2` directed pairs) | `Weight` (`mg`), `Hardness` (`kp`), `Assay` (`mg`) | `6` |
| `F3_UVVis_Solution` | `Repro/wa_ms_mamba/data/uvvis_chemical.npz` | UV–Vis (`256` bands) | `726` solution samples across `4` groups (`30 Adapt`, rest `T`) | Leave-one-matrix-group-out (`4` target groups) | `Bromide`, `Fluopyram`, `Diflufenican`, `Mesosulfuron` (source-native conc.) | `16` |
| `F4_Tomato_Metabolite` | `Repro/wa_ms_mamba/data/tomato_ibanez.npz` | VIS–NIR (`256` bands) | `646` fruit across `5` batch/cultivar groups (`30 Adapt`, rest `T`) | Leave-one-group-out (`5` target groups) | `SSC` (`°Brix`), `Malic`, `Citric`, `Glutamic`, `Fructose`, `Glucose` (`g/kg`) | `30` |
| `F5_Cucurbit_Cultivar` | `Repro/wa_ms_mamba/data/cucurbitaceae.npz` | VIS–NIR (`256` bands) | `300` fruit across `6` groups of `50` (`15 Adapt / 35 T`) | Leave-one-group-out (`6` target groups) | `Water content` (`%`), `SSC` (`%`) | `12` |
| `F6_LUCAS_Soil` | `Repro/wa_ms_mamba/data/lucas4800.npz` | VIS–NIR (`256` bands) | `4,618` European soils across `6` macro-groups (`30 Adapt / ~740 T`) | Leave-one-macro-group-out (`6` target groups) | `OC` (`wt.%`), `Clay` (`wt.%`), `pH` (`index`) | `18` |

**Total:** **`106` held-out transfer tasks** (`29` domain pairs/splits × `2–6` chemical/physical properties per domain).

## 2. Partition & Information-Boundary Rules
1. **Strict physical-sample / ID disjointness:** Within every one of the `29` domain splits, unique sample `ids` in `B` (source training), `AdaptPool` (target domain adaptation pool: `U` unlabelled spectra + nested `L ∈ {3, 5, 10}` across `3` deterministic draws `101, 102, 103`), and `T` (held-out target evaluation) are **100% mutually disjoint**.
2. **Sealed `T` isolation:** `T` files (`T.npz`) are never opened by `run_paper_h.py`. `pre_scoring_lock.json` is written before `score_paper_h.py` evaluates `T`.
