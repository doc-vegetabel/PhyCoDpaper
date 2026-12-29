# PhyCoD: Learning the Nonlinear Dynamics of Wind Turbine Blades with a Linear Solver

Official PyTorch implementation, reproducible benchmark scripts, structural blade configurations, and *Nature Communications* Source Data for:

> **Learning the nonlinear dynamics of wind turbine blades with a linear solver**
> Linghao Gao, Mingyue Liu*, Shenglong Zhu, Longfei Xiao, Jianing Guo, Yuting Sun, Rui Sheng, Fenghua Ling & Haobo Li*

- **Code Repository**: https://github.com/doc-vegetabel/PhyCoDpaper
- **Frozen Checkpoints, BeamDyn Inputs & Datasets (Zenodo)**: https://doi.org/10.5281/zenodo.25708983

---

## Repository Structure

```text
PhyCoD/
├── configs/
│   ├── blades/                              # 49-station structural CSVs (NREL 5-MW, IEA 10/15/22-MW)
│   ├── training_protocol_nrel5mw.json       # Runtime 240-epoch NREL 5-MW protocol (kappa_y = 0.952)
│   ├── splits_manifest_nrel5mw.csv          # All 216 NREL cases with exact F_raw load_sha256 & peak forces
│   ├── splits_manifest_iea_cross_blade.csv  # All 120 IEA 10/15/22-MW train/val/test cases with load_sha256
│   └── screening500_manifest.csv            # 500-case engineering screening benchmark manifest (seed 20261225)
├── source_data/
│   ├── Source_Data.xlsx                     # Multi-sheet Nature Communications Source Data (14 data sheets + 1 index = 15 total)
│   └── csv/                                 # Exact CSV mirrors of every sheet in Source_Data.xlsx
├── src/
│   ├── student/                             # Differentiable 288-DOF Euler-Bernoulli Newmark solver & PhyCoD encoder
│   ├── teacher/                             # OpenFAST-BeamDyn adapter & 6-DOF response parsers
│   └── identification/                      # Analytical stiffness-template construction
└── scripts/
    ├── verify_splits_no_leakage.py          # Zero-leakage (ID + load_sha256) & Source_Data cell-by-cell verifier
    ├── data_generation/                     # Load generators, OpenFAST-BeamDyn runner, EB baseline runner
    ├── benchmarks/                          # Training, cross-blade transfer, attribution, 5-gamma & 500-case screening
    └── plotting/                            # Publication figure generation scripts
```

---

## Environment Setup

Validated environment: **Python 3.11**, **PyTorch 2.7.0+cu118** (recommended for exact causal FFT spectral parity), **NumPy >= 1.26**, **SciPy >= 1.11**, **Pandas >= 2.1**, **Matplotlib >= 3.8**, **openpyxl >= 3.1**.

```bash
pip install -r requirements.txt
```

For OpenFAST--BeamDyn trajectory regeneration, install **OpenFAST v5.0.0** (`beamdyn_driver`) and set:

```bash
export BEAMDYN_EXE=/path/to/beamdyn_driver
```

---

## Data Splits, Transparency Notes & Quick Verification

- **Strict NREL 5-MW development/test separation**: `train_140` (140), `val_31` (31), and `test_main31` (31) have **202/202 mutually distinct `case_id` and exact `F_raw` array `load_sha256` fingerprints** (zero overlap). Eighteen legacy generator filenames inside `train_140` carry historical `*_test_*_holdout_*` or `*_valid_*_holdout_*` batch suffixes; all 18 belong strictly to `train_140` and have zero overlap in ID or load array with `val_31` or `test_main31`.
- **Evaluation-side reuses, exploratory timeline & provenance tags (non-leakage)**: The 5 extended 20-s continuation cases (`test_cont20s`) deliberately reuse 5 test load IDs from `test_main31` (see `parent_case_id` column in `configs/splits_manifest_nrel5mw.csv`). The 10 structured `highamp_20261116_*` sweeps in `test_main31` and the 9 exploratory IEC category A aerodynamic replay cases (`test_aero9_iecA`, whose Category-A scope across 8.0, 11.4, and 16.0 m/s was adopted post-freeze after reviewing preliminary prescribed-load and earlier aerodynamic comparisons) were evaluated strictly after all NREL 5-MW model weights, schedules, and checkpoints were frozen (zero retraining or checkpoint re-selection; subset breakdowns and worst-case 16.0 m/s edgewise degradation are reported directly in Supplementary Note 2 and Supplementary Table 3). Original provenance columns preserved in `metrics/nrel5mw_core/main31/all_case_metrics.csv` (`assessment_role = internal_revised_exploratory_assessment`) and per-case JSON records (`post_hoc_exploratory_high_amplitude_sweep`) are retained verbatim for audit transparency.
- **IEA 10/15/22-MW separation & order-independent spectral caching**: `configs/splits_manifest_iea_cross_blade.csv` documents all 120 cross-blade development and test cases (`iea10mw` test20; `iea15mw` and `iea22mw` train24 / valid6 / test20) with exact `load_sha256` verification (zero overlap within or across blades). All cross-blade training and evaluation scripts bind cached causal load-spectral features explicitly by `(blade_id, split, case_id, load_sha256, feature_config, feature_sha256)` via `scripts/benchmarks/spectral_cache_utils.py`.

Run the standalone integrity & zero-leakage verification (requires only `numpy`, `pandas`, `openpyxl`):

```bash
python scripts/verify_splits_no_leakage.py
```

---

## Reproducing Paper Results with Zenodo Archives

Reproducibility commands are grouped by required Zenodo archives from https://doi.org/10.5281/zenodo.25708983 (extract Archives 02--05 directly into the `PhyCoD/` repository root so `checkpoints/`, `metrics/`, `beamdyn_inputs/`, and `trajectories_*/` sit alongside `configs/` and `scripts/`):

1. **Archive 01 only** (CPU-only; requires `numpy`, `pandas`, `openpyxl`):
   ```bash
   python scripts/verify_splits_no_leakage.py
   ```
2. **Archives 01 + 03** (CPU-only; verifies 120/120 IEA load hashes, 500-case screening analytics, undamped control audit, and Fig. 8 generation):
   ```bash
   python scripts/benchmarks/reproduce_frozen_evaluation.py --mode loads
   python scripts/plotting/plot_fig_8_screening.py
   python scripts/benchmarks/run_damping_decoupling_check.py --mode audit_only
   python scripts/benchmarks/run_engineering_screening_500.py --stage analyze
   ```
3. **Archives 01--05 frozen-checkpoint evaluation replay** (CPU or CUDA GPU with PyTorch 2.7.0+cu118; replays frozen PhyCoD checkpoints on NREL 20-s continuation, unified 12-digit `ES20.12E3` IEA 15-MW `gamma=+1.0`, and IEA 22-MW against Archive 03 tables):
   ```bash
   python scripts/benchmarks/reproduce_frozen_evaluation.py --mode all --seed 20240517 --device cpu
   ```
4. **Full retraining & OpenFAST regeneration prerequisites**:
   Full from-scratch retraining of NREL 5-MW (`reproduce_phycod_training.py`, `finalize_and_verify_nrel5mw.py`, `140` train / `31` val trajectories), IEA 15/22-MW few-shot/from-scratch adaptation (`24` train / `6` val), the 5-level `gamma` intervention (`220` `ES20.12E3` BeamDyn runs), and the 500-case screening benchmark requires an external installation of **OpenFAST v5.0.0** (`BEAMDYN_EXE`), official open-source reference blade structural input decks (NREL 5-MW and IEA Wind 10/15/22-MW), the external NREL 5-MW development trajectory bundle, and CUDA PyTorch (`pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu118`). Training scripts (`run_iea15mw_fewshot.py`, `run_iea15mw_from_scratch.py`, `run_sectional_coupling_intervention.py`) isolate all outputs and summaries cleanly under `--output-dir <fresh_dir>` and never silently skip runs unless `--resume` is explicitly passed.

---

## License

- Source code: **MIT License** (see `LICENSE`).
- Datasets, BeamDyn input decks, and Source Data: **CC BY 4.0**.
