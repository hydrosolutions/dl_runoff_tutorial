# Implementation Plan

> **Status**: Active
> **Last Updated**: 2026-02-25
> **Current Phase**: Phase 5 Polish (all review gaps filled)

This document tracks the implementation plan for the Deep Learning Runoff Tutorial project. Update this file as tasks are completed or new requirements emerge.

---

## Project Vision

### Target Audience
Hydrologists with:
- Strong process understanding of hydrological systems
- Experience with traditional methods (regression, ARIMA, conceptual/distributed models)
- Curiosity about deep learning but limited ML/DL experience
- Want practical, hands-on introduction—not just theory

### Core Questions We Answer
1. What is deep learning and why the hype in hydrology?
2. Which DL architectures are suited for hydrological prediction and why?
3. How do DL models compare to methods hydrologists already know?
4. How do I actually train and evaluate a DL model on real data?

### Dataset
**CAMELS-CH (Switzerland)** - Public large-sample hydrology dataset
- Standardized catchment attributes
- Meteorological forcing data
- Observed streamflow
- Well-documented and peer-reviewed

---

## Current Focus: Remaining Content Gaps + Phase 5 Polish

> Phase 0 src/ fixes are **complete** (2026-02-25). All 15 notebooks are
> implemented and runnable. The remaining work is minor content additions
> (marked **(Review)** in the notebook sections below) and Phase 5 polish.

---

## Phase 0: Review Fixes (src/ bugs & project hygiene)

These are code-level issues in `src/` and project configuration that should be
resolved **before** continuing notebook development, because downstream
notebooks depend on correct behaviour here.

### src/data_loader.py
- [x] **Fix `Normalizer` log-transform applying to all features.** Added
      `log_columns` parameter to select which columns get log-transformed.
      Backward-compatible: `log_columns=None` still logs everything.
- [x] **Add `forecast_horizon` parameter to `create_sequences()`.** Users
      can now generate 1-day, 3-day, or 7-day ahead targets.  Default 0.
- [x] **Document API hardcoded constant.** Added `api_decay` parameter with
      docstring explaining its relation to recession constants.

### src/evaluation.py
- [x] **Fix dead code in `_evaluate_per_basin()`.** Basins with <2 data
      points now return NaN-filled metrics instead of crashing.
- [x] **Add per-basin-then-aggregate option to `compare_models()`.** New
      `aggregate` parameter: `"median_of_basins"` (default) or `"pooled"`.
- [x] **Fix `best_model_per_basin()` for error metrics.** Now uses `idxmin`
      for RMSE, MAE, PBIAS, peak error, water balance error, and FDC errors.

### src/models.py
- [x] **Add optional dropout to `LSTMRunoffModel`.** New `dropout` parameter
      (default 0.0). Applied between LSTM layers and before FC output.
- [x] **Remove hardcoded hidden dim in `MambaForecaster` output head.** New
      `head_hidden` parameter, defaults to `d_model`.

### src/training.py
- [x] **Document `PhysicsInformedLoss` / training loop mismatch.** Added
      docstring note to `train_epoch()` explaining that PhysicsInformedLoss
      needs a custom training loop (see NB10 for example).

### src/visualization.py
- [x] **Remove `plot_spatial_runoff()` stub.** Was a placeholder with no
      implementation. Removed to avoid confusing tutorial users.

### Project / Engineering
- [x] **Remove `serena` entirely.** Removed from `pyproject.toml`,
      `.vscode-mcp.json`, `CLAUDE.md`, and `README.md`.
- [x] **Fix README: "serena for data analysis" wording.** Removed from
      learning objectives.
- [x] **Add unit tests for `src/`.** Created `tests/` directory with 75
      passing tests across `test_metrics.py`, `test_data_loader.py`, and
      `test_evaluation.py`.
- [x] **Verify `.gitignore` covers runtime dirs.** Confirmed: `data/`,
      `models/saved/`, `outputs/`, `.venv/` all covered.
- [ ] **Add tutorial completion status to README.** Be transparent that
      some notebooks have minor content gaps (see notebook status below).

---

## Phase 1 (complete): Foundations

### Notebook 01: Introduction & Motivation ✅
- [x] Why deep learning for hydrology? (recent breakthroughs, Kratzert et al.)
- [x] The "unreasonable effectiveness" debate
- [x] What DL can and cannot do (limitations, interpretability challenges)
- [x] Tutorial roadmap and learning objectives
- [x] Setup verification (imports, GPU check if available)
- [x] DL-to-hydrology concept mapping table
- [x] Key papers timeline (2018-2024)
- [x] References and further reading

### Notebook 02: From Regression to Neural Networks ✅
- [x] Mental model: From regression to neural networks
  - Linear regression → single neuron (with visualization)
  - Multiple regression → multiple inputs
  - Adding non-linearity → activation functions (ReLU, sigmoid, tanh)
- [x] Demonstration of non-linear fitting with simple NN
- [x] Comparison table: Traditional vs DL approaches
- [x] Training = Calibration analogy (loss curves, parameter convergence)
- [x] LSTM introduction: Memory in neural networks
  - Cell state ↔ catchment storage
  - Gates ↔ hydrological fluxes
- [x] Key DL concepts for hydrologists with analogies
- [x] Interactive visualizations with synthetic data

### Notebook 03: Data Preparation (CAMELS-CH) ✅
- [x] Introduction to CAMELS datasets (history, variants)
- [x] Download/load CAMELS-CH data (via `camelsch` package)
- [x] Explore catchment attributes
- [x] Visualize forcing data and streamflow
- [x] Data quality checks
- [x] Train/validation/test split strategies for hydrology
- [x] Normalization and preprocessing
- [x] **(Review)** Add discussion of missing SWE (~44% missing) and why it
      matters for alpine catchments where snowmelt dominates the hydrograph.
- [x] **(Review)** Add note that PET is from PREVAH simulation, not direct
      observations.

### Notebook 04: Conceptual Model Baseline (HBV-Light) ✅
- [x] Why conceptual models are the proper DL baseline (Kratzert et al. 2019)
- [x] HBV-Light architecture overview (14 parameters, 4 routines)
- [x] Data loading with synthetic fallback (same pattern as NB05)
- [x] CAMELS-CH → pydrology `ForcingData` mapping
- [x] Single-basin calibration with evolutionary algorithm
- [x] Calibration diagnostics (parameter vs bounds visualization)
- [x] Evaluation on train/val/test with standard metrics
- [x] 2x2 hydrograph plots (val/test time series + scatter)
- [x] Internal state visualization (snow, soil moisture, reservoirs)
- [x] Multi-basin calibration (per-basin, no cross-basin learning)
- [x] Per-basin performance comparison (NSE/KGE bar charts)
- [x] Parameter variability heatmap across basins
- [x] Brief GR6J-CemaNeige comparison (optional)
- [x] Save predictions in standard parquet format for NB14
- [x] Pedagogical arc: traditional calibration → differentiable calibration (NB12)

---

## Phase 2: Baselines ✅

### Notebook 05: Machine Learning Baseline (XGBoost) ✅
- [x] Feature engineering for tabular hydrological models
- [x] Single-basin and multi-basin XGBoost training
- [x] Hyperparameter tuning (grid search)
- [x] SHAP-based model interpretation
- [x] Save predictions for grand comparison (NB14)

---

## Phase 3: Deep Learning Models ✅

### Notebook 06: Your First LSTM from Scratch ✅
- [x] PyTorch basics (tensors, datasets, dataloaders)
- [x] LSTM architecture explained with hydrological analogies
- [x] Training loop step-by-step
- [x] Single-basin and multi-basin training
- [x] Comparison with XGBoost baseline (NB05)
- [x] Save predictions for grand comparison (NB14)
- [x] **(Review)** Demonstrate dropout effect and regularisation guidance.
- [x] **(Review)** Mention data augmentation (noise injection, multi-basin
      training) as regularisation techniques.

### Notebook 07: Evaluation Deep Dive ✅
- [x] Hydrological evaluation metrics (NSE, KGE, bias, flow duration curves)
- [x] Visualizing predictions vs observations
- [x] High/low flow and seasonal analysis
- [x] What did the model learn?
- [x] **(Review)** Add section on rating curve uncertainty and its implications
      for evaluation metrics.

### Notebook 08: TFT & TiDE (Optional) ✅
- [x] Temporal Fusion Transformer
- [x] TiDE (Time-series Dense Encoder)
- [x] Attention-based architectures for hydrology

### Notebook 09: TSMixer & Mamba (Optional) ✅
- [x] TSMixer (channel mixing)
- [x] Mamba (state space models)
- [x] Efficient sequence modeling alternatives

---

## Phase 4: Physics-Informed & Beyond ✅

### Notebook 10: Physics-Informed Deep Learning ✅
- [x] Mass conservation constraints
- [x] MC-LSTM and physics-guided architectures
- [x] Soft vs hard constraints
- [x] Custom training loop passes precipitation to `PhysicsInformedLoss`

### Notebook 11: Probabilistic Forecasting ✅
- [x] NSE + log-NSE multi-objective loss (low-flow improvement)
- [x] Quantile regression LSTM (prediction intervals)
- [x] Probabilistic evaluation: CRPS, reliability, sharpness, PIT histogram
- [x] Flow-regime uncertainty analysis (conditional calibration)
- [x] Save predictions for grand comparison (NB14)

### Notebook 12: Differentiable Conceptual Models (Optional) ✅
- [x] HBV implemented in PyTorch
- [x] Gradient-based calibration vs evolutionary algorithms
- [x] Hybrid differentiable models
- [x] Pedagogical link back to NB04 (traditional HBV calibration)

### Notebook 13: Non-Stationarity ✅
- [x] Climate change and non-stationarity challenges
- [x] Model robustness evaluation
- [x] Transfer learning approaches

### Notebook 14: Grand Model Comparison ✅
- [x] Load predictions from all notebooks (NB04-NB13)
- [x] Unified performance comparison
- [x] Statistical significance testing
- [x] Recommendations by use case

### Notebook 15: Practical Guide & Next Steps ✅
- [x] Checklist for applying DL to your own data
- [x] Computational considerations (present but brief)
- [x] Reproducibility best practices (present but brief)
- [x] Resources and further reading
- [x] **(Review)** Expand computational guidance (CPU vs GPU, memory management,
      mixed precision) and reproducibility checklist (phase-by-phase audit).

---

## Appendix Notebooks: External Forcing Data

> **Location**: `notebooks/A1_era5land_forcing.py`, `notebooks/A2_meteoswiss_open_data.py`
> **Status**: Planned — implement after core NB01–15 are stable
> **Rationale**: The core tutorial uses CAMELS-CH (MeteoSwiss-based) forcing
> out of the box. These appendix notebooks teach users how to obtain their
> own forcing data — ERA5-Land for global applicability, MeteoSwiss for
> Swiss high-resolution work. Both use the same basins and models as the
> core tutorial for direct comparison.

### Notebook A1: ERA5-Land Forcing (`A1_era5land_forcing.py`)
- [ ] Introduction: why external forcing? (new basins, other countries, operational use)
- [ ] CDS API setup (account registration, `.cdsapirc`, `cdsapi` package)
- [ ] Download ERA5-Land for a CAMELS-CH basin (P, T, SWE, soil moisture, radiation, wind)
- [ ] Spatial extraction: catchment-averaged forcing from gridded data (~9 km)
- [ ] Compare ERA5-Land vs CAMELS-CH (MeteoSwiss) forcing for same basin
- [ ] Train LSTM on ERA5 inputs, evaluate vs MeteoSwiss-trained model
- [ ] Discussion: reanalysis biases, resolution trade-offs
- [ ] Guide for applying to any basin worldwide

### Notebook A2: MeteoSwiss Open Data (`A2_meteoswiss_open_data.py`)
- [ ] MeteoSwiss Open Data Platform overview (opened 2024)
- [ ] API access and data download
- [ ] Gridded products: RhiresD (1 km daily P), TabsD/TminD/TmaxD (2 km daily T)
- [ ] Spatial extraction for CAMELS-CH catchments
- [ ] Compare with CAMELS-CH packaged data (same upstream source, different processing)
- [ ] Demonstrate extraction for arbitrary Swiss catchments (beyond CAMELS-CH)
- [ ] When to use MeteoSwiss vs ERA5-Land (resolution, coverage, latency)

---

## Phase 5: Polish & Distribution

### Documentation
- [ ] Complete README with clear instructions
- [ ] Add inline documentation to all notebooks
- [ ] Create "quick start" guide

### JupyterHub Compatibility (Deferred)
- [ ] Export script for `.ipynb` conversion
- [ ] ipykernel registration
- [ ] JupyterHub-specific instructions

### Final Review
- [ ] Test full tutorial flow
- [ ] Review for pedagogical clarity
- [ ] Check all code runs without errors
- [ ] Gather feedback from target audience

---

## Completed Tasks

### 2025-11-29
- NB01 (Introduction & Motivation) — complete
- NB02 (From Regression to Neural Networks) — complete

### 2026-02-23
- NB03 (Data Preparation) — complete
- NB04 (Conceptual Model Baseline) — created with HBV-Light + GR6J-CemaNeige
- Notebooks renumbered: old NB04-NB13 → NB05-NB15
- NB05 (XGBoost) reframed as ML baseline (was "the" baseline)
- Cross-references updated across all 15 notebooks
- `pydrology` dependency added to `pyproject.toml`

### 2026-02-25
- **Phase 0 (Review Fixes)** — all src/ bugs fixed, tests added:
  - `Normalizer` now supports selective `log_columns`
  - `create_sequences()` has `forecast_horizon` parameter
  - `create_tabular_features()` has `api_decay` parameter
  - `_evaluate_per_basin()` returns NaN for basins with <2 points
  - `compare_models()` defaults to `"median_of_basins"` aggregation
  - `best_model_per_basin()` handles error metrics correctly
  - `LSTMRunoffModel` has optional `dropout` parameter
  - `MambaForecaster` has configurable `head_hidden` dimension
  - `train_epoch()` docstring documents PhysicsInformedLoss mismatch
  - `plot_spatial_runoff()` stub removed
  - `serena` removed from project entirely
  - 75 unit tests added (all passing)
- **Notebook verification**: all 15 notebooks confirmed implemented and
  runnable. Remaining content gaps are minor (SWE discussion, rating curve
  uncertainty, dropout demo, computational guidance).

---

## Notes & Decisions

### 2025-11-29
- **Target audience clarified**: Hydrologists with process understanding, new to DL
- **Dataset choice**: CAMELS-CH (Switzerland) - public, well-documented
- **Pedagogical approach**: Bridge from known methods (regression, conceptual models) to DL
- **JupyterHub compatibility deferred**: Focus on content first
- **Primary format**: marimo notebooks (better for version control)

### 2026-02-23
- **camelsch package adopted**: Replaced ~320 lines of custom CSV-parsing code in `src/data_loader.py` with thin wrappers around the [`camelsch`](https://github.com/hydrosolutions/camelsch) package (v0.1.0). The package handles download, attribute loading, and time series loading. NB03 now uses `camelsch` directly for exploration (`list_basins`, `list_variables`). The `src/data_loader` wrappers remain for backward compatibility with NB04+.
- **pydrology adopted for NB04**: Using [`pydrology`](https://github.com/CooperBigFoot/pydrology) (Rust-backed, installed from git) for HBV-Light and GR6J-CemaNeige calibration. Lumped models are standard for CAMELS benchmarks (Kratzert et al. 2019). NB04 includes `HAS_PYDROLOGY` flag with synthetic fallback for environments where Rust toolchain is unavailable.
- **Conceptual model as primary baseline**: HBV-Light (14 params) chosen over GR4J because it creates a pedagogical arc to NB12 (differentiable HBV in PyTorch). GR6J-CemaNeige included as brief optional comparison.
- **Tutorial restructured to 15 notebooks**: Inserted NB04 (Conceptual Model Baseline) before XGBoost. Reframed XGBoost as "ML baseline" rather than "the scientific baseline." The fundamental question is now "Can DL outperform traditional hydrological models?" not just "Can DL beat tabular ML?"

### 2026-02-25
- **Meteorological forcing audit**: P, T (mean/min/max), PET are already used via
  CAMELS-CH. SWE is available but ~44% missing — skip it as input feature.
- **External forcing data strategy (Option 4)**:
  - CAMELS-CH remains the default (works out of the box, no API needed)
  - **Appendix A1** (`notebooks/A1_era5land_forcing.py`): ERA5-Land via CDS API —
    globally transferable, teaches operational data access for any basin worldwide.
  - **Appendix A2** (`notebooks/A2_meteoswiss_open_data.py`): MeteoSwiss Open Data
    Platform (opened 2024) — Swiss high-quality gridded products (RhiresD 1 km P,
    TabsD/TminD/TmaxD 2 km T). For Swiss users and personal learning.
  - Both live in `notebooks/` alongside the core NB01–15. The `A` prefix sorts
    them after NB15 and visually distinguishes them as supplementary.
- **Follow-up tutorial plans created**: Sub-daily flood forecasting
  (`planning/SUBDAILY_FORECASTING_PLAN.md`) and water quality prediction
  (`planning/WATER_QUALITY_PLAN.md`).

### 2026-02-25 (Project Review)
- **Full project review** conducted from hydrology + ML specialist perspective.
  Findings tracked as Phase 0 (src/ fixes) and inline **(Review)** items in
  notebook phases.
- **Key src/ bugs identified**:
  - `Normalizer.log_zscore` applies log to all features including temperature
  - `compare_models()` pools metrics instead of median-of-basins (Kratzert standard)
  - `best_model_per_basin()` broken for error metrics (RMSE, MAE)
  - `_evaluate_per_basin()` dead code branch
  - `PhysicsInformedLoss` signature incompatible with `train_epoch()`
  - `plot_spatial_runoff()` is a stub
- **Key content gaps identified**:
  - No SWE/snow discussion for alpine catchments
  - No rating curve uncertainty discussion
  - No lead-time / forecast horizon support
  - No unit tests
  - `serena` misclassified as runtime dependency
- **Decision**: Fix Phase 0 items before writing new notebooks to avoid
  propagating bugs into tutorial content.
- **Pre-commit checklist** added to CLAUDE.md to keep this plan up to date.

### Key Analogies to Use
- Loss function ↔ Objective function in calibration
- Neural network layers ↔ Sequential model components
- LSTM cell state ↔ Catchment storage
- Backpropagation ↔ Automatic sensitivity-based calibration
- Overfitting ↔ Over-calibration to specific events
- HBV parameters ↔ Neural network weights (NB04 → NB12 arc)

### Resources to Reference
- Kratzert et al. (2018) - "Rainfall-runoff modelling using LSTM"
- Kratzert et al. (2019) - "Towards learning universal, regional, and local hydrological behaviors"
- Nearing et al. (2021) - "What role does hydrology play in ML?"
- Bergstrom (1995) - "The HBV model"
- CAMELS-CH documentation
- NeuralHydrology library (for advanced users)
- pydrology library (for conceptual model calibration)

---

## How to Update This Plan

1. Mark tasks complete with `[x]` when done
2. Move completed sections to "Completed Tasks" with date
3. Add new phases/tasks as project scope evolves
4. Document key decisions in "Notes & Decisions"
