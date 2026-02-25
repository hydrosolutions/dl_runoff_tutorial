# Implementation Plan

> **Status**: Active
> **Last Updated**: 2026-02-23
> **Current Phase**: Tutorial Content Development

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

## Current Focus: Phase 2 - Baselines & First DL Model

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

### Notebook 05: Machine Learning Baseline (XGBoost)
- [ ] Feature engineering for tabular hydrological models
- [ ] Single-basin and multi-basin XGBoost training
- [ ] Hyperparameter tuning (grid search)
- [ ] SHAP-based model interpretation
- [ ] Save predictions for grand comparison (NB14)

---

## Phase 3: Deep Learning Models

### Notebook 06: Your First LSTM from Scratch
- [ ] PyTorch basics (tensors, datasets, dataloaders)
- [ ] LSTM architecture explained with hydrological analogies
- [ ] Training loop step-by-step
- [ ] Single-basin and multi-basin training
- [ ] Comparison with XGBoost baseline (NB05)
- [ ] Save predictions for grand comparison (NB14)

### Notebook 07: Evaluation Deep Dive
- [ ] Hydrological evaluation metrics (NSE, KGE, bias, flow duration curves)
- [ ] Visualizing predictions vs observations
- [ ] High/low flow and seasonal analysis
- [ ] What did the model learn?

### Notebook 08: TFT & TiDE (Optional)
- [ ] Temporal Fusion Transformer
- [ ] TiDE (Time-series Dense Encoder)
- [ ] Attention-based architectures for hydrology

### Notebook 09: TSMixer & Mamba (Optional)
- [ ] TSMixer (channel mixing)
- [ ] Mamba (state space models)
- [ ] Efficient sequence modeling alternatives

---

## Phase 4: Physics-Informed & Beyond

### Notebook 10: Physics-Informed Deep Learning
- [ ] Mass conservation constraints
- [ ] MC-LSTM and physics-guided architectures
- [ ] Soft vs hard constraints

### Notebook 11: Probabilistic Forecasting
- [x] NSE + log-NSE multi-objective loss (low-flow improvement)
- [x] Quantile regression LSTM (prediction intervals)
- [x] Probabilistic evaluation: CRPS, reliability, sharpness, PIT histogram
- [x] Flow-regime uncertainty analysis (conditional calibration)
- [x] Save predictions for grand comparison (NB14)

### Notebook 12: Differentiable Conceptual Models (Optional)
- [ ] HBV implemented in PyTorch
- [ ] Gradient-based calibration vs evolutionary algorithms
- [ ] Hybrid differentiable models
- [ ] Pedagogical link back to NB04 (traditional HBV calibration)

### Notebook 13: Non-Stationarity
- [ ] Climate change and non-stationarity challenges
- [ ] Model robustness evaluation
- [ ] Transfer learning approaches

### Notebook 14: Grand Model Comparison
- [ ] Load predictions from all notebooks (NB04-NB13)
- [ ] Unified performance comparison
- [ ] Statistical significance testing
- [ ] Recommendations by use case

### Notebook 15: Practical Guide & Next Steps
- [ ] Checklist for applying DL to your own data
- [ ] Computational considerations
- [ ] Reproducibility best practices
- [ ] Resources and further reading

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
