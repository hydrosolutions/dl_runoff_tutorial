# Follow-Up Tutorial: Deep Learning for Water Quality Prediction

> **Status**: Planning
> **Created**: 2026-02-25
> **Relationship**: Follow-up to `dl_runoff_tutorial` (daily CAMELS-CH)

---

## Motivation

Predicting water quality is harder than predicting runoff: concentrations
depend on flow regime, land use, seasonality, biogeochemistry, and legacy
contamination — all interacting non-linearly. Yet water quality monitoring
is expensive and sparse (often monthly or less), making it a perfect domain
for data-driven models that can learn from multi-source data.

The recently published **CAMELS-CH-Chem** dataset extends the CAMELS-CH data
we already use with up to 40 water quality parameters for 115 Swiss
catchments, including isotopes, nutrients, major ions, and organic carbon.
This creates a natural continuation of the existing tutorial.

---

## Dataset: CAMELS-CH-Chem

**Reference**: do Nascimento, T.V.M. et al. (2025). "Swiss data quality:
augmenting CAMELS-CH with isotopes, water quality, agricultural and
atmospheric data." *Scientific Data*.
DOI: [10.1038/s41597-025-05625-1](https://www.nature.com/articles/s41597-025-05625-1)

**Data**: [Zenodo 10.5281/zenodo.16158375](https://doi.org/10.5281/zenodo.16158375)

### What's in the dataset

| Category | Variables | Resolution |
|----------|-----------|------------|
| **Continuous** | Water temperature, dissolved oxygen, pH, electrical conductivity | Hourly / daily |
| **Nutrients** | NH₄⁺, NO₂⁻, NO₃⁻, total N, dissolved reactive P, total P | (Bi)monthly |
| **Carbon** | DOC, TOC | (Bi)monthly |
| **Major ions** | Ca²⁺, Mg²⁺, Na⁺, K⁺, Cl⁻, SO₄²⁻ | (Bi)monthly |
| **Other** | Silica, total hardness, alkalinity | (Bi)monthly |
| **Isotopes** | δ¹⁸O, δ²H in stream water | (Bi)monthly |
| **Atmospheric** | Wet deposition chemistry (NO₃⁻, SO₄²⁻, Ca²⁺, pH) | Monthly |
| **Agricultural** | Fertiliser application, livestock density, crop types | Annual |
| **Hydro-meteo** | Same as CAMELS-CH (precip, temp, PET, discharge) | Daily |

- **115 catchments** in Switzerland
- **Period**: 1981–2020
- **Catchment attributes**: Extended with agricultural + atmospheric attributes

### Key advantage

We already use CAMELS-CH for runoff → this is the **same basins** with added
water quality. Students can directly connect their runoff models to WQ
prediction.

---

## Target Audience

Graduates of the daily DL runoff tutorial who want to:
- Predict water quality parameters alongside or conditional on runoff
- Work with irregularly sampled data (monthly WQ obs + daily forcing)
- Understand multi-task and multi-output deep learning
- Explore concentration-discharge (C-Q) relationships with ML

---

## Proposed Notebook Sequence (7–9 notebooks)

### NB01: Introduction to Water Quality Prediction

- Why WQ prediction matters: drinking water, ecosystems, regulation
- Traditional approaches: LOADEST, WRTDS, process-based (SWAT-WQ, HYPE)
- The data challenge: sparse observations, lab analysis lag
- What DL can offer: learning C-Q relationships from multi-source data
- Tutorial roadmap

### NB02: Exploring CAMELS-CH-Chem

- Loading the dataset (extend existing `camelsch` wrappers or new loader)
- Exploring water quality variables: distributions, seasonality, trends
- Spatial patterns: which catchments have what data?
- Data completeness analysis: heatmap of observation density
- Concentration-discharge (C-Q) plots: chemostatic vs chemodynamic behaviour
- Connecting to runoff: overlay WQ observations on hydrographs

### NB03: The Irregular Sampling Challenge

- Monthly WQ obs + daily forcing = **mixed-frequency** problem
- Approaches:
  1. **Aggregate forcing to monthly** → lose event dynamics
  2. **Interpolate WQ to daily** → introduce artefacts
  3. **Mask-based training** → train on daily, only compute loss on WQ dates
  4. **Encode observation timestamps** → let model learn sampling schedule
- Implementing each approach
- Comparison: which works best for different variables?

### NB04: Single-Target WQ Prediction (Nitrate)

- Focus on NO₃⁻ (most observations, well-studied C-Q behaviour)
- Baseline: seasonal mean, linear regression on Q
- LSTM with daily forcing → predict NO₃⁻ on observation dates
- Feature importance: which inputs drive nitrate predictions?
- Evaluation: RMSE, R², bias, seasonal decomposition
- Connection to land use (agricultural attributes)

### NB05: Multi-Output Models

- Predict multiple WQ parameters simultaneously
- **Why multi-task helps**: shared hydrological drivers, implicit regularisation
- Architecture options:
  - Shared LSTM backbone + per-variable output heads
  - Fully shared model with variable embedding
- Handling different observation frequencies per variable
- Which variables benefit from joint prediction?

### NB06: Concentration-Discharge Relationships

- Classic C-Q analysis: power-law C = aQᵇ, hysteresis loops
- Can an LSTM learn C-Q relationships implicitly?
- Extracting learned C-Q behaviour from model predictions
- Physics-informed WQ loss: penalise mass balance violations
  (load = C × Q, cumulative load should be consistent)
- Comparing DL-derived vs observed C-Q patterns

### NB07: Leveraging Isotopes and Atmospheric Data

- δ¹⁸O and δ²H as tracers of water sources and transit times
- Using isotope data as auxiliary training signal
- Atmospheric deposition as input: does adding wet deposition chemistry
  improve nutrient prediction?
- Agricultural attributes as static features
- Ablation study: which data sources contribute most?

### NB08: Temporal Trends and Non-Stationarity

- Swiss water quality has changed over decades (P reduction policies,
  agricultural intensification, climate warming)
- Can models trained on 1981–2010 predict 2011–2020?
- Detecting and adapting to trend shifts
- Connection to NB13 (non-stationarity) from the runoff tutorial
- Policy-relevant question: are nutrient reductions working?

### NB09: Practical Guide and Grand Comparison (Optional)

- Comparison table: all models trained across the tutorial
- Recommendations by variable type (continuous vs grab-sample)
- Load estimation: converting concentration predictions to loads
- Uncertainty quantification for WQ predictions
- Connecting to operational monitoring networks
- Resources for further work

---

## Key Technical Challenges (vs Runoff Prediction)

| Challenge | Runoff | Water Quality |
|-----------|--------|---------------|
| Target frequency | Daily (abundant) | Monthly or less (sparse) |
| Variables | 1 (discharge) | 10–40 (diverse) |
| Missing data | Rare | Pervasive |
| Physical constraints | Mass balance (P ≥ Q) | Load balance, non-negative conc. |
| Stationarity | Moderate | Low (policy changes, trends) |
| Spatial transfer | Well-studied (CAMELS) | Under-explored |
| Interpretability need | Medium | High (regulatory context) |

---

## Architecture Considerations

| Approach | Strength | When to use |
|----------|----------|-------------|
| **LSTM + masked loss** | Simple, proven for irregular data | Default starting point |
| **Multi-task LSTM** | Leverages cross-variable correlations | When multiple WQ targets available |
| **Temporal Fusion Transformer** | Handles mixed static + temporal inputs | With agricultural attributes |
| **Neural ODE / Latent ODE** | Natural for irregular sampling | Research frontier |
| **Graph Neural Network** | Spatial relationships between catchments | Multi-basin prediction |

---

## Technical Prerequisites

- Completion of (or familiarity with) the daily DL runoff tutorial
- Understanding of CAMELS-CH data (NB03 of runoff tutorial)
- Basic water chemistry knowledge helpful but not required
- ~2 GB disk space for CAMELS-CH-Chem

---

## Implementation Notes

- **Reuse infrastructure**: `src/data_loader.py` can be extended with a
  `load_camels_ch_chem()` function; same `Normalizer`, `create_sequences`,
  and training utilities
- **Same basins**: 115 of the 331 CAMELS-CH basins have WQ data, so
  students can directly compare their runoff models
- **Marimo notebooks**: Same format as existing tutorial

---

## Open Questions

- [ ] Should we focus on a subset of WQ variables (NO₃⁻, DOC, water temp)
      or cover the full range?
- [ ] Include a process-based WQ model as baseline (e.g., WRTDS)?
- [ ] Cover load estimation (C × Q integration) or keep focus on
      concentration prediction?
- [ ] Include spatial/regional models or keep it single-basin?
- [ ] How to handle the very sparse isotope data (useful but rare)?

---

## References

- do Nascimento, T.V.M. et al. (2025). "Swiss data quality: augmenting
  CAMELS-CH with isotopes, water quality, agricultural and atmospheric
  data." *Scientific Data*. DOI: 10.1038/s41597-025-05625-1
- Hoege, M. et al. (2023). "CAMELS-CH: hydro-meteorological time series
  and landscape attributes for 331 catchments in hydrologic Switzerland."
  *ESSD*, 15, 5755-5784.
- Hirsch, R.M. et al. (2010). "Weighted Regressions on Time, Discharge,
  and Season (WRTDS)." *JAWRA*.
- Zhi, W. et al. (2023). "Widespread deoxygenation in warming rivers."
  *Nature Climate Change*.
- Kratzert, F. et al. (2019). "Toward improved predictions in ungauged
  basins." *WRR*.
