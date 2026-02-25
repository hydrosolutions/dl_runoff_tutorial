# Follow-Up Tutorial: Sub-Daily Flood Forecasting with Deep Learning

> **Status**: Planning
> **Created**: 2026-02-25
> **Relationship**: Follow-up to `dl_runoff_tutorial` (daily CAMELS-CH)

---

## Motivation

Daily forecasting misses the dynamics that matter most for flood warning:
hydrograph peaks, time-to-peak, and rapid recession. Moving to hourly (or
sub-hourly) resolution unlocks operational flood forecasting, urban hydrology,
and dam safety applications — but introduces new challenges for deep learning
models: longer sequences, higher noise, and much larger datasets.

This tutorial bridges the gap between the daily CAMELS-CH tutorial and
real-world operational forecasting.

---

## Target Audience

Graduates of the daily DL runoff tutorial who want to:
- Move from research benchmarks to operational forecasting
- Work with hourly / 15-min data
- Understand the new modelling challenges at sub-daily resolution

---

## Available Datasets

| Dataset | Region | Resolution | Basins | Period | Access |
|---------|--------|------------|--------|--------|--------|
| **Hourly CAMELS-US + NLDAS** | 516 US basins | Hourly discharge + hourly forcing | 516 | ~1980–2014 | neuralhydrology GitHub |
| **CAMELSH** | CONUS | 15-min to hourly streamflow | 9,008 | 1979–2024 | [Nature Scientific Data](https://www.nature.com/articles/s41597-025-05612-6) |
| **CAMELS-GB v2 / EIDC** | 671 GB catchments | Hourly flow + rainfall | 671 | 1990–2022 | EIDC |
| **CAMELS-DE** | 1,582 German gauges | Sub-daily discharge | 1,582 | up to 1951–2020 | camels-de |

**Primary recommendation**: Start with **Hourly CAMELS-US** (best documented,
existing NeuralHydrology benchmarks) and optionally show **CAMELSH** for scale.

---

## Proposed Notebook Sequence (6–8 notebooks)

### NB01: Why Sub-Daily? Motivation and Challenges

- What daily models miss: peak timing, flashy catchments, urban hydrology
- The computational challenge: 365 days → 8,760 hours (24x more steps)
- Sequence length trade-offs: 30 days × 24 hours = 720 steps
- Memory and training time implications
- Dataset overview and selection

### NB02: Data Loading and Exploration

- Download hourly CAMELS-US (or CAMELSH) data
- Compare hourly vs daily hydrographs for the same basin
- Temporal patterns at sub-daily scale: diurnal cycles, event dynamics
- Data quality: gaps, sensor artefacts, timestamp alignment
- Aggregation experiments: what information is lost going daily → hourly?

### NB03: Preprocessing for Sub-Daily Data

- Handling missing hours (interpolation vs masking)
- Normalization strategies (per-basin, per-variable)
- Sequence design: how long a lookback at hourly resolution?
  - 7 days × 24h = 168 steps (event scale)
  - 30 days × 24h = 720 steps (soil moisture memory)
  - Trade-off: memory vs context
- Multi-scale input: pass daily summaries alongside hourly detail
- Train/val/test split: respect event boundaries

### NB04: Baseline LSTM at Hourly Resolution

- Adapt the daily LSTM from the first tutorial
- Training challenges: gradient issues with very long sequences
- Truncated backpropagation through time (TBPTT)
- Results: compare hourly NSE, peak timing error, peak magnitude error
- Discussion: where does the hourly LSTM struggle?

### NB05: Efficient Architectures for Long Sequences

- **Why attention is expensive at hourly scale**: 720² = 518,400 pairs
- Architectures that scale linearly:
  - **Mamba / S4**: natural fit (SSM recurrence), already taught in daily tutorial
  - **TSMixer at hourly resolution**: time-mixing across 720 steps
  - **Temporal Convolutional Networks (TCN)**: dilated causal convolutions
- Training and comparison on same basins
- Timing benchmarks: wall-clock training time per epoch

### NB06: Multi-Scale and Hierarchical Models

- **Dual-resolution input**: daily context (365d) + hourly detail (168h)
- **Hierarchical LSTM**: slow LSTM on daily, fast LSTM on hourly with
  coupling (inspired by NeuralHydrology's multi-timescale approach)
- **Downscaling approach**: predict daily, then disaggregate to hourly
- Comparison: which strategy works best and when?

### NB07: Evaluation for Flood Forecasting

- Metrics beyond NSE:
  - **Peak timing error** (hours to observed peak)
  - **Peak magnitude error** (% error on Qmax)
  - **Rising/falling limb RMSE** (separate)
  - **Flashiness index** correlation
  - **Threshold exceedance detection** (hit rate, false alarm rate)
- Event-based evaluation: extract flood events, score individually
- Flow duration curves at hourly resolution
- Comparison with daily model (upsampled) to quantify the gain

### NB08: Practical Considerations and Deployment (Optional)

- Real-time inference: sliding window, warm-up period
- Handling data latency (forcing data arrives late)
- Ensemble / probabilistic forecasts at hourly scale
- Transfer learning: pre-train on daily, fine-tune on hourly
- Computational budget: what hardware do you need?

---

## Key Pedagogical Differences from Daily Tutorial

| Aspect | Daily Tutorial | Sub-Daily Tutorial |
|--------|---------------|-------------------|
| Sequence length | 90–365 steps | 168–720 steps |
| Dominant challenge | Feature engineering | Sequence efficiency |
| Key architectures | LSTM, TSMixer, SSM | Mamba, TCN, hierarchical |
| Evaluation focus | NSE, KGE, FDC | Peak timing, event detection |
| Computational cost | CPU feasible | GPU recommended |
| Data volume | ~10 MB per basin | ~100+ MB per basin |

---

## Technical Prerequisites

- Completion of (or familiarity with) the daily DL runoff tutorial
- GPU recommended but not required (MPS on Apple Silicon works)
- ~10 GB disk space for hourly dataset

---

## Open Questions

- [ ] Which dataset to use as primary? Hourly CAMELS-US is best documented,
      but CAMELSH (9,008 basins) enables more ambitious experiments
- [ ] Include a real-time forecasting demo with simulated streaming data?
- [ ] Cover ensemble post-processing (NQM-style) or keep it simpler?
- [ ] Should we include a comparison with a process-based model at hourly
      resolution (e.g., hourly HBV)?

---

## References

- Gauch, M. et al. (2021). "Rainfall-Runoff Prediction at Multiple Timescales
  with a Single Long Short-Term Memory Network." *HESS*.
- Kratzert, F. et al. (2024). NeuralHydrology — hourly benchmarks.
- Frame, J. et al. (2023). "On Strictly Enforced Mass Conservation Constraints
  for Modelling the Rainfall-Runoff Process." *HESS*.
- Gu, A. & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling with
  Selective State Spaces."
