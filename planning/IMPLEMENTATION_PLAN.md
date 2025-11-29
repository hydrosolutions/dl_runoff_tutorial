# Implementation Plan

> **Status**: Active
> **Last Updated**: 2025-11-29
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

## Current Focus: Phase 1 - Foundations

### Notebook 01: Introduction & Motivation ✅
- [x] Why deep learning for hydrology? (recent breakthroughs, Kratzert et al.)
- [x] The "unreasonable effectiveness" debate
- [x] What DL can and cannot do (limitations, interpretability challenges)
- [x] Tutorial roadmap and learning objectives
- [x] Setup verification (imports, GPU check if available)
- [x] DL-to-hydrology concept mapping table
- [x] Key papers timeline (2018-2024)
- [x] References and further reading

### Notebook 02: Connecting DL to What You Know
- [ ] Mental model: From regression to neural networks
  - Linear regression → single neuron
  - Multiple regression → single layer
  - Adding non-linearity → activation functions
- [ ] Comparison table: Traditional vs DL approaches
  | Method | Strengths | Limitations | When to use |
  |--------|-----------|-------------|-------------|
  | Regression | Interpretable, fast | Linear assumptions | Simple relationships |
  | ARIMA | Temporal patterns | Stationarity assumed | Short-term forecasting |
  | Conceptual (HBV, GR4J, SWAT) | Process-based, transferable | Calibration intensive | Ungauged basins |
  | Distributed (TOPKAPI, mHM) | Spatial detail | Data/compute heavy | Land use scenarios |
  | LSTM/DL | Pattern learning, minimal assumptions | Black box, data hungry | Large datasets, complex patterns |
- [ ] Key DL concepts for hydrologists:
  - Loss functions ≈ objective functions in calibration
  - Backpropagation ≈ automatic parameter adjustment
  - Epochs ≈ calibration iterations
  - Overfitting ≈ over-calibration

### Notebook 03: Data Preparation (CAMELS-CH)
- [ ] Introduction to CAMELS datasets (history, variants)
- [ ] Download/load CAMELS-CH data
- [ ] Explore catchment attributes
- [ ] Visualize forcing data and streamflow
- [ ] Data quality checks
- [ ] Train/validation/test split strategies for hydrology
  - Why random splits are problematic (temporal autocorrelation)
  - Temporal splits (past→future)
  - Spatial splits (leave-catchment-out)
- [ ] Normalization and preprocessing

---

## Phase 2: First DL Model (LSTM)

### Notebook 04: Understanding LSTMs for Sequences
- [ ] Why sequences matter in hydrology (memory, lag effects)
- [ ] RNN limitations (vanishing gradients)
- [ ] LSTM architecture explained visually
  - Gates as "valves" controlling information flow
  - Cell state as "catchment storage"
  - Analogy to conceptual model reservoirs
- [ ] Sequence preparation: sliding windows

### Notebook 05: Building Your First LSTM
- [ ] PyTorch basics (tensors, datasets, dataloaders)
- [ ] Simple LSTM architecture
- [ ] Training loop explained step-by-step
- [ ] Monitoring training (loss curves)
- [ ] First predictions and evaluation

### Notebook 06: Evaluation & Interpretation
- [ ] Hydrological evaluation metrics (NSE, KGE, bias, flow duration curves)
- [ ] Visualizing predictions vs observations
- [ ] Analyzing model behavior:
  - High/low flow performance
  - Seasonal patterns
  - Event-based analysis
- [ ] What did the model learn? (basic interpretation)

---

## Phase 3: Beyond Basic LSTM

### Notebook 07: Improving Model Performance
- [ ] Hyperparameter tuning basics
- [ ] Adding static catchment attributes
- [ ] Multi-task learning (multiple catchments)
- [ ] Regularization techniques

### Notebook 08: Alternative Architectures (Overview)
- [ ] Transformer models for hydrology
- [ ] Temporal Fusion Transformers
- [ ] Hybrid models (physics-informed)
- [ ] When to use what

### Notebook 09: Practical Considerations
- [ ] Computational requirements
- [ ] Reproducibility best practices
- [ ] Deployment considerations
- [ ] Where to go from here (resources, papers, code)

---

## Phase 4: Polish & Distribution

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

*Move completed tasks here with completion date*

---

## Notes & Decisions

### 2025-11-29
- **Target audience clarified**: Hydrologists with process understanding, new to DL
- **Dataset choice**: CAMELS-CH (Switzerland) - public, well-documented
- **Pedagogical approach**: Bridge from known methods (regression, conceptual models) to DL
- **JupyterHub compatibility deferred**: Focus on content first
- **Primary format**: marimo notebooks (better for version control)

### Key Analogies to Use
- Loss function ↔ Objective function in calibration
- Neural network layers ↔ Sequential model components
- LSTM cell state ↔ Catchment storage
- Backpropagation ↔ Automatic sensitivity-based calibration
- Overfitting ↔ Over-calibration to specific events

### Resources to Reference
- Kratzert et al. (2018) - "Rainfall-runoff modelling using LSTM"
- Nearing et al. (2021) - "What role does hydrology play in ML?"
- CAMELS-CH documentation
- NeuralHydrology library (for advanced users)

---

## How to Update This Plan

1. Mark tasks complete with `[x]` when done
2. Move completed sections to "Completed Tasks" with date
3. Add new phases/tasks as project scope evolves
4. Document key decisions in "Notes & Decisions"
