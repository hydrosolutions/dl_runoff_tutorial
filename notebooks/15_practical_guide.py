import marimo

__generated_with = "0.18.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Notebook 15: Practical Guide & Next Steps

    Use this guide to make the modelling decisions for your own catchment.
    Notebook 16 puts those decisions into practice with a Nepal gauge exercise.

    ## What This Notebook Covers

    1. A decision framework for choosing the right model
    2. Computational considerations (CPU vs GPU, memory, training time)
    3. A reproducibility checklist
    4. How to adapt the code to your own data
    5. Transfer learning strategies
    6. The research frontier in DL for hydrology
    7. Curated resources for further learning
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Decision Framework: Choosing the Right Model

    The single most important question in applied ML is not "which model is best?"
    but **"which model is best *for my situation*?"** The answer depends on your
    data, compute budget, interpretability requirements, and the stationarity of
    your system.

    ### The Flowchart

    ```
    ===============================================================
                    MODEL SELECTION DECISION TREE
    ===============================================================

    Q1: How much data do you have?
    ├── < 5 years or < 5 basins
    │     └── Use XGBoost or a calibrated conceptual model
    │         (DL needs more data to outperform traditional methods)
    │
    └── >= 5 years AND multiple basins
          │
          Q2: Do you have access to a GPU?
          ├── No
          │     └── XGBoost (fast, strong, no GPU needed)
          │         or pre-trained LSTM via NeuralHydrology
          │
          └── Yes
                │
                Q3: Is physical consistency critical?
                ├── Yes (e.g. water resources planning, impact assessment)
                │     └── Physics-informed model (MC-LSTM or hybrid)
                │         Consider: differentiable conceptual model
                │
                └── Not critical (e.g. operational forecasting)
                      │
                      Q4: Do you need multi-horizon forecasts?
                      ├── Yes (e.g. 1-day, 3-day, 7-day ahead)
                      │     └── Transformer / TFT
                      │
                      └── Single-step forecast
                            └── LSTM (proven, reliable, well-understood)
    ```

    ### Summary Table

    | Situation | Recommended Model | Fallback |
    |-----------|------------------|----------|
    | Limited data, few basins | XGBoost | Calibrated HBV/GR4J |
    | Moderate data, no GPU | XGBoost | Transfer learning from regional LSTM |
    | Abundant data, GPU available | LSTM | Transformer for multi-horizon |
    | Physical consistency needed | Physics-informed LSTM | Differentiable conceptual model |
    | Non-stationary conditions | Physics + ensemble | Domain adaptation / fine-tuning |
    | Rapid prototyping | XGBoost | Simple LSTM as second step |
    | Production deployment | LSTM ensemble | XGBoost ensemble |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. Computational Considerations

    ### Hardware Options

    | Platform | Typical Setup | Best For | Approximate Cost |
    |----------|--------------|----------|-----------------|
    | **Laptop CPU** | 4-8 cores, 16 GB RAM | XGBoost, small LSTMs | Free (you own it) |
    | **Desktop GPU** | NVIDIA RTX 3060-4090, 12-24 GB VRAM | LSTM, small Transformers | $400-$2000 one-time |
    | **Apple Silicon** | M1/M2/M3 Pro/Max, 16-96 GB unified | LSTM (MPS backend) | $1500-$4000 one-time |
    | **Cloud GPU** | A100, H100 (40-80 GB) | Transformers, regional models | $1-$4/hour |
    | **HPC cluster** | Multi-node, job scheduler | Large-scale experiments | Institutional |

    ### Training Time Estimates

    These are rough estimates for a single basin with 20 years of daily data:

    | Model | CPU Time | GPU Time | Memory |
    |-------|----------|----------|--------|
    | XGBoost | 5-30 seconds | N/A (CPU-based) | < 1 GB |
    | LSTM (64 hidden) | 5-15 minutes | 30-90 seconds | 1-2 GB |
    | LSTM (256 hidden) | 30-60 minutes | 3-10 minutes | 2-4 GB |
    | Transformer/TFT | 1-4 hours | 10-30 minutes | 4-8 GB |
    | Regional LSTM (500 basins) | Days | 2-8 hours | 8-32 GB |

    ### Batch Size Effects

    Batch size affects both training speed and model quality:

    | Batch Size | Speed | Generalisation | Memory | Recommendation |
    |-----------|-------|---------------|--------|----------------|
    | 32 | Slow | Better (more noise) | Low | Small datasets |
    | 128 | Moderate | Good balance | Moderate | Default choice |
    | 512 | Fast | May overfit | High | Large datasets, GPU |
    | 1024+ | Very fast | Risk of sharp minima | Very high | Only with lr scaling |

    > **Rule of thumb**: Start with batch_size=128 and adjust based on GPU
    > memory. If you increase batch size, increase the learning rate proportionally
    > (linear scaling rule).

    ### CPU vs GPU: When Does It Matter?

    For hydrological forecasting, GPU acceleration matters most when:

    - **Sequence length > 180 days**: Longer sequences mean more sequential LSTM
      steps, which benefit from GPU parallelism within each step.
    - **Hidden size > 128**: Larger matrix multiplications are more efficiently
      parallelised on GPU.
    - **Multi-basin regional models**: Training a single model on hundreds of basins
      simultaneously creates large batches that saturate GPU cores.
    - **Transformer-based models (TFT, TiDE)**: Self-attention scales quadratically
      with sequence length -- GPU is essential.

    For single-basin LSTMs with hidden_size=64 and seq_length=60, a modern laptop
    CPU is often sufficient (5-15 minutes per model).

    ### Memory Management for Large Experiments

    When training regional models or running hyperparameter sweeps:

    ```python
    # Free GPU memory between experiments
    import gc
    import torch

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Monitor memory usage
    if torch.cuda.is_available():
        print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    ```

    For Apple Silicon (MPS backend), memory is shared between CPU and GPU, so
    watch total system memory rather than a separate VRAM pool.

    ### Mixed Precision Training

    For GPU training, mixed precision (float16) can halve memory usage and
    double throughput with negligible accuracy loss:

    ```python
    scaler = torch.amp.GradScaler("cuda")
    with torch.amp.autocast("cuda"):
        predictions = model(X_batch)
        loss = loss_fn(predictions, y_batch)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    ```

    This is most beneficial for Transformer models and regional LSTMs where
    batch sizes are large.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. Reproducibility Checklist

    Reproducibility is essential for scientific credibility. Use this checklist
    for every experiment:

    ### Seeds and Determinism

    ```python
    import numpy as np
    import torch
    import random

    SEED = 42

    # Set all seeds
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)

    # For CUDA reproducibility (may slow training slightly)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    ```

    ### Data Versioning

    | Approach | Tool | When to Use |
    |----------|------|-------------|
    | **Git** (small files) | `git` | Code, configs, small CSVs |
    | **DVC** (large files) | `dvc` | Large datasets, model checkpoints |
    | **Zenodo DOI** | `zenodo.org` | Published datasets (like CAMELS-CH) |
    | **MD5 checksums** | `hashlib` | Verifying data integrity |

    ### Environment Pinning

    This project uses `uv` for dependency management:

    ```bash
    # Record exact environment
    uv lock

    # Reproduce on another machine
    uv sync
    ```

    Always commit both `pyproject.toml` (flexible constraints) and `uv.lock`
    (exact versions).

    ### Experiment Tracking

    For anything beyond exploratory analysis, track your experiments:

    | Tool | Complexity | Features | Free Tier |
    |------|-----------|----------|-----------|
    | **Spreadsheet** | Minimal | Manual, but simple | Yes |
    | **MLflow** | Low | Params, metrics, artifacts | Open source |
    | **Weights & Biases** | Medium | Rich UI, team features | Yes (limited) |
    | **Hydra** | Medium | Config management | Open source |

    ### The Minimum Reproducibility Standard

    At a minimum, for any reported result you should be able to answer:

    - [ ] What exact data was used? (version, splits, preprocessing)
    - [ ] What exact code was run? (git commit hash)
    - [ ] What hyperparameters were used? (learning rate, hidden size, etc.)
    - [ ] What random seed was set?
    - [ ] What hardware was used? (affects floating-point results)
    - [ ] Can someone else run this and get the same numbers?

    ### Phase-by-Phase Reproducibility Checklist

    Use this expanded checklist to audit your full workflow:

    #### Data preparation
    - [ ] Raw data source documented with DOI or URL and download date
    - [ ] Preprocessing steps scripted (not manual) and version-controlled
    - [ ] Train/val/test split dates or basin lists saved to a config file
    - [ ] Normalisation statistics (mean, std) computed **only on training data**
      and saved for inference
    - [ ] Missing value handling strategy documented (drop, interpolate, flag)

    #### Model training
    - [ ] All hyperparameters recorded (in code, config file, or experiment tracker)
    - [ ] Random seeds set for Python, NumPy, and PyTorch before data loading
      **and** before model initialisation
    - [ ] Model architecture defined deterministically (no data-dependent layer sizes
      without logging)
    - [ ] Training loss curve saved (to detect non-convergence or instability)
    - [ ] Best model checkpoint saved with epoch number and validation metric

    #### Evaluation
    - [ ] Metrics computed on the held-out test set **only** (no train/val leakage)
    - [ ] Per-basin metrics reported alongside aggregated summaries
    - [ ] Report paired score differences on shared gauges and dates
    - [ ] Account for temporal dependence when estimating uncertainty (see Notebook 07)
    - [ ] Flow duration curves and hydrographs inspected visually -- not just numbers

    #### Reporting
    - [ ] Git commit hash recorded for the exact code version
    - [ ] Environment reproducible via `uv sync` from committed `uv.lock`
    - [ ] Figures generated by scripts (not manually edited)
    - [ ] README or paper documents how to reproduce each result end-to-end
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Adapting to Your Own Data

    The code in this tutorial is designed to work with **CAMELS-CH**, but the
    architecture is general. Here is how to adapt it to other datasets.

    ### CAMELS Family Datasets

    The easiest path is to use another CAMELS dataset, since they share a similar
    structure:

    | Dataset | Region | Basins | Time Period | Reference |
    |---------|--------|--------|-------------|-----------|
    | **CAMELS** (US) | USA | 671 | 1980-2014 | Newman et al. (2015) |
    | **CAMELS-CH** | Switzerland | 331 | 1981-2020 | Hoege et al. (2023) |
    | **CAMELS-GB** | Great Britain | 671 | 1970-2015 | Coxon et al. (2020) |
    | **CAMELS-CL** | Chile | 516 | 1913-2016 | Alvarez-Garreton et al. (2018) |
    | **CAMELS-BR** | Brazil | 897 | 1980-2018 | Chagas et al. (2020) |
    | **CAMELS-AUS** | Australia | 222 | 1975-2015 | Fowler et al. (2021) |
    | **CAMELS-DE** | Germany | 1555 | varies | Ebeling et al. (2024) |
    | **LamaH-CE** | Central Europe | 859 | 1981-2017 | Klingler et al. (2021) |

    Use the dataset provider's loader and map its fields to the daily table
    below. Check units and available variables, then choose split dates for
    the local period of record.

    ### Try a Nepal gauge

    Open Notebook 16 for a one-day-ahead exercise with persistence, using a
    synthetic monsoon catchment or an approved daily discharge record. A separate
    SAPPHIRE Flow activity inspects provisional discharge converted from gauge
    water levels, including the rating curves and quality warnings.

    ### Custom Data Preparation

    For the same-day rainfall–runoff examples, start with a table containing
    one row per local calendar day. This example assumes that precipitation
    totals are already in mm/day and temperature is a daily mean in °C.

    ```python
    import pandas as pd

    area_km2 = 325.0  # Substitute the upstream area at your gauge.
    daily = (
        pd.read_csv("catchment_daily.csv", parse_dates=["date"])
        .set_index("date", verify_integrity=True)
        .sort_index()
        .asfreq("D")
    )
    daily["discharge_spec"] = 86.4 * daily["discharge_m3s"] / area_km2
    model_data = daily[["precipitation", "temperature_mean", "discharge_spec"]]
    ```

    ### Key Preprocessing Steps

    1. **Unit conversion**: Ensure discharge is in mm/day (specific discharge).
       Convert from m3/s: `Q_mm = Q_m3s * 86400 / (area_km2 * 1e6) * 1000`

    2. **Quality control**: Review missing days, implausible values and rating
       curve changes. Record the affected periods and decide whether to retain or
       exclude them. Keep the source observations and quality flags with the record.
    3. **Gaps and forecast timing**: Preserve daily gaps when building lags.
       Score dates with valid observed targets. When filling inputs for a forecast
       exercise, use only the information available at the issue time.
    4. **Normalisation**: Fit the normaliser on training data only:

    ```python
    from src.data_loader import Normalizer

    normalizer = Normalizer(method="zscore")
    normalizer.fit(X_train)          # Fit on training data ONLY
    X_train_norm = normalizer.transform(X_train)
    X_test_norm = normalizer.transform(X_test)  # Apply same transform
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Transfer Learning for Hydrology

    Transfer learning is one of the most powerful strategies when you have limited
    data for your target catchments.

    ### The Concept

    ```
    Step 1: Pre-train on LARGE dataset (e.g. CAMELS-US, 671 basins)
            ┌──────────────────────────┐
            │  LSTM learns general     │
            │  hydrological patterns   │
            │  (seasonality, memory,   │
            │   response dynamics)     │
            └──────────────────────────┘

    Step 2: Fine-tune on YOUR data (e.g. 5 basins in your study area)
            ┌──────────────────────────┐
            │  LSTM adapts to local    │
            │  conditions while        │
            │  retaining general       │
            │  hydrological knowledge  │
            └──────────────────────────┘
    ```

    ### Implementation Strategy

    ```python
    import torch
    from src.models import LSTMRunoffModel

    # Step 1: Load a pre-trained model (trained on many basins)
    model = LSTMRunoffModel(input_size=5, hidden_size=128,
                             num_layers=2, output_size=1)
    checkpoint = torch.load("models/saved/regional_lstm.pt",
                            weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Step 2: Freeze early layers (optional, preserves general features)
    for param in model.lstm.parameters():
        param.requires_grad = False  # Freeze LSTM weights

    # Only fine-tune the output layer
    model.fc.requires_grad_(True)

    # Step 3: Fine-tune with a SMALL learning rate
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,  # Much smaller than initial training (typically 1e-3)
    )

    # Step 4: Train on your local data for a few epochs
    # (10-50 epochs is usually sufficient for fine-tuning)
    ```

    ### When Transfer Learning Helps Most

    | Scenario | Benefit | Notes |
    |----------|---------|-------|
    | Few basins (< 10) | High | Pre-trained model provides strong prior |
    | Short records (< 5 years) | High | Reduces data requirements significantly |
    | Similar climate to source | Highest | Best domain overlap |
    | Very different climate | Moderate | Still helps with general dynamics |
    | Ungauged basins | Essential | Only way to get DL predictions |

    ### NeuralHydrology Library

    For production transfer learning, consider the
    [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology) library,
    which provides:

    - Pre-trained models on CAMELS-US
    - Standardised training pipelines
    - Multi-basin training with static attributes
    - Probabilistic prediction heads
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. The Research Frontier

    Deep learning for hydrology is a rapidly evolving field. Here are the most
    exciting research directions as of 2025-2026:

    ### 6.1 Foundation Models for Hydrology

    Large pre-trained models that can be fine-tuned for any hydrological task:

    - **Concept**: Train a massive model on all available hydrological data worldwide
    - **Analogy**: GPT for text -> "HydroGPT" for streamflow
    - **Status**: Early research (Google DeepMind's GenCast for weather, NVIDIA's
      FourCastNet) suggests the approach works for Earth science
    - **Challenge**: Hydrological data is sparser and more heterogeneous than weather data

    ### 6.2 Satellite Imagery Integration

    Moving beyond point measurements to spatial inputs:

    - **Soil moisture** from SMAP, SMOS
    - **Snow cover** from MODIS, Sentinel-2
    - **Land surface temperature** from Landsat, ECOSTRESS
    - **Precipitation** from GPM, IMERG

    Convolutional architectures (U-Net, Vision Transformers) can process these
    gridded inputs directly, learning spatial patterns that point-based models miss.

    ### 6.3 Causal Inference

    Moving beyond correlation to understand *why* things happen:

    - **Causal discovery**: Learning causal graphs from hydrological data
    - **Counterfactual reasoning**: "What would have happened without the dam?"
    - **Intervention modelling**: Predicting the effect of land-use changes
    - **Key challenge**: Separating confounders in observational data

    ### 6.4 Uncertainty Quantification

    Making predictions useful for decision-making requires knowing *how uncertain*
    they are:

    | Approach | Description | Computational Cost |
    |----------|-------------|-------------------|
    | **MC Dropout** | Random dropout at inference time | Low |
    | **Deep Ensembles** | Train N independent models | N times training |
    | **Bayesian NNs** | Full posterior over weights | High |
    | **Quantile Regression** | Predict percentiles directly | Low |
    | **Normalising Flows** | Learn full predictive distribution | Moderate |

    ### 6.5 Differentiable Modelling at Scale

    Combining the interpretability of process-based models with the flexibility of ML:

    - **Differentiable routing**: Learn channel routing parameters via backpropagation
    - **Hybrid ET models**: Neural networks for transpiration, physics for interception
    - **Catchment-scale differentiable models**: HBV/GR4J in PyTorch, trained end-to-end
    - **Key advantage**: Physically interpretable parameters + data-driven calibration
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. Resources for Further Learning

    ### Key Papers (Essential Reading)

    | Year | Paper | Why Read It |
    |------|-------|-------------|
    | 2018 | Kratzert et al., "Rainfall-runoff modelling using LSTM" | The paper that started it all |
    | 2019 | Kratzert et al., "Toward improved predictions in ungauged basins" | Regional modelling breakthrough |
    | 2021 | Nearing et al., "What role does hydrology play..." | The great debate paper |
    | 2021 | Hoedt et al., "MC-LSTM: Mass-Conserving LSTM" | Physics-informed architecture |
    | 2021 | Lim et al., "Temporal Fusion Transformers" | Interpretable multi-horizon forecasting |
    | 2021 | [Lees et al.](https://doi.org/10.5194/hess-25-5517-2021) | LSTM and conceptual model benchmark in Great Britain |
    | 2023 | Gu & Dao, "Mamba: Linear-Time Sequence Modeling" | State-space models (next frontier) |
    | 2022 | [Frame et al.](https://doi.org/10.5194/hess-26-3377-2022) | Benchmarking for extreme runoff events |
    | 2024 | [Nearing et al.](https://doi.org/10.1038/s41586-024-07145-1) | Global riverine flood forecasting at explicit leads |

    ### Code Repositories

    | Repository | Description | Link |
    |-----------|-------------|------|
    | **NeuralHydrology** | Production DL for hydrology | [github.com/neuralhydrology](https://github.com/neuralhydrology/neuralhydrology) |
    | **Darts** | Time series forecasting library | [github.com/unit8co/darts](https://github.com/unit8co/darts) |
    | **PyTorch Forecasting** | DL forecasting with TFT | [github.com/jdb78/pytorch-forecasting](https://github.com/jdb78/pytorch-forecasting) |
    | **CAMELS datasets** | Standardised catchment data | Various Zenodo DOIs |
    | **This tutorial** | What you just completed! | Your local copy |

    ### Online Courses and Tutorials

    | Resource | Level | Focus |
    |----------|-------|-------|
    | [fast.ai Practical Deep Learning](https://course.fast.ai/) | Beginner | General DL, excellent pedagogy |
    | [PyTorch tutorials](https://pytorch.org/tutorials/) | Intermediate | Framework specifics |
    | [Hydrology ML YouTube lectures](https://www.youtube.com/results?search_query=hydrology+machine+learning) | Various | Domain-specific talks |
    | [Papers With Code - Hydrology](https://paperswithcode.com/) | Advanced | Latest benchmarks |

    ### Communities

    | Community | Where | Activity |
    |-----------|-------|----------|
    | **IAHS / HESS** | Journals + conferences | Academic publishing |
    | **AGU Hydrology** | Fall meeting, GRL/WRR | Major conference |
    | **r/hydrology** | Reddit | Informal discussion |
    | **NeuralHydrology Slack** | Slack workspace | Active DL-for-hydrology community |
    | **Pangeo** | pangeo.io | Open-source geoscience computing |
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    # -- project imports (minimal, for summary statistics) --
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_loader import list_available_predictions

    PROJECT_ROOT = Path(__file__).parent.parent
    available = list_available_predictions(PROJECT_ROOT / "outputs" / "predictions")

    print("=" * 60)
    print("SAVED PREDICTION FILES")
    print("=" * 60)
    if available:
        print(f"Parquet files: {len(available)}")
        for m in available:
            print(f"  - {m}")
    else:
        print("No saved model predictions found.")
    print("=" * 60)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 8. Farewell

    Here is what each modelling chapter contributes before the Nepal exercise:

    ### What You Built

    - **Notebook 01-02**: Understood the motivation for DL in hydrology and built
      intuition by connecting neural networks to regression and calibration
    - **Notebook 03**: Prepared real hydrological data from CAMELS-CH
    - **Notebook 04**: Calibrated HBV-Light as the hydrological baseline
    - **Notebook 05**: Established a strong XGBoost baseline with interpretable
      feature importance
    - **Notebook 06**: Built and trained your first LSTM from scratch in PyTorch
    - **Notebook 07**: Conducted rigorous hydrological evaluation with proper metrics
    - **Notebooks 08-09** *(optional)*: Explored modern architectures (Transformers,
      TSMixer, Mamba)
    - **Notebook 10**: Added physics constraints to improve model reliability
    - **Notebook 11**: Evaluated quantile predictions and interval coverage
    - **Notebook 12** *(optional)*: Implemented a differentiable conceptual model
    - **Notebook 13**: Investigated non-stationarity and model robustness
    - **Notebook 14**: Compared models on shared test dates at the same lead
    - **Notebook 15** *(this one)*: Assembled a practical toolkit for your own work

    ### The Most Important Lesson

    Deep learning is a powerful tool, but it is not magic. The best results come
    from combining:

    - **Domain knowledge**: Your understanding of hydrological processes
    - **Data quality**: Careful preparation and validation
    - **Appropriate methods**: The right model for your specific problem
    - **Rigorous evaluation**: Hydrologically meaningful metrics, not just MSE
    - **Honest reporting**: Including failures, limitations, and uncertainty

    ### Your Next Steps

    1. Try the one-day-ahead exercise in Notebook 16.
    2. Choose a gauge and record when each input is available.
    3. Use persistence for a day-ahead forecast or a calibrated conceptual model
       for a historical rainfall–runoff simulation.
    4. Compare models on the same period and describe how they handle peaks,
       recessions and gaps.

    ### A Final Thought

    > "All models are wrong, but some are useful."
    > -- George E. P. Box (1976)

    This applies to deep learning models just as much as to conceptual
    hydrological models. The goal is not to find the "true" model, but to find
    the one that is most useful for your specific question. Sometimes that will be
    an LSTM. Sometimes it will be HBV. Often it will be a thoughtful combination
    of both.

    **Thank you for completing this tutorial. Happy modelling!**

    ---

    ## References

    - Box, G. E. P. (1976). "Science and statistics." *JASA*.
    - Kratzert, F., et al. (2018). "Rainfall-runoff modelling using LSTM." *HESS*.
    - Kratzert, F., et al. (2019). "Toward improved predictions in ungauged basins." *WRR*.
    - Nearing, G., et al. (2021). "What role does hydrology play..." *WRR*.
    - Hoedt, P.-J., et al. (2021). "MC-LSTM: Mass-Conserving LSTM." *ICML*.
    - Lim, B., et al. (2021). "Temporal Fusion Transformers." *IJF*.
    - Hoege, M., et al. (2023). "CAMELS-CH." Zenodo.
    - Newman, A., et al. (2015). "CAMELS dataset." NCAR.
    """)
    return


if __name__ == "__main__":
    app.run()
