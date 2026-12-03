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
    # Deep Learning for Runoff Forecasting: An Introduction for Hydrologists

    **Welcome!** This tutorial is designed for hydrologists who have a solid understanding of
    hydrological processes and traditional modeling approaches, but want to understand what
    deep learning can offer—and where it fits alongside the methods you already know.

    ## What This Tutorial Is (and Isn't)

    ✅ **This tutorial is:**
    - A practical, hands-on introduction to deep learning for streamflow prediction
    - Focused on building intuition by connecting DL concepts to hydrology
    - Based on real data (CAMELS-CH) with reproducible code
    - Honest about both capabilities and limitations

    ❌ **This tutorial is not:**
    - A comprehensive machine learning course
    - A claim that DL should replace process-based models
    - Focused on achieving state-of-the-art benchmarks

    The core model exercises use historical meteorology, including the target day's
    inputs. For a day-ahead forecast, use information available when it is issued.
    The Nepal transfer exercise (NB16) makes that cutoff explicit.

    By the end, you'll be able to train your own LSTM model, evaluate it using familiar
    hydrological metrics, and make informed decisions about when DL might be useful for
    your work.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Learning Objectives

    After completing this notebook, you will:

    1. **Understand the context**: Why has deep learning gained traction in hydrology?
    2. **See the timeline**: Key papers and breakthroughs that sparked interest
    3. **Know the limitations**: What DL struggles with and where traditional models excel
    4. **Have a roadmap**: What we'll build together in this tutorial series
    5. **Verify your setup**: Ensure all dependencies are installed correctly
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 1. Why Deep Learning for Hydrology?

    As a hydrologist, you're familiar with a range of modeling approaches:

    | Approach | Examples | Your Experience |
    |----------|----------|-----------------|
    | **Statistical** | Regression, ARIMA | Correlating predictors to runoff |
    | **Conceptual** | HBV, GR4J, SAC-SMA, SWAT | Bucket/HRU models with calibrated parameters |
    | **Distributed** | TOPKAPI, VIC, mHM | Grid-based, spatially explicit process representation |

    Each has strengths. So why consider yet another approach?

    ### The Promise of Deep Learning

    Deep learning models—particularly **Long Short-Term Memory (LSTM)** networks—have shown
    remarkable results in hydrological prediction:

    In a benchmark across 531 US CAMELS basins, a regional LSTM trained with historical
    meteorology and catchment attributes outperformed the benchmarks studied, including
    individually calibrated hydrological models. [Kratzert et al. (2019)](https://doi.org/10.5194/hess-23-5089-2019)

    This finding surprised many in the community. A "generic" neural network, with no
    explicit representation of infiltration, soil moisture, or routing, somehow learned
    to predict streamflow better than models built on decades of process understanding.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Key Papers That Sparked the Interest

    Here's a brief timeline of influential work:

    | Year | Paper | Key Contribution |
    |------|-------|------------------|
    | 2018 | Kratzert et al. | First large-scale LSTM for rainfall-runoff; competitive with SAC-SMA |
    | 2019 | Kratzert et al. | Regional LSTM outperforms basin-specific calibrated models |
    | 2021 | Nearing et al. | "What role does hydrology play..." - DL vs process models debate |
    | 2021 | [Lees et al.](https://doi.org/10.5194/hess-25-5517-2021) | LSTM and conceptual model benchmark in Great Britain |
    | 2022 | [Frame et al.](https://doi.org/10.5194/hess-26-3377-2022) | Rainfall–runoff prediction for extreme events |
    | 2024 | [Nearing et al.](https://doi.org/10.1038/s41586-024-07145-1) | Global riverine flood forecasting with explicit lead times |

    The 2021 Nearing et al. paper is particularly important. It argued that in data-rich
    scenarios, deep learning models can extract more information from the available data
    than our process-based models—not because the processes are wrong, but because
    **parameterization is hard**.

    > 💡 **Key insight**: DL models don't "know" hydrology, but they're very good at
    > learning input-output mappings from data. When data is abundant, this can compensate
    > for our incomplete process understanding or imperfect parameterizations.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 2. The "Unreasonable Effectiveness" Debate

    The success of deep learning in hydrology has sparked healthy debate:

    ### Arguments FOR DL in Hydrology

    1. **Performance**: In many benchmarks, LSTMs achieve higher NSE/KGE than calibrated
       conceptual models
    2. **Regionalization**: A single model can generalize across diverse catchments
    3. **Minimal assumptions**: No need to predefine process equations
    4. **Flexibility**: Can incorporate any input data (satellite, reanalysis, etc.)

    ### Arguments AGAINST (or for Caution)

    1. **Black box**: Hard to interpret what the model learned
    2. **Data hungry**: Needs substantial training data
    3. **Extrapolation risk**: May fail outside training distribution (e.g., climate change)
    4. **No process guarantee**: Might predict negative flows or violate mass balance
    5. **Computational cost**: Training requires significant resources

    ### A Balanced View

    Most researchers now advocate for a **pragmatic middle ground**:

    - Use DL where it excels (data-rich prediction)
    - Keep process models for understanding and scenarios outside training data
    - Explore **hybrid approaches** that combine both

    > 🤔 **Reflection**: Think about your own work. Do you have prediction tasks with
    > abundant data where a black-box model might be acceptable? Or do you need
    > interpretability and physical consistency above all?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 3. What Deep Learning Can and Cannot Do

    Let's be specific about capabilities and limitations:

    ### ✅ DL Excels At:

    | Capability | Why It Works |
    |------------|--------------|
    | **Pattern recognition** | Neural networks are universal function approximators |
    | **Handling many inputs** | No curse of dimensionality like some statistical methods |
    | **Learning temporal dependencies** | LSTMs explicitly model memory and sequences |
    | **Transfer learning** | Models trained on many basins generalize to new ones |
    | **Operational forecasting** | Fast inference once trained |

    ### ❌ DL Struggles With:

    | Limitation | Why It's Hard |
    |------------|---------------|
    | **Extrapolation beyond training data** | Has never "seen" extreme events or new climates |
    | **Physical consistency** | May violate mass/energy balance without constraints |
    | **Interpretability** | Can't explain "why" in process terms |
    | **Small data regimes** | Needs hundreds-thousands of basin-years |
    | **Causal reasoning** | Learns correlation, not causation |

    ### 🔄 The Hybrid Opportunity

    Emerging research combines DL flexibility with physical constraints:

    - **Physics-Informed Neural Networks (PINNs)**: Add loss terms for conservation laws
    - **Differentiable models**: Embed conceptual model structure in neural networks
    - **Multi-task learning**: Predict intermediate fluxes (ET, soil moisture) alongside runoff

    We won't implement hybrids in this tutorial, but it's worth knowing they exist.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 4. Connecting DL to What You Already Know

    Before we dive into code, let's map deep learning concepts to familiar hydrology terms:

    | Deep Learning Concept | Hydrology Analogy |
    |-----------------------|-------------------|
    | **Loss function** | Objective function in calibration (minimize error) |
    | **Training** | Calibration (adjusting parameters to fit observations) |
    | **Validation set** | Hold-out period for checking overfitting |
    | **Overfitting** | Over-calibration (perfect on calibration period, poor on validation) |
    | **Learning rate** | Step size in optimization (like SCE-UA step) |
    | **Epoch** | One complete pass through training data (like iteration count) |
    | **LSTM hidden state** | Conceptual model storage (like soil moisture state) |
    | **Sequence length** | Memory/lag—how far back the model "looks" |

    > 💡 **Key insight**: If you've ever calibrated HBV or GR4J, you've done something
    > conceptually similar to training a neural network. The difference is that neural
    > networks have far more parameters and learn their own "process equations" from data.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 5. Tutorial Roadmap

    Here's what we'll build together. Time estimates assume you read the explanations
    and experiment with the code. Notebooks marked *(optional)* can be skipped without
    breaking the tutorial flow.

    **First session (01, 02, 16)** takes about 2½ hours. **Core modelling
    (01–07)** takes about 9 hours. Regional training time varies with hardware.

    ### Phase 1: Foundations (You are here)
    | Notebook | Topic | Time |
    |----------|-------|------|
    | **01** (this one) | Introduction and motivation | 30 min |
    | **02** | From regression to neural networks | 1.5 hrs |
    | **03** | Data preparation with CAMELS-CH | 1.5 hrs |

    ### Phase 2: Baselines
    | Notebook | Topic | Time |
    |----------|-------|------|
    | **04** | Conceptual model baseline (HBV-Light) | 1 hr |
    | **05** | Machine learning baseline (XGBoost + SHAP) | 1 hr |

    ### Phase 3: Deep Learning Models
    | Notebook | Topic | Time |
    |----------|-------|------|
    | **06** | Your first LSTM from scratch in PyTorch | 2 hrs |
    | **07** | Evaluation deep dive with hydrological metrics | 1.5 hrs |
    | **08** *(optional)* | Temporal Fusion Transformer & TiDE | 2 hrs |
    | **09** *(optional)* | TSMixer & Mamba | 1.5 hrs |

    ### Phase 4: Physics-Informed & Beyond
    | Notebook | Topic | Time |
    |----------|-------|------|
    | **10** | Physics-informed deep learning | 2 hrs |
    | **11** | Probabilistic forecasting | 1.5 hrs |
    | **12** *(optional)* | Differentiable conceptual models | 1.5 hrs |
    | **13** | Non-stationarity and robustness | 1 hr |
    | **14** | Grand model comparison | 1 hr |
    | **15** | Practical guide and next steps | 30 min |
    | **16** | One-day-ahead forecasting for a Nepal gauge | 30 min |

    ### What You'll Have at the End

    - A working LSTM model trained on Swiss catchment data
    - Evaluation using NSE, KGE, and flow duration curves
    - Understanding of when DL is (and isn't) appropriate
    - Code templates you can adapt for your own data
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 6. Setup Verification

    Let's make sure your environment is ready. Run the cell below to check that all
    required packages are installed.
    """)
    return


@app.cell
def _():
    # Core scientific computing
    import numpy as np
    import pandas as pd

    # Visualization
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Deep learning
    import torch
    import torch.nn as nn

    # Set display options
    pd.set_option('display.max_columns', 20)
    sns.set_style('whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['figure.dpi'] = 100

    print("✅ All core packages imported successfully!")
    return np, pd, torch


@app.cell
def _(torch):
    # Check PyTorch and GPU availability
    print(f"PyTorch version: {torch.__version__}")

    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA version: {torch.version.cuda}")
    elif torch.backends.mps.is_available():
        print("✅ Apple Silicon MPS available (GPU acceleration)")
    else:
        print("ℹ️  No GPU detected - training will use CPU (slower but works fine)")

    # Quick tensor test
    x = torch.randn(3, 3)
    print(f"\n✅ Tensor operations working: created {x.shape} tensor")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Package Versions

    For reproducibility, here are the expected package versions. Minor version differences
    are usually fine, but major version changes might cause issues.
    """)
    return


@app.cell
def _(np, pd, torch):
    import sys

    versions = {
        "Python": sys.version.split()[0],
        "NumPy": np.__version__,
        "Pandas": pd.__version__,
        "PyTorch": torch.__version__,
    }

    # Try to import optional packages
    try:
        import marimo as mo_version
        versions["Marimo"] = mo_version.__version__
    except:
        pass

    try:
        import contextily as ctx
        versions["Contextily"] = ctx.__version__
    except ImportError:
        versions["Contextily"] = "Not installed (optional, for maps)"

    # Display as a clean table
    version_df = pd.DataFrame(
        list(versions.items()),
        columns=["Package", "Version"]
    )
    version_df
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## 7. What's Next?

    In **Notebook 02**, we'll dive deeper into connecting deep learning concepts to
    traditional hydrological modeling approaches. We'll explore:

    - How a neural network is just a fancy regression
    - Visual intuition for what "learning" means
    - Side-by-side comparison with conceptual models
    - The mathematical connections between gradient descent and calibration algorithms

    If you're eager to get to the data, feel free to jump to **Notebook 03** where we'll
    download and explore the CAMELS-CH dataset.

    ---

    ## References & Further Reading

    ### Key Papers
    1. Kratzert, F., et al. (2018). "Rainfall-runoff modelling using Long Short-Term Memory (LSTM) networks." *Hydrology and Earth System Sciences*, 22(11), 6005-6022.
    2. Kratzert, F., et al. (2019). "Toward improved predictions in ungauged basins: Exploiting the power of machine learning." *Water Resources Research*, 55(12), 11344-11354.
    3. Nearing, G. S., et al. (2021). "What role does hydrological science play in the age of machine learning?" *Water Resources Research*, 57(1), e2020WR028091.

    ### Datasets
    - [Höge et al. (2023), CAMELS-CH data paper](https://doi.org/10.5194/essd-15-5755-2023) and [dataset v0.9](https://doi.org/10.5281/zenodo.15025258)
    - [CAMELS (US)](https://ral.ucar.edu/solutions/products/camels) - Original large-sample dataset

    ### Code & Tools
    - [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology) - Production-ready DL for hydrology
    - [PyTorch](https://pytorch.org/) - Deep learning framework used in this tutorial
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    > 📝 **Note**: This tutorial is a work in progress. Feedback and contributions are welcome!
    """)
    return


if __name__ == "__main__":
    app.run()
