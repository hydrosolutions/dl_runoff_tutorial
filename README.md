# Deep Learning for Runoff Forecasting Tutorial

A hands-on tutorial for learning deep learning techniques applied to runoff forecasting using public datasets.

## 📚 Overview

This tutorial teaches you how to use deep learning (specifically LSTM neural networks) to forecast river runoff. You'll learn to work with hydrological time series data, implement neural networks using PyTorch, and visualize results using modern spatial visualization tools.

## 🎯 Learning Objectives

By completing this tutorial, you will:
- Understand the basics of runoff forecasting and its importance
- Load and explore hydrological datasets
- Prepare time series data for deep learning
- Build and train LSTM models for runoff prediction
- Evaluate model performance using standard metrics
- Create spatial visualizations with contextily
- Gain experience with serena for data analysis
- Learn to use context7 via MCP for LLM-assisted development

## 📋 Prerequisites

- Basic Python programming knowledge
- Familiarity with NumPy and Pandas
- Understanding of basic machine learning concepts
- (Optional) Basic knowledge of neural networks

## 🛠️ Setup

This project uses [uv](https://github.com/astral-sh/uv) for fast, reliable Python package management with lock file support for reproducibility.

### Installation

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone this repository**:
   ```bash
   git clone <your-repo-url>
   cd dl_runoff_tutorial
   ```

3. **Create virtual environment and install dependencies**:
   ```bash
   # Create virtual environment with Python 3.12
   uv venv --python 3.12

   # Activate the environment
   source .venv/bin/activate  # On macOS/Linux
   # or
   .venv\Scripts\activate  # On Windows

   # Install all dependencies from uv.lock (ensures exact reproducibility)
   GIT_LFS_SKIP_SMUDGE=1 uv sync
   ```

   > **Why `GIT_LFS_SKIP_SMUDGE=1`?** The `pydrology` package (used for HBV-Light
   > calibration in Notebook 04) is installed from its git repository, which contains
   > large data files tracked with git-lfs. Setting this variable tells git to skip
   > downloading those files -- we only need the Python code, not the test data.
   > If you have git-lfs installed, `uv sync` will also work without the variable,
   > though it will download ~300 MB of unnecessary data files.

   > **Rust toolchain**: `pydrology` has a Rust backend that is compiled during
   > installation. If you don't have a Rust toolchain, install one via
   > [rustup](https://rustup.rs/). The build is automatic during `uv sync`.

### What is `uv sync`?

`uv sync` installs the **exact versions** of all dependencies specified in `uv.lock`, ensuring everyone gets an identical environment. This includes:
- Direct dependencies from `pyproject.toml`
- All transitive dependencies
- Exact versions with cryptographic hashes for security

The `uv.lock` file is version-controlled with the repository, guaranteeing reproducibility across different machines and time.

### Verify Installation

```bash
python -c "import torch; import pandas; import contextily; print('All dependencies installed successfully!')"
```

## 🔄 Dependency Management

### Adding New Dependencies

```bash
# Add a new package (updates both pyproject.toml and uv.lock)
uv add package-name

# Add a development dependency
uv add --dev package-name

# Sync environment after changes
uv sync
```

### Updating Dependencies

```bash
# Update all packages to latest compatible versions
uv lock --upgrade

# Update specific package
uv lock --upgrade-package torch

# Apply the updates
uv sync
```

### After Pulling Changes

```bash
git pull

# Sync to match the updated uv.lock
uv sync
```

## 🤖 LLM-Assisted Development with MCP

This tutorial leverages AI coding assistants enhanced with MCP (Model Context Protocol) servers for improved code intelligence and documentation access.

### About MCP

The [Model Context Protocol](https://modelcontextprotocol.io/) allows AI assistants to access external tools and context. This project uses two MCP servers:

1. **context7**: Provides library documentation for dependencies
2. **serena**: Provides deep code intelligence for the project codebase

### Pre-configured MCP Setup

The project includes a pre-configured `.vscode-mcp.json` file that works automatically with VS Code and Claude Code:

```json
{
    "mcp": {
        "servers": {
            "context7": {
                "type": "http",
                "url": "https://mcp.context7.com/mcp"
            },
            "serena": {
                "type": "stdio",
                "command": "uvx",
                "args": [
                    "--from", "git+https://github.com/oraios/serena",
                    "serena", "start-mcp-server",
                    "--project-root", "${workspaceFolder}"
                ]
            }
        }
    }
}
```

### context7 MCP

[context7](https://github.com/upstash/context7) provides library documentation and codebase context to LLMs. It:
- Runs as an HTTP-based MCP server (no local installation required)
- Automatically provides documentation for PyTorch, pandas, contextily, etc.
- Helps AI assistants give accurate, up-to-date code examples

**Testing the connection (optional):**
```bash
npx -y @modelcontextprotocol/inspector npx @upstash/context7-mcp
```

### serena MCP

[Serena](https://github.com/oraios/serena) provides deep code intelligence by analyzing your project locally. It enables AI assistants to:
- Navigate symbol definitions and references
- Understand call hierarchies and code flow
- Perform semantic code search
- Explore codebase architecture

**Prerequisites:** Serena requires [uv](https://github.com/astral-sh/uv) to be installed (which you already have if following this tutorial).

**How it works:** When you open the project in VS Code with Claude Code, serena automatically:
1. Launches via `uvx` (no separate installation needed)
2. Indexes the project codebase
3. Provides code intelligence tools to the AI assistant

**First-time setup:** The first launch may take a moment as `uvx` downloads serena from GitHub. Subsequent launches are faster.

### How MCP Integration Works

Once VS Code detects the `.vscode-mcp.json` configuration:
- **context7** provides library documentation when you ask about dependencies
- **serena** helps the AI understand your specific codebase structure

This enables AI assistants to give more accurate, context-aware responses without you needing to manually share code snippets.

### Alternative: Manual Context Sharing

If MCP isn't working, you can still provide context by:

1. **Using VS Code's `#file` command** in Copilot Chat to reference specific files
2. **Manually referencing** key project files:
   - `src/data_loader.py`
   - `src/models.py`
   - `src/visualization.py`
   - Individual notebook files you're working on

### Claude Code Usage Monitor (Optional)

[Claude Code Usage Monitor](https://github.com/Maciek-roboblog/Claude-Code-Usage-Monitor) is a terminal tool that displays real-time token usage statistics for Claude Code. It helps you track API consumption and stay within your plan limits.

**Installation:**
```bash
uv tool install claude-monitor
```

**Usage:**
```bash
# Run with default settings
claude-monitor

# Or use shorter aliases
ccm                    # Shortest
cmonitor               # Short

# Specify your subscription plan
ccm --plan pro         # Claude Pro
ccm --plan max5        # Claude Max5
ccm --plan max20       # Claude Max20

# Different view modes
ccm --view daily       # Daily breakdown
ccm --view monthly     # Monthly overview
ccm --view session     # Current session only

# Customize appearance
ccm --theme dark       # Dark theme
ccm --timezone "Europe/London"  # Set timezone
```

The monitor runs as an interactive terminal UI, automatically reading from Claude Code's local usage logs. Your preferences are saved between sessions.

### VS Code Tasks

The project includes pre-configured VS Code tasks for common operations. Access them via `Cmd+Shift+P` (macOS) or `Ctrl+Shift+P` (Windows/Linux) → "Tasks: Run Task":

| Task | Description |
|------|-------------|
| **Check Claude Usage** | Opens the Claude Code Usage Monitor in realtime view |
| **Check Claude Usage (Daily)** | Opens the monitor with daily breakdown view |
| **Run Marimo Notebook** | Launches the currently open notebook file with marimo |

## 📁 Project Structure

```
dl_runoff_tutorial/
├── notebooks/              # Tutorial marimo notebooks (01-15)
│   ├── 01_introduction.py
│   ├── 02_from_regression_to_nn.py
│   ├── 03_data_preparation.py
│   ├── 04_conceptual_model_baseline.py  # HBV-Light (pydrology)
│   ├── 05_xgboost_baseline.py
│   ├── 06_lstm_from_scratch.py
│   ├── ...                 # 07-13: evaluation, advanced models, physics
│   ├── 14_grand_comparison.py
│   └── 15_practical_guide.py
├── src/                    # Reusable modules
│   ├── data_loader.py      # CAMELS-CH loading, splitting, sequences
│   ├── metrics.py          # NSE, KGE, PBIAS, flow duration curves
│   ├── training.py         # Training utilities
│   └── evaluation.py       # Evaluation helpers
├── data/                   # Data directory (not committed)
│   ├── raw/                # Original CAMELS-CH download
│   └── processed/          # Processed data
├── outputs/                # Generated figures and predictions
│   └── predictions/        # Standardized parquet files per model
├── models/saved/           # Model checkpoints
├── planning/               # Implementation plan
├── pyproject.toml          # Project dependencies
├── uv.lock                 # Locked versions (exact reproducibility)
└── README.md
```

## 🚀 Getting Started

### Tutorial Sequence

Follow the notebooks in order. Notebooks marked *(optional)* can be skipped without
breaking the flow -- the grand comparison (NB14) will still work with whichever models
you choose to run.

#### Phase 1: Foundations
1. **01_introduction.py**: Why deep learning for hydrology? Motivation and roadmap
2. **02_from_regression_to_nn.py**: Connecting traditional methods to neural networks
3. **03_data_preparation.py**: Loading and exploring CAMELS-CH data

#### Phase 2: Baselines
4. **04_conceptual_model_baseline.py**: Calibrating HBV-Light -- the proper hydrological baseline
5. **05_xgboost_baseline.py**: XGBoost as a machine learning baseline with SHAP interpretation

#### Phase 3: Deep Learning Models
6. **06_lstm_from_scratch.py**: Your first LSTM in PyTorch
7. **07_evaluation_deep_dive.py**: Rigorous evaluation with hydrological metrics
8. **08_tft_and_tide.py** *(optional)*: Temporal Fusion Transformer and TiDE
9. **09_tsmixer_and_mamba.py** *(optional)*: TSMixer and Mamba architectures

#### Phase 4: Physics-Informed & Beyond
10. **10_physics_informed_dl.py**: Mass conservation and physics-guided constraints
11. **11_probabilistic_forecasting.py**: Quantile regression, prediction intervals, CRPS evaluation
12. **12_differentiable_models.py** *(optional)*: HBV in PyTorch -- differentiable calibration
13. **13_nonstationarity.py**: Non-stationarity and model robustness
14. **14_grand_comparison.py**: Head-to-head comparison of all models
15. **15_practical_guide.py**: Applying DL to your own data

### Estimated Time Investment

Individual notebook times assume you read the explanations and experiment with the code.
Notebooks marked *(optional)* can be skipped without breaking the tutorial flow.

| # | Notebook | Time |
|---|----------|------|
| 01 | Introduction | 30 min |
| 02 | From Regression to Neural Networks | 1.5 hrs |
| 03 | Data Preparation (CAMELS-CH) | 1.5 hrs |
| 04 | Conceptual Model Baseline (HBV) | 1 hr |
| 05 | ML Baseline (XGBoost + SHAP) | 1 hr |
| 06 | LSTM From Scratch | 2 hrs |
| 07 | Evaluation Deep Dive | 1.5 hrs |
| 08 | TFT & TiDE *(optional)* | 2 hrs |
| 09 | TSMixer & Mamba *(optional)* | 1.5 hrs |
| 10 | Physics-Informed DL | 2 hrs |
| 11 | Probabilistic Forecasting | 1.5 hrs |
| 12 | Differentiable Models *(optional)* | 1.5 hrs |
| 13 | Non-Stationarity | 1 hr |
| 14 | Grand Comparison | 1 hr |
| 15 | Practical Guide & Next Steps | 30 min |

| Learning Path | Notebooks | Total |
|---|---|---|
| **Core only** (skip optional) | 01-07, 10-11, 13-15 | ~13 hrs |
| **Full tutorial** | 01-15 | ~18 hrs |

### Running Notebooks

marimo notebooks are reactive Python notebooks that run as interactive web applications:

```bash
marimo edit notebooks/01_introduction.py
```

You can also edit them as regular Python files in VS Code - they're just Python scripts with special marimo decorators.

## 📊 Dataset

This tutorial uses **CAMELS-CH** (Catchment Attributes and Meteorology for Large-sample
Studies -- Switzerland), a public large-sample hydrology dataset with 331 catchments.

- **Reference**: Hoege, M., et al. (2023). CAMELS-CH: hydro-meteorological time series and landscape attributes for 331 catchments in hydrologic Switzerland. *ESSD*, 15, 5755-5784.
- **Data**: [Zenodo](https://doi.org/10.5281/zenodo.7784632)
- **Python package**: [`camelsch`](https://pypi.org/project/camelsch/) (handles download and loading)

Notebook 03 walks you through downloading and exploring the data. All modeling notebooks
(04+) include a **synthetic data fallback**, so you can run them even without downloading
CAMELS-CH first.

## 🔧 Key Technologies

- **[uv](https://github.com/astral-sh/uv)**: Fast Python package manager with lock file support
- **[marimo](https://marimo.io/)**: Reactive Python notebooks
- **[PyTorch](https://pytorch.org/)**: Deep learning framework
- **[pydrology](https://github.com/CooperBigFoot/pydrology)**: Conceptual hydrological models (HBV-Light, GR6J-CemaNeige) with Rust backend
- **[camelsch](https://pypi.org/project/camelsch/)**: CAMELS-CH dataset loading
- **[XGBoost](https://xgboost.readthedocs.io/)**: Gradient boosting baseline
- **[SHAP](https://shap.readthedocs.io/)**: Model interpretation
- **Pandas, NumPy, Matplotlib, Seaborn**: Data manipulation and visualization

**Python Version**: Requires Python 3.12 or higher.

**Dependency Versions**: Exact versions are specified in `uv.lock` for reproducibility. Use `uv sync` to install.

## 📈 Model Architecture

The tutorial implements an LSTM (Long Short-Term Memory) neural network, which is particularly effective for time series forecasting because it can:
- Capture long-term temporal dependencies
- Handle variable-length sequences
- Learn complex patterns in hydrological data

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs or issues
- Suggest improvements
- Add new tutorial sections
- Share your results

When contributing:
1. Make your changes
2. Run `uv lock` if you modified dependencies
3. Run `uv sync` to test the environment
4. Commit both `pyproject.toml` and `uv.lock` together

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- Public datasets from CAMELS, GRDC, and USGS
- PyTorch community
- Open-source contributors to serena and contextily
- Upstash for context7 MCP

## 📚 Additional Resources

- [Understanding LSTM Networks](http://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [Time Series Forecasting with PyTorch](https://pytorch.org/tutorials/beginner/timeseries_tutorial.html)
- [Hydrological Modeling Best Practices](https://hess.copernicus.org/)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [uv Documentation](https://github.com/astral-sh/uv)

---

**Happy Learning! 🎓**

If you find this tutorial helpful, please star the repository and share it with others interested in hydrological forecasting and deep learning.
