# Set up the tutorial

Start by [reading Notebook 01 on this site](notebooks/01_introduction.ipynb)
or [running the first session in Binder](binder.md). Use the local setup below
to run the full tutorial.

Use a computer with Git, Python 3.12, uv and the Rust toolchain needed to build
the HBV dependency. uv can install Python 3.12 when it is missing. The first
installation downloads the model libraries and builds the HBV dependency.
[Install uv](https://docs.astral.sh/uv/getting-started/installation/) · [Install Rust](https://rustup.rs/)

Open a terminal and clone the HydroSolutions repository.

```sh
git clone https://github.com/hydrosolutions/dl_runoff_tutorial.git
cd dl_runoff_tutorial
```

## Install and launch on macOS or Linux

```sh
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.12
uv run --locked marimo edit notebooks/01_introduction.py
```

## Install and launch on Windows PowerShell

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
uv sync --locked --python 3.12
uv run --locked marimo edit notebooks/01_introduction.py
```

The Git LFS setting skips the HBV package's bundled test data. If the Windows
Rust installer prompts you for C++ build tools, complete that step. The pilot
setup has been verified on macOS. Windows verification is still pending.

## Check that you are ready

Open the marimo tab and run the PyTorch check in Notebook 01. CPU is enough
for the first session. Continue from the same terminal directory so the
remaining notebook paths resolve relative to the repository.

## Run the remaining notebooks locally

Use the same command with the file you want to run. For example,
`uv run --locked marimo edit notebooks/06_lstm_from_scratch.py` opens
the LSTM notebook. Set `RUNOFF_TUTORIAL_QUICK=1` before launching
Notebook 06 for a shorter CPU run. On PowerShell, use
`$env:RUNOFF_TUTORIAL_QUICK = "1"`.
[Notebook 06 · LSTM](notebooks/06_lstm_from_scratch.ipynb)

Next, [fit your first model](notebooks/02_from_regression_to_nn.ipynb).
