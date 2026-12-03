# Set up the tutorial

For a browser session, [open the first three exercises in Binder](binder.md).
Follow the local setup below for the full tutorial.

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
[Notebook 01 · Introduction](https://github.com/hydrosolutions/dl_runoff_tutorial/blob/main/notebooks/01_introduction.py)

Next, [fit your first model](regression.md).
