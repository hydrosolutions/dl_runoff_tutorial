"""Generate MyST notebook pages from the marimo sources."""

import os
from pathlib import Path
import subprocess
import sys

import nbformat


ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "book" / "notebooks"
REPO = "hydrosolutions/dl_runoff_tutorial"
BINDER_ROUTES = {
    "01_introduction": "runoff-intro",
    "02_from_regression_to_nn": "runoff-regression",
    "16_nepal_transfer_exercise": "runoff-nepal",
}


def export_notebook(source: Path) -> None:
    """Export in reading order and run only the short synthetic exercises."""
    route = BINDER_ROUTES.get(source.stem)
    relative = source.relative_to(ROOT).as_posix()
    target = PAGES / source.with_suffix(".ipynb").name
    command = [
        sys.executable, "-m", "marimo", "export", "ipynb", relative,
        "--sort", "top-down", "--force", "-o", str(target),
    ]
    if route:
        command.append("--include-outputs")
    python_path = (str(ROOT), os.environ.get("PYTHONPATH", ""))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, python_path)),
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "RUNOFF_NEPAL_SOURCE": "synthetic",
    }
    subprocess.run(command, cwd=ROOT, env=env, check=True)

    notebook = nbformat.read(target, as_version=4)
    source_url = f"https://github.com/{REPO}/blob/main/{relative}"
    edit_url = f"https://github.com/{REPO}/edit/main/{relative}"
    if route:
        binder_url = f"https://mybinder.org/v2/gh/{REPO}/main?urlpath={route}%2F"
        introduction = f"[Launch in Binder]({binder_url}) · [Marimo source]({source_url})"
    else:
        introduction = (
            "Read the explanations and code below. Run the "
            f"[marimo notebook]({source_url}) locally to generate its outputs."
        )
    notebook.cells.insert(
        0, nbformat.v4.new_markdown_cell(f"---\nedit_url: {edit_url}\n---\n\n{introduction}")
    )
    nbformat.write(notebook, target)


def main() -> None:
    PAGES.mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT / "notebooks").glob("*.py")):
        export_notebook(source)


if __name__ == "__main__":
    main()
