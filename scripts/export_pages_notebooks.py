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
    frontmatter = f"edit_url: {edit_url}\n"
    if route:
        binder_url = f"https://mybinder.org/v2/gh/{REPO}/main?urlpath={route}%2F"
        introduction = (
            "Select the power button at the top of this page to start a Binder "
            "kernel and run the cells here. "
            f"[Open the marimo editor in Binder]({binder_url}) · [Marimo source]({source_url})"
        )
        notebook.cells.insert(
            0, nbformat.v4.new_markdown_cell(f"---\n{frontmatter}---\n\n{introduction}")
        )
        notebook.cells.insert(1, nbformat.v4.new_code_cell("%matplotlib inline"))
        nbformat.write(notebook, target)
    else:
        frontmatter += f"downloads:\n  - file: {target.name}\n    title: Jupyter notebook\n"
        introduction = (
            "Read the explanations and code below. Run the "
            f"[marimo notebook]({source_url}) locally to generate its outputs."
        )
        sections = [
            cell.source if cell.cell_type == "markdown" else f"````python\n{cell.source}\n````"
            for cell in notebook.cells
        ]
        content = "\n\n".join([f"---\n{frontmatter}---", introduction, *sections])
        target.with_suffix(".md").write_text(content + "\n", encoding="utf-8")


def main() -> None:
    PAGES.mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT / "notebooks").glob("*.py")):
        export_notebook(source)


if __name__ == "__main__":
    main()
