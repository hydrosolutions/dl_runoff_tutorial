# Instructions for GitHub Copilot (Claude)

## Automatic Tool Usage

### MCP Server Integration

This project uses two MCP servers for enhanced AI assistance:

#### context7 MCP
Always use context7 MCP tools automatically when:
- I need code generation or examples
- I ask about setup or configuration
- I request library/API documentation
- I ask "how do I use X library?"

Use these tools without me explicitly requesting them:
- `resolve-library-id`: Look up library information
- `get-library-docs`: Fetch official documentation

#### serena MCP
[Serena](https://github.com/oraios/serena) provides deep code intelligence for this project. Use serena tools for:
- Understanding codebase structure and architecture
- Finding symbol definitions and references
- Analyzing call hierarchies
- Semantic code search across the project

Serena runs locally via `uvx` and indexes the project for fast, accurate code navigation.

## Project Environment

### Package Management: uv
This project uses **uv** for all dependency management. Always use uv commands, never pip or conda:

```bash
# Install dependencies (GIT_LFS_SKIP_SMUDGE avoids downloading pydrology's test data)
GIT_LFS_SKIP_SMUDGE=1 uv sync

# Add new package
uv add package-name

# Add dev dependency
uv add --dev package-name

# Update packages
uv lock --upgrade
uv sync

# Run Python scripts
uv run python script.py

# Run commands in environment
uv run marimo edit notebook.py
```

### Python Version
- Python 3.12+ required
- Virtual environment managed by uv at `.venv/`

### Dependency Philosophy
- `pyproject.toml`: Flexible constraints (e.g., `>=2.0.0`)
- `uv.lock`: Exact versions for reproducibility
- Always commit both files together

## Code Generation Guidelines

### Notebooks
- Use **marimo** notebooks (`.py` files, not `.ipynb`)
- Include detailed markdown explanations (this is a tutorial!)
- Add code comments for educational purposes
- Structure: import → explanation → code → visualization

### Code Style
- Follow PEP 8
- Use type hints where helpful for learning
- Prefer clear variable names over short ones (tutorial context)
- Add docstrings to functions

### Library Usage
- **PyTorch**: Primary deep learning framework
- **serena**: Use for data analysis workflows
- **contextily**: Use for spatial visualization and basemaps
- **marimo**: Interactive notebooks
- **pandas/numpy**: Data manipulation

### File Paths
When suggesting code with file paths, use:
- `pathlib.Path` instead of string paths
- Relative paths from project root
- Cross-platform compatible paths

Example:
```python
from pathlib import Path

data_dir = Path(__file__).parent.parent / "data" / "raw"
```

## Tutorial-Specific Guidance

### Educational Focus
- Explain *why*, not just *what*
- Include beginner-friendly comments
- Reference learning resources when relevant
- Show alternative approaches when helpful

### Data Science Best Practices
- Separate data loading, processing, and modeling
- Use reproducible random seeds
- Include data validation steps
- Document assumptions clearly

### Visualization
- Always label axes and include titles
- Use colorblind-friendly palettes (seaborn default)
- Add context with contextily basemaps when spatial
- Export figures to `outputs/` directory

## Project Structure Awareness

```
dl_runoff_tutorial/
├── notebooks/          # Tutorial marimo notebooks (.py files)
├── src/               # Reusable modules
├── data/              # Data (not committed)
│   ├── raw/          # Original data
│   └── processed/    # Processed data
├── models/saved/     # Model checkpoints
├── outputs/          # Generated figures
└── pyproject.toml    # Dependencies
```

When suggesting new files:
- Python modules → `src/`
- Notebooks → `notebooks/`
- Utility scripts → `scripts/`
- Tests → `tests/`

## Common Tasks

### Adding a New Dependency
```bash
uv add package-name
```
Then document it in README if it's a key technology.

### Creating a New Notebook
Use marimo format (Python file with decorators):
```python
import marimo as mo

@mo.cell
def __():
    import numpy as np
    return (np,)

@mo.cell
def __(np):
    mo.md("# Section Title")
    return
```

### Working with Data
- Load from `data/raw/`
- Save processed to `data/processed/`
- Use descriptive filenames with dates/versions
- Document data sources in notebook

### Model Training
- Save checkpoints to `models/saved/`
- Include timestamp in filename
- Log hyperparameters
- Track metrics

## Documentation Updates

When I add new features or libraries, suggest updates to:
- `README.md` - User-facing documentation
- `.github/copilot-instructions.md` - Project guidelines
- This file (`CLAUDE.md`) - AI assistant instructions

## Error Handling

For tutorial code:
- Prefer try/except with informative messages
- Validate inputs with clear error messages
- Fail gracefully with helpful hints
- Include troubleshooting tips in comments

## Questions to Ask

Before generating code, consider asking:
- "Should this go in a notebook or module?"
- "Do you want detailed comments for tutorial purposes?"
- "Should I add visualization to show this step?"
- "Want me to include error handling examples?"

## Implementation Plan

**IMPORTANT**: Always follow and update the implementation plan at `planning/IMPLEMENTATION_PLAN.md`.

Before starting work:
1. Read the current plan to understand project status
2. Check which tasks are in progress or pending

During work:
1. Mark tasks as complete (`[x]`) when finished
2. Add new tasks discovered during implementation
3. Document decisions in the "Notes & Decisions" section

After completing a phase:
1. Move completed sections to "Completed Tasks" with date
2. Update "Current Focus" to the next phase
3. Expand placeholder sections as needed

## References

- [uv documentation](https://github.com/astral-sh/uv)
- [marimo documentation](https://docs.marimo.io/)
- [context7 MCP](https://github.com/upstash/context7)
- [serena MCP](https://github.com/oraios/serena)
- Project README for user-facing instructions
- **Implementation Plan**: `planning/IMPLEMENTATION_PLAN.md`

---

**Remember**: This is an educational project. Prioritize clarity and learning over brevity. When in doubt, over-explain rather than under-explain.