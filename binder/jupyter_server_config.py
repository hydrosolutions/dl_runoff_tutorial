"""Expose each first-session marimo notebook through Jupyter's authenticated proxy."""

import sys

from traitlets.config import get_config

notebooks = {
    "runoff-intro": ("Introduction", "notebooks/01_introduction.py"),
    "runoff-regression": ("Regression to neural networks", "notebooks/02_from_regression_to_nn.py"),
    "runoff-nepal": ("Nepal runoff forecast", "notebooks/16_nepal_transfer_exercise.py"),
}

c = get_config()
c.ServerApp.jpserver_extensions = {"jupyter_server_proxy": True}
c.ServerProxy.servers = {
    route: {
        "command": [
            sys.executable,
            "-m",
            "marimo",
            "edit",
            "--headless",
            "--no-token",
            "--host",
            "127.0.0.1",
            "--port",
            "{port}",
            "--base-url",
            f"{{base_url}}{route}",
            notebook,
        ],
        "absolute_url": True,
        "timeout": 60,
        "environment": {"RUNOFF_NEPAL_SOURCE": "synthetic", "OMP_NUM_THREADS": "1"},
        "launcher_entry": {"title": title},
    }
    for route, (title, notebook) in notebooks.items()
}
