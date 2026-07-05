"""Serve the dashboard and API on one origin for CPU development and review."""
import os
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from .api import create_app

directory = Path(os.getenv("RD_FRONTEND_DIST", Path(__file__).resolve().parents[1] / "frontend" / "dist"))
if not (directory / "index.html").is_file():
    raise RuntimeError("Build the dashboard with npm ci && npm run build in frontend/.")
app = create_app()
app.mount("/", StaticFiles(directory=directory, html=True), name="dashboard")
