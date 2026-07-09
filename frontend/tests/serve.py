"""Serve the built UI with a fresh, temporary SQLite workspace for browser tests."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from fastapi.staticfiles import StaticFiles

frontend = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(frontend.parent))
from realitydiff.api import create_app

if __name__ == "__main__":
    os.environ.update(RD_PROFILE="demo", RD_SEARCH_MODE="hash", RD_VLM_MODE="template",
                      RD_VLM_SEND_IMAGES="0")
    with TemporaryDirectory(prefix="realitydiff-browser-") as data_dir:
        api = create_app(root=data_dir, database_url="")
        api.mount("/", StaticFiles(directory=frontend / "dist", html=True), name="dashboard")
        uvicorn.run(api, host="127.0.0.1", port=18131)
