"""Test configuration: import the service from lab10/, write request logs to a temporary folder."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))
os.environ.setdefault("LAB10_LOG_DIR", tempfile.mkdtemp(prefix="lab10-test-logs-"))


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:      # runs the lifespan handler: model loaded once for the whole session
        yield c


@pytest.fixture(scope="session")
def fixed():
    import numpy as np

    d = np.load(LAB_DIR / "tests" / "data" / "fixed_1000.npz")
    return d["images"].astype("float32") / 255.0, d["labels"]
