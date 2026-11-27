"""Test configuration: all generated files go to a temporary directory; the Cuprite originals are read-only."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="hypermineral_tests_"))
for k in ("UPLOAD_DIR", "MODEL_DIR", "RESULT_DIR"):
    os.environ[f"HM_{k}"] = str(_TMP / k.lower())
os.environ["HM_LIBRARY_DIR"] = str(_TMP / "library")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

TINY_TRAIN = dict(epochs_stage1=4, epochs_stage2=2, n_synthetic=4000, batch_size=256, device="cpu", patience=50)


@pytest.fixture(scope="session")
def tmp_root():
    return _TMP


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


@pytest.fixture(scope="session")
def cuprite(client):
    r = client.post("/api/datasets/sample/cuprite")
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="session")
def cuprite_model(client, cuprite):
    import time
    r = client.post("/api/model/train", json={"dataset_id": cuprite["id"], **TINY_TRAIN})
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    for _ in range(600):
        s = client.get(f"/api/model/training-status/{jid}").json()
        if s["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    assert s["status"] == "completed", s.get("error")
    return s


@pytest.fixture(scope="session")
def cuprite_result(client, cuprite, cuprite_model):
    import time
    r = client.post("/api/unmixing/predict", json={"dataset_id": cuprite["id"],
                                                   "model_id": cuprite_model["result"]["model_id"], "device": "cpu"})
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    for _ in range(600):
        s = client.get(f"/api/unmixing/status/{jid}").json()
        if s["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    assert s["status"] == "completed", s.get("error")
    return s["result"]
