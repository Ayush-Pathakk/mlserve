import json

import numpy as np
import pytest

from app.services.model_service import TOLERANCE, ModelLoadError, load_model
from ml.train import load_split, train


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_both_versions_load_and_predict(artifacts, version):
    model = load_model(artifacts / f"model_{version}", version, "sklearn")
    x_test = load_split()[1]
    assert model.predict_proba(x_test).shape == (len(x_test), 2)


def test_training_is_reproducible(trained_artifacts, tmp_path):
    train(tmp_path)
    for version in ("v1", "v2"):
        first, second = (
            json.loads((root / f"model_{version}" / "metadata.json").read_text())
            for root in (trained_artifacts, tmp_path)
        )
        assert first["validation"] == second["validation"]
        assert first["test_accuracy"] == second["test_accuracy"]


def test_onnx_matches_sklearn_on_test_set(artifacts):
    x_test = load_split()[1]
    directory = artifacts / "model_v2"
    baseline = load_model(directory, "v2", "sklearn").predict_proba(x_test)
    optimized = load_model(directory, "v2", "onnx").predict_proba(x_test)
    np.testing.assert_allclose(optimized, baseline, rtol=0, atol=TOLERANCE)
    np.testing.assert_array_equal(optimized.argmax(1), baseline.argmax(1))


def test_onnx_backend_without_export_fails(artifacts):
    with pytest.raises(ModelLoadError, match="no ONNX export"):
        load_model(artifacts / "model_v1", "v1", "onnx")


def _delete(path):
    path.unlink()


def _corrupt(path):
    path.write_bytes(b"not a model")


@pytest.mark.parametrize("filename", ["model.onnx", "metadata.json"])
@pytest.mark.parametrize("damage", [_delete, _corrupt])
def test_bad_candidate_keeps_active_model(artifacts, start_client, sample, filename, damage):
    client = start_client()
    damage(artifacts / "model_v2" / filename)
    response = client.post("/models/activate", json={"version": "v2"})
    assert response.status_code == 409
    assert "unchanged: v1" in response.json()["detail"]
    assert client.post("/predict", json={"features": sample}).json()["model_version"] == "v1"


@pytest.mark.parametrize("damage", [_delete, _corrupt])
def test_startup_falls_back_when_preferred_model_is_bad(artifacts, start_client, damage):
    damage(artifacts / "model_v2" / "model.onnx")
    client = start_client(active="v2")
    assert client.get("/health").json()["active_model"] == "v1"
    v2 = client.get("/models").json()["models"][1]
    assert v2["loaded"] is False and "artifact" in v2["error"]


def test_no_usable_model_is_not_ready(artifacts, start_client, sample):
    for version in ("v1", "v2"):
        _delete(artifacts / f"model_{version}" / "metadata.json")
    client = start_client()
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["status"] == "degraded"
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json={"features": sample}).status_code == 503


def test_wrong_outputs_fail_validation(artifacts):
    path = artifacts / "model_v1" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["validation"]["probabilities"] = [[0.5, 0.5]] * 5
    path.write_text(json.dumps(metadata))
    with pytest.raises(ModelLoadError, match="validation failed"):
        load_model(path.parent, "v1", "sklearn")
