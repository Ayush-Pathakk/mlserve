import dataclasses

import pytest


def test_startup_health_and_readiness(client):
    expected = {"status": "ok", "ready": True, "active_model": "v1"}
    assert client.get("/health").json() == expected
    assert client.get("/ready").status_code == 200


def test_valid_prediction(client, sample):
    body = client.post("/predict", json={"features": sample}).json()
    assert body["prediction"] in (0, 1)
    assert body["class_name"] in ("malignant", "benign")
    assert sum(body["probabilities"]) == pytest.approx(1, abs=1e-5)
    assert (body["model_version"], body["backend"]) == ("v1", "sklearn")
    assert body["inference_ms"] >= 0 and body["fallback_used"] is False



def test_list_models(client):
    models = client.get("/models").json()["models"]
    assert [m["version"] for m in models] == ["v1", "v2"]
    assert all(m["loaded"] for m in models)
    assert [m["active"] for m in models] == [True, False]


def test_switch_models(client, sample):
    response = client.post("/models/activate", json={"version": "v2"})
    assert response.status_code == 200
    v1, v2 = response.json()["models"]
    assert v2["active"] and v1["previous"]
    body = client.post("/predict", json={"features": sample}).json()
    assert (body["model_version"], body["backend"]) == ("v2", "onnx")
    assert client.post("/models/activate", json={"version": "v1"}).status_code == 200
    assert client.get("/health").json()["active_model"] == "v1"


def test_unknown_version(client):
    response = client.post("/models/activate", json={"version": "v9"})
    assert response.status_code == 404
    assert "v9" in response.json()["detail"]


def test_fallback_when_active_model_fails_at_inference(client, sample):
    assert client.post("/models/activate", json={"version": "v2"}).status_code == 200

    class Broken:
        def get_inputs(self):
            raise RuntimeError("boom")

    registry = client.app.state.registry
    registry._active = dataclasses.replace(registry.active, session=Broken())
    body = client.post("/predict", json={"features": sample}).json()
    assert body["model_version"] == "v1" and body["fallback_used"] is True

    registry._previous = None
    response = client.post("/predict", json={"features": sample})
    assert response.status_code == 503
    assert "no model" in response.json()["detail"]


def test_metrics_count_successes_and_failures(client, sample):
    client.post("/predict", json={"features": sample})
    client.post("/predict", json={"features": [1.0]})
    client.get("/health")
    metrics = client.get("/metrics").json()
    assert metrics["total_requests"] == 2
    assert metrics["successful_predictions"] == 1
    assert metrics["failed_requests"] == 1
    assert 0 < metrics["average_latency_ms"] <= metrics["max_latency_ms"]


def test_unexpected_error_is_a_clean_500_and_counted(client, sample, monkeypatch):
    def explode(*_):
        raise RuntimeError("secret detail")

    monkeypatch.setattr("app.services.inference_service.predict", explode)
    response = client.post("/predict", json={"features": sample})
    assert response.status_code == 500
    assert response.json() == {"detail": "internal server error"}
    assert client.get("/metrics").json()["failed_requests"] == 1
