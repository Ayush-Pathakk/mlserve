import json

import pytest


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"features": []},
        {"features": [1.0] * 29},
        {"features": [1.0] * 31},
        {"features": [1.0] * 29 + ["1.0"]},
        {"features": [1.0] * 29 + [None]},
        {"features": [1.0] * 29 + [True]},
        {"features": [1.0] * 29 + [1e39]},
        {"features": [1.0] * 30, "extra": 1},
    ],
)
def test_invalid_payload_returns_422(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["msg"] and "input" not in error


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(client, token):
    body = '{"features": [' + "1.0, " * 29 + token + "]}"
    response = client.post(
        "/predict", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    json.loads(response.text)


def test_malformed_json_returns_422(client):
    response = client.post(
        "/predict", content="{oops", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


def test_wrong_method_returns_405(client):
    assert client.get("/predict").status_code == 405
