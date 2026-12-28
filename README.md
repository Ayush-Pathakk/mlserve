# MLServe

CPU-only ML inference API with versioned scikit-learn models, ONNX Runtime, validated model switching and request metrics.

```mermaid
flowchart LR
  T[Train & export] --> A[(Model artifacts)]
  C[Client] --> F[FastAPI]
  F --> R[Model registry]
  R --> A
  R --> S[scikit-learn / ONNX Runtime]
  F --> M[Request metrics]
```

The demo uses scikit-learn's bundled breast cancer dataset (80/20 stratified split, seed 42). v1 is logistic regression with scaling; v2 is a 100-tree random forest. This is not a medical tool.

## Setup (Python 3.11)

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ml.train
.\.venv\Scripts\python.exe -m ml.export_onnx
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Linux/macOS:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ml.train
.venv/bin/python -m ml.export_onnx
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Training replaces any previous ONNX export. Run the export after training. Interactive API docs: http://127.0.0.1:8000/docs

## API

| Endpoint | Purpose |
|---|---|
| GET /health | Process liveness |
| GET /ready | Readiness (503 without a usable model) |
| GET /models | Versions, active/previous model and load errors |
| POST /models/activate | Validate and switch versions |
| POST /predict | Predict from exactly 30 finite features |
| GET /metrics | Request counts, failures and latency |

Example (use `curl.exe` on Windows):

```bash
curl http://127.0.0.1:8000/models
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@sample_request.json"
```

Artifacts are checksum-checked and smoke-tested before activation. If activation fails, the active model stays unchanged. When inference fails, the previous model can serve the request. See `.env.example` for configuration; set variables in the shell because the app does not automatically load `.env`.

## Benchmark

Saved Windows benchmark: [reports/benchmark_results.json](reports/benchmark_results.json), Python 3.11.9, four logical CPUs. For model v2, 100 warm-up calls and 1,000 timed `predict_proba` calls per batch, one thread per backend:

| Batch | scikit-learn mean (ms) | ONNX mean (ms) |
|---|---:|---:|
| 1 | 31.752 | 0.131 |
| 100 | 38.686 | 1.277 |

On the 114 held-out rows, labels matched and the maximum probability difference was 6.73e-7. Measurements are from an in-process run, not HTTP latency; hardware and results vary.

Run `python -m ml.benchmark` and `python -m pytest -q` using the virtual environment's Python. Tests train temporary artifacts and exercise the API, including model failure paths.

## Docker

Train and export the models first, then:

```bash
docker build -t mlserve .
docker run --rm -p 127.0.0.1:8000:8000 mlserve
```

## Limitations

- No authentication; do not expose it publicly.
- Run one Uvicorn worker: model switching and metrics are in-process and reset on restart.
- One row per request; no rate limiting.
- Joblib files can execute code. Load only trusted artifacts; checksums detect corruption, not tampering.
- Retrain after changing scikit-learn versions.
