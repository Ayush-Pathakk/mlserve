# MLServe

**[Try the live interactive demo](https://ayush-mlserve.streamlit.app/)** — free, no login required. Explore model switching and real CPU inference in an educational sandbox.

A FastAPI service that serves two scikit-learn models and compares scikit-learn inference with ONNX Runtime.

- v1: Logistic regression.
- v2: Random forest, with an ONNX export.
- Switch between versions without restarting the service.
- Track prediction counts and response times.

The models use scikit-learn's built-in breast cancer dataset for demonstration only. This is not a medical tool.

## Run locally

Python 3.11 is required. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS, activate with `source .venv/bin/activate`. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` instead of `python` in the commands below.

```bash
python -m pip install -r requirements.txt
python -m ml.train
python -m ml.export_onnx
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs to try the API. Run the ONNX export again whenever you retrain.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Check if the app is running |
| GET | /ready | Check if a model is ready |
| GET | /models | List model versions |
| POST | /models/activate | Select a model version |
| POST | /predict | Predict from 30 input features |
| GET | /metrics | View prediction metrics |

Use `sample_request.json` as an example input. Optional settings are shown in `.env.example`; set them as environment variables.

## Results

The [saved benchmark](reports/benchmark_results.json) measured mean single-row latency of 31.752 ms with scikit-learn and 0.131 ms with ONNX Runtime, on Windows and using one thread per backend. Predictions matched on all 114 held-out rows. These are local model calls, not API timings.

```bash
python -m ml.benchmark
python -m pytest -q
```

## Docker (optional)

Train and export first, then run:

```bash
docker build -t mlserve .
docker run --rm -p 127.0.0.1:8000:8000 mlserve
```

This is a local demo. It has no authentication, and metrics reset on restart. Use one worker and only load your own trusted model artifacts.

## Interactive demo

The Streamlit playground uses the original request schema, model registry, inference and
metrics services. It trains and exports small, deterministic CPU demo models in a temporary
directory using the dataset bundled with scikit-learn. No API keys or artifact uploads are
needed, and each browser session has its own model selection and request counters.

```bash
python -m pip install -r demo/requirements.txt
streamlit run demo/app.py
```

To deploy free on Streamlit Community Cloud, select this public repo, the main branch, and
`demo/app.py` as the main file (Python 3.11). The saved Windows benchmark and live runtime
comparison are clearly distinguished. This is an educational model-serving sandbox, not
a medical tool.
