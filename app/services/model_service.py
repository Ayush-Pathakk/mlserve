"""Load one model version from disk and validate it before it can be served.

Each version directory holds model.joblib, metadata.json and optionally model.onnx.
"""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import sklearn

N_FEATURES = 30
TOLERANCE = 1e-4


class ModelLoadError(Exception):
    """A model version is missing, corrupted, or fails validation."""


@dataclass(frozen=True)
class LoadedModel:
    version: str
    backend: str
    metadata: dict[str, Any]
    estimator: Any = None
    session: ort.InferenceSession | None = None

    def predict_proba(self, rows: np.ndarray) -> np.ndarray:
        if self.session is not None:
            feed = {self.session.get_inputs()[0].name: rows.astype(np.float32)}
            return self.session.run(["probabilities"], feed)[0]
        return self.estimator.predict_proba(rows)


def read_verified(path: Path, expected_sha256: str) -> bytes:
    """Read a file once and check its checksum, so the checked bytes are the loaded bytes."""
    if not path.is_file():
        raise ModelLoadError(f"missing artifact: {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ModelLoadError(f"corrupted artifact (checksum mismatch): {path.name}")
    return data


def create_session(data: bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def _validate(model: LoadedModel) -> None:
    """Run the stored smoke samples and compare with the outputs recorded at training."""
    samples = np.array(model.metadata["validation"]["inputs"], dtype=np.float64)
    expected = np.array(model.metadata["validation"]["probabilities"])
    actual = model.predict_proba(samples)
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=TOLERANCE):
        raise ModelLoadError("validation failed: outputs differ from the training record")


def load_model(version_dir: Path, version: str, backend: str) -> LoadedModel:
    """Return a validated model or raise ModelLoadError.

    Checksums detect corruption; they are not a security boundary. joblib files can
    execute code, so only load artifacts you trained yourself.
    """
    try:
        metadata = json.loads((version_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata["sklearn_version"] != sklearn.__version__:
            raise ModelLoadError(
                f"trained with scikit-learn {metadata['sklearn_version']}, "
                f"running {sklearn.__version__}; retrain the models"
            )
        if metadata["n_features"] != N_FEATURES:
            raise ModelLoadError(f"expected {N_FEATURES} features")
        files = metadata["files"]
        use_onnx = backend == "onnx" or (backend == "auto" and "model.onnx" in files)
        if use_onnx:
            if "model.onnx" not in files:
                raise ModelLoadError("no ONNX export; run `python -m ml.export_onnx`")
            data = read_verified(version_dir / "model.onnx", files["model.onnx"])
            model = LoadedModel(version, "onnx", metadata, session=create_session(data))
        else:
            data = read_verified(version_dir / "model.joblib", files["model.joblib"])
            estimator = joblib.load(io.BytesIO(data))
            model = LoadedModel(version, "sklearn", metadata, estimator=estimator)
        _validate(model)
    except ModelLoadError:
        raise
    except Exception as exc:  # any unreadable artifact must become a clean load error
        raise ModelLoadError(f"cannot load model: {type(exc).__name__}: {exc}") from exc
    return model
