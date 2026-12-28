"""Train and save two model versions: `python -m ml.train`."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import load_settings

SEED = 42


def load_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic split of the dataset bundled with scikit-learn (no download)."""
    data = load_breast_cancer()
    return train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
    )


def build_models() -> dict[str, Any]:
    return {
        "v1": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "v2": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED, n_jobs=1),
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_version(
    directory: Path, version: str, model: Any, x_test: np.ndarray, y_test: np.ndarray
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.onnx").unlink(missing_ok=True)  # an old export would be stale
    joblib.dump(model, directory / "model.joblib", compress=3)
    samples = x_test[:5]
    metadata = {
        "version": version,
        "algorithm": type(model[-1] if hasattr(model, "steps") else model).__name__,
        "dataset": "sklearn.datasets.load_breast_cancer",
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "n_features": x_test.shape[1],
        "class_names": load_breast_cancer().target_names.tolist(),
        "test_accuracy": float((model.predict(x_test) == y_test).mean()),
        "validation": {
            "inputs": samples.tolist(),
            "probabilities": model.predict_proba(samples).tolist(),
        },
        "files": {"model.joblib": sha256(directory / "model.joblib")},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def train(artifacts_dir: Path) -> None:
    x_train, x_test, y_train, y_test = load_split()
    for version, model in build_models().items():
        model.fit(x_train, y_train)
        metadata = save_version(artifacts_dir / f"model_{version}", version, model, x_test, y_test)
        print(f"{version}: {metadata['algorithm']} test accuracy {metadata['test_accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=load_settings().artifacts_dir)
    train(parser.parse_args().artifacts_dir)
