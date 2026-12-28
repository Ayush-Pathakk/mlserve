"""Export the random forest (v2) to ONNX: `python -m ml.export_onnx`."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from skl2onnx import to_onnx

from app.core.config import load_settings
from app.services.model_service import TOLERANCE, create_session
from ml.train import load_split, sha256

VERSION = "v2"


def export(artifacts_dir: Path) -> Path:
    """Convert, verify on the whole test set, then publish the file and its checksum."""
    directory = artifacts_dir / f"model_{VERSION}"
    model = joblib.load(directory / "model.joblib")
    x_test = load_split()[1]
    onnx_model = to_onnx(
        model, x_test[:1].astype(np.float32), options={"zipmap": False}
    )
    data = onnx_model.SerializeToString()

    session = create_session(data)
    feed = {session.get_inputs()[0].name: x_test.astype(np.float32)}
    difference = np.abs(session.run(["probabilities"], feed)[0] - model.predict_proba(x_test)).max()
    if difference > TOLERANCE:
        raise RuntimeError(f"ONNX output differs by {difference:.2e}, tolerance {TOLERANCE}")

    target = directory / "model.onnx"
    target.write_bytes(data)
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["files"]["model.onnx"] = sha256(target)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"exported {VERSION} to ONNX, max probability difference {difference:.2e}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=load_settings().artifacts_dir)
    export(parser.parse_args().artifacts_dir)
