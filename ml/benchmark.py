"""Compare scikit-learn and ONNX Runtime inference: `python -m ml.benchmark`."""

import argparse
import json
import os
import platform
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime
import sklearn

from app.core.config import PROJECT_ROOT, load_settings
from app.services.model_service import TOLERANCE, load_model
from ml.train import load_split

VERSION = "v2"
Predict = Callable[[np.ndarray], np.ndarray]


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def time_calls(predict: Predict, batches: list[np.ndarray]) -> list[float]:
    timings = []
    for batch in batches:
        start = time.perf_counter()
        predict(batch)
        timings.append((time.perf_counter() - start) * 1000)
    return timings


def summarize(timings_ms: list[float], batch_size: int) -> dict[str, float]:
    values = np.array(timings_ms)
    return {
        "average_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "throughput_rows_per_s": float(batch_size * len(values) / (values.sum() / 1000)),
    }


def measure(
    backends: dict[str, Predict], x: np.ndarray, batch_size: int, iterations: int, warmup: int
) -> dict[str, dict[str, float]]:
    """Alternate backend order between rounds so drift affects both equally."""
    rng = np.random.default_rng(0)
    batches = [x[rng.integers(0, len(x), batch_size)] for _ in range(iterations)]
    for predict in backends.values():
        time_calls(predict, batches[:warmup])
    timings: dict[str, list[float]] = {name: [] for name in backends}
    rounds = 10
    for index, chunk in enumerate(np.array_split(np.arange(iterations), rounds)):
        names = list(backends) if index % 2 == 0 else list(reversed(backends))
        for name in names:
            timings[name] += time_calls(backends[name], [batches[i] for i in chunk])
    return {name: summarize(values, batch_size) for name, values in timings.items()}


def run(artifacts_dir: Path, output: Path, iterations: int, warmup: int) -> dict:
    directory = artifacts_dir / f"model_{VERSION}"
    models = {name: load_model(directory, VERSION, name) for name in ("sklearn", "onnx")}
    backends = {name: model.predict_proba for name, model in models.items()}
    x_test = load_split()[1]
    baseline, optimized = backends["sklearn"](x_test), backends["onnx"](x_test)
    difference = float(np.abs(baseline - optimized).max())
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
        "method": {
            "model": f"{VERSION} {models['sklearn'].metadata['algorithm']}",
            "iterations": iterations,
            "warmup_iterations": warmup,
            "threads": "sklearn n_jobs=1, ONNX Runtime intra/inter op=1",
            "timed": "one predict_proba call in process; no HTTP or JSON",
        },
        "consistency": {
            "test_rows": len(x_test),
            "label_match_rate": float((baseline.argmax(1) == optimized.argmax(1)).mean()),
            "max_probability_difference": difference,
            "tolerance": TOLERANCE,
            "within_tolerance": difference <= TOLERANCE,
        },
        "results": {
            f"batch_{size}": measure(backends, x_test, size, iterations, warmup)
            for size in (1, 100)
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=load_settings().artifacts_dir)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports/benchmark_results.json")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(run(args.artifacts_dir, args.output, args.iterations, args.warmup), indent=2))
