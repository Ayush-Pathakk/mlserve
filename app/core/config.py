import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKENDS = ("auto", "sklearn", "onnx")


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path
    active_model: str
    inference_backend: str
    log_level: str


def load_settings() -> Settings:
    backend = os.getenv("INFERENCE_BACKEND", "auto").lower()
    if backend not in BACKENDS:
        raise ValueError(f"INFERENCE_BACKEND must be one of {BACKENDS}, got {backend!r}")
    return Settings(
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR") or PROJECT_ROOT / "artifacts"),
        active_model=os.getenv("ACTIVE_MODEL", "v1"),
        inference_backend=backend,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
