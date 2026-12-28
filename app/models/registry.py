import logging
import threading
from pathlib import Path

from app.services.model_service import LoadedModel, ModelLoadError, load_model

logger = logging.getLogger(__name__)
VERSIONS = ("v1", "v2")


class UnknownVersionError(Exception):
    """The requested version is not registered."""


class ModelRegistry:
    """Holds the active model and the previously active one.

    Readers take a reference to an immutable LoadedModel, so a switch never
    affects a request that is already running.
    """

    def __init__(self, artifacts_dir: Path, backend: str) -> None:
        self._artifacts_dir = artifacts_dir
        self._backend = backend
        self._lock = threading.Lock()
        self._active: LoadedModel | None = None
        self._previous: LoadedModel | None = None
        self.errors: dict[str, str] = {}

    def _load(self, version: str) -> LoadedModel:
        try:
            model = load_model(self._artifacts_dir / f"model_{version}", version, self._backend)
        except ModelLoadError as exc:
            self.errors[version] = str(exc)
            logger.error("model %s failed to load: %s", version, exc)
            raise
        self.errors.pop(version, None)
        return model

    def load_initial(self, preferred: str) -> None:
        """Validate every version at startup and activate the preferred working one."""
        loaded: dict[str, LoadedModel] = {}
        for version in VERSIONS:
            try:
                loaded[version] = self._load(version)
            except ModelLoadError:
                continue
        order = sorted(loaded, key=lambda v: v != preferred)
        self._active = loaded[order[0]] if order else None
        self._previous = loaded[order[1]] if len(order) > 1 else None
        if self._active is None:
            logger.error("no model could be loaded; service is not ready")
        elif self._active.version != preferred:
            logger.warning("preferred model %s unavailable, using %s", preferred, self._active.version)

    def activate(self, version: str) -> LoadedModel:
        """Load and validate the candidate first; swap only if that succeeds."""
        if version not in VERSIONS:
            raise UnknownVersionError(version)
        with self._lock:
            candidate = self._load(version)
            if self._active is not None and self._active.version != version:
                self._previous = self._active
            self._active = candidate
            logger.info("active model is now %s (%s)", version, candidate.backend)
            return candidate

    @property
    def active(self) -> LoadedModel | None:
        return self._active

    @property
    def previous(self) -> LoadedModel | None:
        return self._previous

    def describe(self) -> list[dict]:
        active, previous = self._active, self._previous
        loaded = {m.version: m for m in (previous, active) if m is not None}
        result = []
        for version in VERSIONS:
            model = loaded.get(version)
            result.append(
                {
                    "version": version,
                    "active": active is not None and active.version == version,
                    "previous": previous is not None and previous.version == version,
                    "loaded": model is not None,
                    "backend": model.backend if model else None,
                    "algorithm": model.metadata["algorithm"] if model else None,
                    "accuracy": model.metadata["test_accuracy"] if model else None,
                    "error": self.errors.get(version),
                }
            )
        return result
