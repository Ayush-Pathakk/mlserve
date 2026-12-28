"""Fixtures: fresh artifacts per test and a real Uvicorn server driven by httpx."""

import shutil
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
import uvicorn

from app.core.config import Settings
from app.main import create_app
from ml.export_onnx import export
from ml.train import load_split, train


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("trained")
    train(directory)
    export(directory)
    return directory


@pytest.fixture
def artifacts(trained_artifacts: Path, tmp_path: Path) -> Path:
    """A private copy that a test may damage."""
    return Path(shutil.copytree(trained_artifacts, tmp_path / "artifacts"))


@pytest.fixture
def sample() -> list[float]:
    return load_split()[1][0].tolist()


@pytest.fixture
def start_client(artifacts: Path) -> Iterator[Callable[..., httpx.Client]]:
    """Start the app after the test has had a chance to damage the artifacts."""
    running: list[tuple[uvicorn.Server, threading.Thread, httpx.Client]] = []

    def start(active: str = "v1", backend: str = "auto") -> httpx.Client:
        app = create_app(Settings(artifacts, active, backend, "INFO"))
        server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "server did not start"
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        client = httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False)
        client.app = app  # lets tests reach the registry to inject failures
        running.append((server, thread, client))
        return client

    yield start
    for server, thread, client in running:
        client.close()
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def client(start_client: Callable[..., httpx.Client]) -> httpx.Client:
    return start_client()
