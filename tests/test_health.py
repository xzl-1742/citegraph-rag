"""Day 1 smoke tests for /health endpoint and corpus snippet macro expansion."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from citegraph.main import create_app


def test_health_ok() -> None:
    app = create_app()
    with (
        patch(
            "citegraph.api.routes.health.check_postgres_health",
            new=AsyncMock(return_value={"status": "ok", "latency_ms": 1.2, "pgvector_version": "0.7.4"}),
        ),
        patch(
            "citegraph.api.routes.health.check_redis_health",
            new=AsyncMock(return_value={"status": "ok", "latency_ms": 0.4}),
        ),
        TestClient(app) as client,
    ):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["components"]["postgres"]["pgvector_version"] == "0.7.4"
        assert body["components"]["redis"]["status"] == "ok"


def test_health_degraded_returns_503() -> None:
    app = create_app()
    with (
        patch(
            "citegraph.api.routes.health.check_postgres_health",
            new=AsyncMock(return_value={"status": "down", "error": "connection refused"}),
        ),
        patch(
            "citegraph.api.routes.health.check_redis_health",
            new=AsyncMock(return_value={"status": "ok", "latency_ms": 0.5}),
        ),
        TestClient(app) as client,
    ):
        resp = client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"


def test_fastapi_include_macro_expansion(tmp_path: Path) -> None:
    import sys

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    from fetch_corpus import expand_fastapi_includes

    docs_src = tmp_path / "docs_src" / "deps"
    docs_src.mkdir(parents=True)
    sample_py = docs_src / "tutorial001.py"
    sample_py.write_text(
        "from fastapi import Depends, FastAPI\n\napp = FastAPI()\n\ndef common_params():\n    return {}\n",
        encoding="utf-8",
    )

    docs_dir = tmp_path / "docs" / "en" / "docs" / "tutorial"
    docs_dir.mkdir(parents=True)
    md_file = docs_dir / "dependencies.md"
    raw_md = "# Dependencies\n\n{* ../../../../docs_src/deps/tutorial001.py ln[1:3] *}\n"
    md_file.write_text(raw_md, encoding="utf-8")

    expanded = expand_fastapi_includes(raw_md, md_file)
    assert "```python" in expanded
    assert "from fastapi import Depends, FastAPI" in expanded
    assert "def common_params" not in expanded  # sliced to ln[1:3]
