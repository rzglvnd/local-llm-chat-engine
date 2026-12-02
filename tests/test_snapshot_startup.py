from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import app as api
from store import DocumentStore, InvalidSnapshotError


@pytest.fixture
def snapshot_path(monkeypatch, tmp_path):
    path = tmp_path / "startup.pkl"
    monkeypatch.setattr(api, "store", DocumentStore())
    monkeypatch.setattr(
        api, "settings", replace(api.settings, snapshot_path=str(path), autoload_snapshot=True),
    )
    original_status = api.app.state.snapshot_autoload_status
    api.app.state.snapshot_autoload_status = "pending"
    try:
        yield path
    finally:
        api.app.state.snapshot_autoload_status = original_status


@pytest.mark.parametrize("kind, expected_status, documents", [
    ("disabled", "disabled", 0),
    ("missing", "missing", 0),
    ("empty", "loaded", 0),
    ("populated", "loaded", 1),
    ("truncated", "failed", 0),
])
def test_readiness_reports_startup_snapshot_outcome(
    monkeypatch, snapshot_path, kind, expected_status, documents,
):
    autoload = kind != "disabled"
    monkeypatch.setattr(
        api, "settings",
        replace(
            api.settings, autoload_snapshot=autoload, fail_on_snapshot_error=kind != "truncated",
        ),
    )
    if kind in {"empty", "populated"}:
        backup = DocumentStore()
        if kind == "populated":
            backup.ingest([{"id": "restored", "text": "postgres recovery"}])
        backup.save(snapshot_path)
    elif kind in {"disabled", "truncated"}:
        snapshot_path.write_bytes(b"")

    with TestClient(api.app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["runtime"]["snapshot"] == {
        "path": str(snapshot_path), "autoload": autoload, "autoload_status": expected_status,
    }
    assert body["stores"]["tfidf"] == {"documents": documents, "index_ready": documents > 0}


def test_strict_startup_records_failed_snapshot_and_raises(monkeypatch, snapshot_path):
    monkeypatch.setattr(api, "settings", replace(api.settings, fail_on_snapshot_error=True))
    snapshot_path.write_bytes(b"")

    with pytest.raises(InvalidSnapshotError, match="could not be decoded"):
        with TestClient(api.app):
            pytest.fail("strict startup accepted an invalid snapshot")

    assert api.app.state.snapshot_autoload_status == "failed"
