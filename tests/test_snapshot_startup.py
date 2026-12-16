import asyncio
import threading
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


def test_restore_runs_once_per_lifespan(monkeypatch, snapshot_path):
    api.store.save(snapshot_path)
    load = api.store.load
    restore_statuses = []

    def record_restore(path):
        restore_statuses.append(api.app.state.snapshot_autoload_status)
        return load(path)

    monkeypatch.setattr(api.store, "load", record_restore)
    for expected_restores in (1, 2):
        with TestClient(api.app) as client:
            for _ in range(2):
                response = client.get("/ready")
                assert response.status_code == 200
                assert response.json()["runtime"]["snapshot"]["autoload_status"] == "loaded"
            assert restore_statuses == ["pending"] * expected_restores
        assert restore_statuses == ["pending"] * expected_restores


def test_startup_awaits_restore_without_blocking_event_loop(monkeypatch, snapshot_path):
    api.store.save(snapshot_path)
    load = api.store.load

    async def scenario():
        loop = asyncio.get_running_loop()
        restore_started = asyncio.Event()
        release_restore = threading.Event()

        def gated_load(path):
            loop.call_soon_threadsafe(restore_started.set)
            assert release_restore.wait(timeout=5), "startup restore blocked the event loop"
            return load(path)

        async def run_startup():
            async with api.app.router.lifespan_context(api.app):
                assert api.app.state.snapshot_autoload_status == "loaded"

        monkeypatch.setattr(api.store, "load", gated_load)
        startup = asyncio.create_task(run_startup())
        try:
            await asyncio.wait_for(restore_started.wait(), timeout=5)
            assert not startup.done()
            assert api.app.state.snapshot_autoload_status == "pending"
        finally:
            release_restore.set()
            await asyncio.wait_for(startup, timeout=5)

    asyncio.run(scenario())


def test_strict_startup_records_failed_snapshot_and_raises(monkeypatch, snapshot_path):
    monkeypatch.setattr(api, "settings", replace(api.settings, fail_on_snapshot_error=True))
    snapshot_path.write_bytes(b"")

    with pytest.raises(InvalidSnapshotError, match="could not be decoded"):
        with TestClient(api.app):
            pytest.fail("strict startup accepted an invalid snapshot")

    assert api.app.state.snapshot_autoload_status == "failed"
