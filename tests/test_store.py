import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import app as api
import store as store_module
from local_llm_chat_engine.store import DocumentStore, EmptyVocabularyError, InvalidSnapshotError


def test_ingest_and_search():
    store = DocumentStore()
    docs = [
        {"id": "1", "text": "This document is about machine learning and transformers."},
        {"id": "2", "text": "This text discusses databases, SQL, and performance."},
        {"id": "3", "text": "Notes on LLM evaluation and retrieval-augmented generation."},
    ]
    store.ingest(docs)
    res = store.search("transformers and LLMs", k=2)
    assert len(res) == 2
    # top result should be doc 1 or 3
    ids = {r["id"] for r in res}
    assert ids <= {"1", "3"}


def test_failed_ingest_preserves_live_store_and_allows_retry():
    store = DocumentStore()
    store.ingest([{"id": "one", "text": "postgres recovery", "metadata": {"version": 1}}])
    previous_results = store.search("postgres recovery", k=2)
    previous_stats = store.stats()

    with pytest.raises(EmptyVocabularyError):
        store.ingest([
            {"id": "one", "text": "the and", "metadata": {"version": 2}},
            {"id": "two", "text": "the or"},
        ])

    assert store.stats() == previous_stats
    assert store.search("postgres recovery", k=2) == previous_results

    retry = store.ingest([
        {"id": "one", "text": "postgres recovery guide", "metadata": {"version": 2}},
        {"id": "two", "text": "python interpreter"},
    ])
    assert retry.pop("time_s") >= 0
    assert retry == {"received": 2, "ingested": 1, "updated": 1, "total": 2}
    first, second = store.search("postgres recovery", k=2)
    assert (first["id"], first["text"], first["metadata"]) == (
        "one", "postgres recovery guide", {"version": 2},
    )
    assert second["id"] == "two"


def test_save_captures_documents_before_concurrent_ingest(monkeypatch, tmp_path):
    store = DocumentStore()
    store.ingest([{"id": "one", "text": "original text", "metadata": {"version": 1}}])
    snapshot_path = tmp_path / "store.pkl"
    dump = store_module.pickle.dump
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(
        api, "settings", replace(api.settings, api_key="test-key", autoload_snapshot=False)
    )

    with ThreadPoolExecutor(max_workers=1) as workers:
        def dump_after_ingest(data, file, protocol):
            ingest = workers.submit(store.ingest, [
                {"id": "one", "text": "updated text", "metadata": {"version": 2}},
                {"id": "two", "text": "new text"},
            ])
            assert ingest.result(timeout=5)["total"] == 2
            dump(data, file, protocol=protocol)

        monkeypatch.setattr(store_module.pickle, "dump", dump_after_ingest)
        with TestClient(api.app) as client:
            saved = client.post(
                "/snapshot/save",
                json={"path": str(snapshot_path)},
                headers={"X-API-Key": "test-key"},
            )
        assert saved.status_code == 200
        assert saved.json() == {"saved": str(snapshot_path), "documents": 1}

    restored = DocumentStore()
    assert restored.load(snapshot_path) == 1
    assert store.stats()["documents"] == 2
    assert restored.stats()["documents"] == 1
    hit, = restored.search("original text", k=1)
    assert hit["id"] == "one"
    assert hit["text"] == "original text"
    assert hit["metadata"] == {"version": 1}


def test_save_replaces_existing_snapshot_after_serialization(monkeypatch, tmp_path):
    store = DocumentStore()
    snapshot = tmp_path / "store.pkl"
    store.ingest([{"id": "one", "text": "original text"}])
    assert store.save(snapshot) == 1
    previous = snapshot.read_bytes()
    store.ingest([{"id": "two", "text": "postgres replication"}])
    dump = store_module.pickle.dump

    def observe_dump(data, file, protocol):
        dump(data, file, protocol=protocol)
        assert snapshot.read_bytes() == previous

    monkeypatch.setattr(store_module.pickle, "dump", observe_dump)
    assert store.save(snapshot) == 2
    assert list(tmp_path.iterdir()) == [snapshot]
    restored = DocumentStore()
    assert restored.load(snapshot) == 2
    hit, = restored.search("postgres replication", k=1)
    assert hit["id"] == "two"


@pytest.mark.parametrize("failure_stage", ["write", "replace"])
def test_failed_save_preserves_previous_snapshot(monkeypatch, tmp_path, failure_stage):
    store = DocumentStore()
    snapshot = tmp_path / "store.pkl"
    store.ingest([{"id": "one", "text": "original text"}])
    store.save(snapshot)
    previous = snapshot.read_bytes()
    store.ingest([{"id": "two", "text": "new text"}])
    failure = OSError(f"injected {failure_stage} failure")

    def fail_write(data, file, protocol):
        file.write(b"partial snapshot data")
        raise failure

    def fail_replace(source, destination):
        raise failure

    with monkeypatch.context() as patch:
        if failure_stage == "write":
            patch.setattr(store_module.pickle, "dump", fail_write)
        else:
            patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError) as raised:
            store.save(snapshot)

    assert raised.value is failure
    assert snapshot.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [snapshot]
    restored = DocumentStore()
    assert restored.load(snapshot) == 1


def test_failed_snapshot_rebuild_preserves_live_store(tmp_path):
    store = DocumentStore()
    store.ingest([
        {"id": "one", "text": "postgres replication", "metadata": {"version": 1}},
        {"id": "two", "text": "python interpreter"},
    ])
    previous_results = store.search("postgres replication", k=2)
    previous_stats = store.stats()
    snapshot = tmp_path / "stop-words.pkl"
    snapshot.write_bytes(store_module.pickle.dumps({
        "ids": ["candidate"], "docs": ["the and"], "metadatas": [{}],
    }))

    with pytest.raises(EmptyVocabularyError):
        store.load(snapshot)

    assert store.search("postgres replication", k=2) == previous_results
    assert store.stats() == previous_stats
    update = store.ingest([{"id": "one", "text": "postgres logical replication"}])
    assert update["updated"] == 1
    assert update["total"] == 2


@pytest.mark.parametrize("snapshot, message", [
    pytest.param([], "must be a dictionary", id="invalid-root"),
    pytest.param({}, "must contain ids, docs, and metadatas lists", id="missing-fields"),
    pytest.param(
        {"ids": ["one"], "docs": "postgres recovery", "metadatas": [{}]},
        "must contain ids, docs, and metadatas lists", id="invalid-list",
    ),
    pytest.param(
        {
            "ids": ["one"],
            "docs": ["postgres recovery", "python interpreter"],
            "metadatas": [{}, {}],
        },
        "lists must have the same length", id="missing-id",
    ),
    pytest.param(
        {"ids": ["one"], "docs": ["postgres recovery"], "metadatas": []},
        "lists must have the same length", id="missing-metadata",
    ),
    pytest.param(
        {"ids": ["one"], "docs": [None], "metadatas": [{}]},
        "document texts must be strings", id="invalid-text",
    ),
    pytest.param(
        {
            "ids": [1, "1"],
            "docs": ["postgres recovery", "python interpreter"],
            "metadatas": [{}, {}],
        },
        "IDs must be unique", id="duplicate-normalized-id",
    ),
])
def test_restore_rejects_invalid_snapshot_before_fitting(monkeypatch, tmp_path, snapshot, message):
    store = DocumentStore()
    store.ingest([{"id": "live", "text": "postgres backup", "metadata": {"version": 1}}])
    before = store.search("postgres backup", k=2)
    stats = store.stats()
    path = tmp_path / "invalid.pkl"
    path.write_bytes(store_module.pickle.dumps(snapshot))

    def unexpected_fit(self):
        pytest.fail("restore tried to fit an invalid snapshot")

    monkeypatch.setattr(DocumentStore, "_rebuild_vectorizer", unexpected_fit)
    with pytest.raises(InvalidSnapshotError, match=message):
        store.load(path)

    assert store.stats() == stats
    assert store.search("postgres backup", k=2) == before


def test_restore_accepts_empty_saved_snapshot(tmp_path):
    path = tmp_path / "empty.pkl"
    assert DocumentStore().save(path) == 0

    store = DocumentStore()
    store.ingest([{"id": "live", "text": "postgres backup"}])
    assert store.load(path) == 0
    assert store.stats() == {"documents": 0, "index_ready": False}
    assert store.search("postgres backup") == []


def test_restore_normalizes_legacy_numeric_id(tmp_path):
    path = tmp_path / "legacy.pkl"
    path.write_bytes(store_module.pickle.dumps({
        "ids": [7], "docs": ["postgres recovery"], "metadatas": [{"source": "legacy"}],
    }))

    store = DocumentStore()
    assert store.load(path) == 1
    hit, = store.search("postgres recovery", k=1)
    assert hit["id"] == "7"
    assert hit["metadata"] == {"source": "legacy"}
