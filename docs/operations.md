# Operations Runbook

Service run command:

```bash
uvicorn app:app --host 0.0.0.0 --port 8001
```

Health checks

- `GET /health` for liveness.
- `GET /ready` for backend availability status.

`/ready` awaits status collection in the framework's shared thread pool. TF-IDF
statistics acquire the store lock, which can be held by a chat retrieval worker.
Readiness waits for that lock in a worker so the wait itself does not block the
event loop or prevent `/health` from responding. Successful status collection
returns HTTP 200. An unhandled status-collection failure returns HTTP 500.
The endpoint reports backend state and availability flags, not active provider
connectivity or a new readiness policy.

After startup, check `runtime.snapshot.autoload_status` for the automatic restore
outcome. With `LOCAL_LLM_FAIL_ON_SNAPSHOT_ERROR=false`, a failed restore is
reported as `failed` and `/ready` can return HTTP 200. With strict mode enabled,
a restore error aborts startup. A missing file is reported as `missing` in either
mode. A valid empty snapshot reports `loaded` with zero documents.
File reads and index rebuilding run in a worker thread. The server waits for
the restore outcome before startup completes. The FastAPI lifespan handler resets
the autoload outcome to `pending` and attempts the configured restore once each
time the application starts. Tests enter this lifecycle with `with TestClient(app)`
or the application's lifespan context manager.

This adds no probe deadline or fail-fast response. Readiness can still wait for
worker capacity or the store lock. Other endpoints that perform synchronous
work or acquire the lock on the event loop can still delay liveness.

`tests/test_readiness_concurrency.py` holds the real store lock in another thread
and verifies that `/health` responds while `/ready` is pending. After releasing
the lock, it checks the readiness response and store statistics. A separate case
checks status-collection failure. These controlled ordering checks do not
measure production probe latency or establish behavior under worker exhaustion.

TF-IDF search

`/search` and the TF-IDF fallback in `/search_auto` run scoring and wait for the
store lock in the shared thread pool. Search latency still depends on worker
availability and store contention. The optional FAISS and embeddings search
paths run synchronously on the event loop.

`tests/test_search_concurrency.py` verifies that `/health` responds while either
TF-IDF route waits for the real store lock. It then releases the lock and
checks the ranked results, the configured `k` limit, and the fallback label.

TF-IDF ingestion

`/ingest` runs document updates and index rebuilds on a dedicated worker. It
allows one active batch and one waiting request per process. Excess requests
return HTTP 503 before dispatch. Cancelling a waiting request frees its slot.
Once a batch reaches the worker, it holds the slot until execution finishes.

Ingestion holds a writer lock from copying the current corpus through fitting
the candidate index and publishing it. Search can use the previous corpus while
the fit runs. On success, the documents and index switch together under the lock
used by search. A failed fit leaves the previous corpus searchable. The two
versions can occupy memory at the same time during the rebuild.

The writer lock also covers reset and restore publication. An ingest waiting
for that lock starts from the corpus published by the preceding writer.
Ingestion and snapshot operations have separate workers and queues. A search
can keep reading during a rebuild, and publication can wait for that search
to finish.

Rate limiting

- Enable with `LOCAL_LLM_RATE_LIMIT_ENABLED=true`.
- Tune throughput with `LOCAL_LLM_RATE_LIMIT_REQUESTS_PER_MINUTE`.
- Keep `/health` and `/ready` exempt (default behavior).

Recommended startup sequence

1. Start service.
2. Verify `GET /ready` returns `status=ok`.
3. Ingest a small known dataset.
4. Run `POST /search` smoke query.

Incident checklist

- `5xx` spike:
  - Check adapter availability (`/ready`).
  - Validate upstream key/env configuration.
  - Temporarily route traffic to `model=echo` if remote model is failing.
- `429` spike:
  - Review current caller traffic patterns.
  - Increase request budget if legitimate traffic is being throttled.
  - Ensure probes and internal callbacks use exempt endpoints where appropriate.
- Empty retrieval results:
  - Confirm documents were ingested.
  - Check `k` values and query quality.
  - Validate expected backend (`/search_auto`).
- Snapshot failures:
  - Verify write permissions for `LOCAL_LLM_SNAPSHOT_PATH`.

Backup and restore

- Save: `POST /snapshot/save`
- Restore: `POST /snapshot/load`
- Store snapshots in a durable volume when running in containers.
- Save copies the document lists under the store lock, then serializes the
  captured state. Ingestion can continue while that copy is being written.
- Save writes and closes a temporary file in the destination directory before
  atomically replacing the snapshot. A write or replacement error preserves the
  previous file. The process needs write access to the destination directory.
  Power-loss durability would require additional filesystem synchronization.
- Restore checks that the decoded `ids`, `docs`, and `metadatas` lists have the
  same length, document texts are strings, and IDs are unique after conversion
  to strings. Three empty lists restore an empty corpus. Restore fits the
  replacement before acquiring both store locks to install it. A read,
  validation, or rebuild failure leaves the current index searchable. A
  successful restore supersedes ingestion that finished before the swap.
  Both indexes can be in memory during the rebuild.
- Snapshot responses count the documents captured by save or installed by load.
- A dedicated worker executes one HTTP snapshot operation at a time per process.
  Directory creation, file checks, serialization, and index rebuilding run on
  that worker. Save and restore share one waiting slot, and excess requests get
  HTTP 503. Cancelling a request while it waits frees the slot before any work
  is submitted. After submission, the worker holds its slot until it finishes.

When request logging is enabled, each completed snapshot worker operation emits
a `snapshot_complete` record with its request ID, action, and outcome. Match the
ID to the `X-Request-ID` response header or the request log. `queue_ms` covers
the time from the admission attempt to worker start, including the handoff to
the executor. `worker_ms` covers file I/O and any index rebuild.
High queue time points to earlier work occupying the worker. High worker time
points to the operation itself. The worker records completion even if the caller
has stopped waiting. Requests rejected with `503` appear in the request log.
