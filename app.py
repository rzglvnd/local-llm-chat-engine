import json
import logging
import os
import time
from contextlib import asynccontextmanager
from functools import partial
from threading import Lock
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Literal, Optional
from uuid import uuid4

from anyio import CancelScope
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from bounded_worker import BoundedWorker, WorkerQueueFull
from engine import EchoModel
from rate_limit import InMemoryRateLimiter
from settings import load_settings
from store import DocumentStore, EmptyVocabularyError, InvalidSnapshotError

settings = load_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("local_llm_chat_engine")

# embedding/FAISS optional backends
try:
    from faiss_store import FaissStore
    faiss_available = True
    try:
        faiss_store = FaissStore()
    except Exception:
        faiss_store = None
        faiss_available = False
except Exception:
    faiss_store = None
    faiss_available = False

try:
    from embeddings import EmbeddingStore
    embeddings_available = True
    embedding_store = None
    try:
        embedding_store = EmbeddingStore()
    except Exception:
        embedding_store = None
        embeddings_available = False
except Exception:
    embedding_store = None
    embeddings_available = False

# model adapters
try:
    from adapters.openai_adapter import OpenAIAdapter
    openai_adapter_available = True
except Exception:
    OpenAIAdapter = None
    openai_adapter_available = False

try:
    from adapters.huggingface_adapter import HuggingFaceAdapter
    hf_adapter_available = True
except Exception:
    HuggingFaceAdapter = None
    hf_adapter_available = False


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.snapshot_autoload_status = "pending"
    await startup_load_snapshot()
    yield


app = FastAPI(title="Local LLM Chat Engine", lifespan=lifespan)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

store = DocumentStore()
model = EchoModel()
# Keep filesystem work and TF-IDF rebuilds away from chat and search workers.
_snapshot_worker = BoundedWorker("Snapshot", logger)
_ingest_worker = BoundedWorker("Ingestion", logger)
_snapshot_clock = time.perf_counter

app.state.rate_limiter = InMemoryRateLimiter(
    limit=settings.rate_limit_requests_per_minute,
    window_seconds=settings.rate_limit_window_seconds,
    enabled=settings.rate_limit_enabled,
)
rate_limit_exempt_paths = set(settings.rate_limit_exempt_paths or [])
rate_limit_exempt_paths.update({"/health", "/ready"})
app.state.rate_limit_exempt_paths = rate_limit_exempt_paths
app.state.snapshot_autoload_status = "pending"


async def startup_load_snapshot() -> None:
    if not settings.autoload_snapshot:
        app.state.snapshot_autoload_status = "disabled"
        return

    snapshot_path = settings.snapshot_path
    try:
        documents = await run_in_threadpool(store.load, snapshot_path)
    except Exception as error:
        if isinstance(error, FileNotFoundError) and error.filename == snapshot_path:
            app.state.snapshot_autoload_status = "missing"
            logger.info("snapshot autoload skipped: file does not exist (%s)", snapshot_path)
            return
        app.state.snapshot_autoload_status = "failed"
        logger.exception("snapshot autoload failed for %s", snapshot_path)
        if settings.fail_on_snapshot_error:
            raise
    else:
        app.state.snapshot_autoload_status = "loaded"
        logger.info("snapshot autoloaded from %s with %s docs", snapshot_path, documents)


def _model_dump(model_obj: BaseModel) -> Dict[str, Any]:
    if hasattr(model_obj, "model_dump"):
        return model_obj.model_dump(exclude_none=True)
    return model_obj.dict(exclude_none=True)


def _sanitize_k(k: int) -> int:
    return max(1, min(k, settings.max_k))


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    k: int = Field(default=settings.default_k, ge=1)
    model: Literal["echo", "openai", "hf"] = "echo"


class DocumentInput(BaseModel):
    id: Optional[str] = None
    text: Optional[str] = None
    content: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: List[DocumentInput] = Field(min_length=1)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=settings.default_k, ge=1)


class SnapshotRequest(BaseModel):
    path: Optional[str] = None


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _normalize_documents(items: List[DocumentInput]) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    for item in items:
        raw = _model_dump(item)
        text = raw.get("text") or raw.get("content")
        if not text:
            continue
        docs.append(
            {
                "id": raw.get("id"),
                "text": text,
                "metadata": raw.get("metadata") or {},
            }
        )
    if not docs:
        raise HTTPException(status_code=400, detail="No valid documents were provided")
    return docs


def _resolve_adapter(model_name: str):
    if model_name == "echo":
        return model
    if model_name == "openai":
        if not openai_adapter_available:
            raise HTTPException(status_code=400, detail="OpenAI adapter not available")
        try:
            return OpenAIAdapter(
                api_key=os.environ.get("OPENAI_API_KEY"),
                timeout_seconds=settings.openai_timeout_seconds,
                max_retries=settings.openai_max_retries,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"OpenAI adapter initialization failed: {exc}",
            )
    if model_name == "hf":
        if not hf_adapter_available:
            raise HTTPException(status_code=400, detail="HuggingFace adapter not available")
        try:
            return HuggingFaceAdapter()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"HuggingFace adapter initialization failed: {exc}",
            )
    raise HTTPException(status_code=400, detail=f"Unsupported model '{model_name}'")


def _close_chat_adapter_client(adapter) -> None:
    try:
        close = getattr(adapter, "close", None)
        if callable(close):
            close()
    except Exception:
        logger.exception("Failed to close chat adapter client")


class _StreamingAdapterOwner:
    """Retain ownership even if setup stops awaiting the construction worker."""

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._adapter = None
        self._lock = Lock()
        self._closed = False

    def initialize(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Streaming adapter setup has been closed")
            self._adapter = _resolve_adapter(self._model_name)
            return self._adapter

    def close(self) -> None:
        # Wait for construction to publish its result before releasing it.
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._model_name == "openai" and self._adapter is not None:
                    _close_chat_adapter_client(self._adapter)


def _generate_chat_response(model_name: str, prompt: str, contexts: List[str]) -> str:
    adapter = _resolve_adapter(model_name)
    try:
        return adapter.generate(prompt, context=contexts)
    finally:
        # Only the OpenAI adapter owns an SDK client in this request path.
        if model_name == "openai":
            _close_chat_adapter_client(adapter)


def _backend_status() -> Dict[str, Any]:
    return {
        "stores": {
            "tfidf": store.stats(),
            "embeddings": {
                "available": embeddings_available,
                "initialized": embedding_store is not None,
            },
            "faiss": {
                "available": faiss_available,
                "initialized": faiss_store is not None,
            },
        },
        "adapters": {
            "openai": openai_adapter_available,
            "huggingface": hf_adapter_available,
            "echo": True,
        },
        "runtime": {
            "rate_limit": {
                "enabled": app.state.rate_limiter.enabled,
                "requests_per_minute": app.state.rate_limiter.limit,
                "window_seconds": app.state.rate_limiter.window_seconds,
                "exempt_paths": sorted(app.state.rate_limit_exempt_paths),
            },
            "snapshot": {
                "path": settings.snapshot_path,
                "autoload": settings.autoload_snapshot,
                "autoload_status": app.state.snapshot_autoload_status,
            },
        },
    }


def _safe_stream_text(text: str):
    if not text:
        return
    chunk_size = max(1, settings.stream_chunk_size)
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]


@app.middleware("http")
async def attach_request_id_and_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid4().hex)
    request.state.request_id = request_id
    start = time.perf_counter()

    rate_decision = None
    response = None

    limiter = app.state.rate_limiter
    exempt_paths = app.state.rate_limit_exempt_paths
    should_rate_limit = (
        limiter.enabled
        and request.method != "OPTIONS"
        and request.url.path not in exempt_paths
    )

    if should_rate_limit:
        client_host = request.client.host if request.client else "unknown"
        rate_decision = limiter.check(client_host)
        if not rate_decision.allowed:
            response = JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
            response.headers["retry-after"] = str(rate_decision.reset_after_seconds)

    try:
        if response is None:
            response = await call_next(request)
    except Exception:
        logger.exception(
            "request_id=%s path=%s method=%s unhandled_error",
            request_id,
            request.url.path,
            request.method,
        )
        raise

    elapsed_ms = (time.perf_counter() - start) * 1000

    if should_rate_limit and rate_decision is not None:
        response.headers["x-ratelimit-limit"] = str(limiter.limit)
        response.headers["x-ratelimit-remaining"] = str(rate_decision.remaining)
        response.headers["x-ratelimit-reset"] = str(rate_decision.reset_after_seconds)

    response.headers["x-request-id"] = request_id
    if settings.request_logging:
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
    return response


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    backend_status = await run_in_threadpool(_backend_status)
    return {"status": "ok", **backend_status}


@app.post("/ingest")
async def ingest(payload: IngestRequest, _: None = Depends(require_api_key)):
    documents = _normalize_documents(payload.documents)
    try:
        return await _ingest_worker.run(partial(store.ingest, documents))
    except WorkerQueueFull as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except EmptyVocabularyError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/ingest_embeddings")
async def ingest_embeddings(payload: IngestRequest, _: None = Depends(require_api_key)):
    if not embeddings_available or embedding_store is None:
        raise HTTPException(
            status_code=400,
            detail="Embeddings not available. Install sentence-transformers.",
        )
    documents = _normalize_documents(payload.documents)
    res = embedding_store.ingest(documents)
    return res


@app.post("/search")
async def search(payload: SearchRequest):
    k = _sanitize_k(payload.k)
    query = payload.query
    results = await run_in_threadpool(store.search, query, k=k)
    return {"results": results}


@app.post("/search_embeddings")
async def search_embeddings(payload: SearchRequest):
    if not embeddings_available or embedding_store is None:
        raise HTTPException(
            status_code=400,
            detail="Embeddings not available. Install sentence-transformers.",
        )
    query = payload.query
    k = _sanitize_k(payload.k)
    return {"results": embedding_store.search(query, k=k)}


@app.post("/search_auto")
async def search_auto(payload: SearchRequest):
    query = payload.query
    k = _sanitize_k(payload.k)

    if faiss_available and faiss_store is not None:
        return {"backend": "faiss", "results": faiss_store.search(query, k=k)}
    if embeddings_available and embedding_store is not None:
        return {"backend": "embeddings", "results": embedding_store.search(query, k=k)}
    results = await run_in_threadpool(store.search, query, k=k)
    return {"backend": "tfidf", "results": results}


@app.post("/chat")
async def chat(req: ChatRequest):
    query = req.message
    k = _sanitize_k(req.k)
    results = await run_in_threadpool(store.search, query, k=k)
    contexts = [r["text"] for r in results]
    resp = await run_in_threadpool(_generate_chat_response, req.model, query, contexts)
    return {"model": req.model, "response": resp, "context_count": len(contexts)}


def _sse_encode(obj: dict) -> str:
    # Minimal SSE event encoding with JSON payload under `data:`
    return f"data: {json.dumps(obj)}\n\n"


def _close_chat_stream(iterator) -> None:
    try:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()
    except Exception:
        logger.exception("Failed to close chat adapter stream")


class _ClosingStreamingResponse(StreamingResponse):
    """Own a synchronous SSE iterator through response teardown."""

    def __init__(self, content: Iterator[str], on_close: Optional[Callable[[], None]] = None):
        self._content = content
        self._on_close = on_close
        self._iteration_lock = Lock()
        self._closed = False
        super().__init__(self._locked_content(), media_type="text/event-stream")

    def _locked_content(self):
        while True:
            with self._iteration_lock:
                if self._closed:
                    return
                try:
                    chunk = next(self._content)
                except StopIteration:
                    return
            yield chunk

    def _close_content(self) -> None:
        # A cancelled await may leave its worker running. Never close a
        # generator concurrently with next(), even in that case.
        with self._iteration_lock:
            if not self._closed:
                self._closed = True
                try:
                    _close_chat_stream(self._content)
                finally:
                    if self._on_close is not None:
                        self._on_close()

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Finalization must survive an already-cancelled AnyIO scope.
            with CancelScope(shield=True):
                await run_in_threadpool(self._close_content)


@app.post("/chat_stream")
async def chat_stream(payload: ChatRequest):
    message = payload.message
    model_name = payload.model
    k = _sanitize_k(payload.k)

    owner = _StreamingAdapterOwner(model_name)
    try:
        adapter = await run_in_threadpool(owner.initialize)

        results = await run_in_threadpool(store.search, message, k=k)
        contexts = [r["text"] for r in results]

        def event_stream():
            yield _sse_encode({"event": "start", "model": model_name})
            # adapter may be an EchoModel with no stream() method
            if hasattr(adapter, "stream"):
                chunks = adapter.stream(message, context=contexts)
                try:
                    for chunk in chunks:
                        if chunk:
                            yield _sse_encode({"event": "chunk", "text": chunk})
                finally:
                    _close_chat_stream(chunks)
            else:
                # fallback to generate then stream in chunks
                text = adapter.generate(message, context=contexts)
                for chunk in _safe_stream_text(text):
                    yield _sse_encode({"event": "chunk", "text": chunk})
            yield _sse_encode({"event": "done"})

        return _ClosingStreamingResponse(event_stream(), on_close=owner.close)
    except BaseException:
        # Ownership transfers only after the response is constructed.
        with CancelScope(shield=True):
            await run_in_threadpool(owner.close)
        raise


def _save_snapshot(path: str) -> int:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    return store.save(path)


def _load_snapshot(path: str) -> int:
    try:
        return store.load(path)
    except FileNotFoundError as error:
        if error.filename != path:
            raise
        raise HTTPException(status_code=404, detail=f"Snapshot not found at '{path}'") from error
    except (InvalidSnapshotError, EmptyVocabularyError) as error:
        reason = str(error)
        if isinstance(error, EmptyVocabularyError):
            reason = "Snapshot has no indexable terms."
        raise HTTPException(
            status_code=422, detail=f"{reason} Select a valid TF-IDF snapshot and retry.",
        ) from error


def _execute_snapshot(
    operation: Callable[[str], int], path: str, action: str, request_id: str, requested_at: float,
) -> int:
    started_at = _snapshot_clock()
    outcome = "succeeded"
    try:
        return operation(path)
    except BaseException:
        outcome = "failed"
        raise
    finally:
        if settings.request_logging:
            finished_at = _snapshot_clock()
            logger.info(
                "snapshot_complete request_id=%r action=%s outcome=%s queue_ms=%.2f worker_ms=%.2f",
                request_id, action, outcome,
                (started_at - requested_at) * 1000, (finished_at - started_at) * 1000,
            )


async def _run_snapshot(
    operation: Callable[[str], int], path: str, *, action: str, request_id: str,
) -> int:
    requested_at = _snapshot_clock()
    try:
        return await _snapshot_worker.run(
            partial(_execute_snapshot, operation, path, action, request_id, requested_at),
        )
    except WorkerQueueFull as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/snapshot/save")
async def save_snapshot(
    payload: SnapshotRequest, request: Request, _: None = Depends(require_api_key),
):
    path = payload.path or settings.snapshot_path
    documents = await _run_snapshot(
        _save_snapshot, path, action="save", request_id=request.state.request_id,
    )
    return {"saved": path, "documents": documents}


@app.post("/snapshot/load")
async def load_snapshot(
    payload: SnapshotRequest, request: Request, _: None = Depends(require_api_key),
):
    path = payload.path or settings.snapshot_path
    documents = await _run_snapshot(
        _load_snapshot, path, action="load", request_id=request.state.request_id,
    )
    return {"loaded": path, "documents": documents}


@app.post("/ingest_faiss")
async def ingest_faiss(payload: IngestRequest, _: None = Depends(require_api_key)):
    if not faiss_available or faiss_store is None:
        raise HTTPException(
            status_code=400,
            detail="FAISS store not available. Install faiss and sentence-transformers.",
        )
    documents = _normalize_documents(payload.documents)
    return faiss_store.ingest(documents)


@app.post("/search_faiss")
async def search_faiss(payload: SearchRequest):
    if not faiss_available or faiss_store is None:
        raise HTTPException(
            status_code=400,
            detail="FAISS store not available. Install faiss and sentence-transformers.",
        )
    query = payload.query
    k = _sanitize_k(payload.k)
    return {"results": faiss_store.search(query, k=k)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)

