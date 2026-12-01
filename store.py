from typing import List, Dict, Any, Optional
import os
import pickle
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class EmptyVocabularyError(ValueError):
    """The resulting corpus contains no terms the TF-IDF analyzer can index."""


class InvalidSnapshotError(ValueError):
    """Snapshot data could not be decoded or has an invalid document structure."""


class DocumentStore:
    """In-memory document store with TF-IDF retrieval.

    This is intentionally simple: it rebuilds TF-IDF on every ingest, which
    is fine for small demo datasets. For production, replace with a proper
    vector DB (FAISS, Milvus, Weaviate, etc.).
    """

    def __init__(self):
        # Writers take this lock before the live-state lock. Readers only need _lock.
        self._writer_lock = threading.Lock()
        self._lock = threading.RLock()
        self.docs: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.ids: List[str] = []
        self._id_to_index: Dict[str, int] = {}
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None

    def _rebuild_vectorizer(self) -> None:
        if self.docs:
            vectorizer = TfidfVectorizer(stop_words="english")
            try:
                matrix = vectorizer.fit_transform(self.docs)
            except ValueError as error:
                # Confirm the cause with the configured analyzer on the failure path.
                analyze = vectorizer.build_analyzer()
                if all(isinstance(doc, str) for doc in self.docs) and not any(
                    analyze(doc) for doc in self.docs
                ):
                    raise EmptyVocabularyError(
                        "The resulting corpus has no indexable terms. "
                        "Add descriptive words to the documents."
                    ) from error
                raise
            self.vectorizer = vectorizer
            self.matrix = matrix
        else:
            self.vectorizer = None
            self.matrix = None

    def _install_index(self, prepared: "DocumentStore") -> None:
        """Install the prepared corpus and index while both store locks are held."""
        self.ids = prepared.ids
        self.docs = prepared.docs
        self.metadatas = prepared.metadatas
        self._id_to_index = prepared._id_to_index
        self.vectorizer = prepared.vectorizer
        self.matrix = prepared.matrix

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "documents": len(self.docs),
                "index_ready": self.vectorizer is not None and self.matrix is not None,
            }

    def reset(self) -> None:
        with self._writer_lock, self._lock:
            self.docs = []
            self.metadatas = []
            self.ids = []
            self._id_to_index = {}
            self.vectorizer = None
            self.matrix = None

    def ingest(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Add documents. Each document must include keys: id (optional), text, metadata (optional).

        Returns summary with timing and counts.
        """
        if not isinstance(documents, list):
            raise ValueError("documents must be a list of objects")

        start = perf_counter()
        ingested = 0
        updated = 0

        with self._writer_lock:
            # The other writers cannot replace the corpus while we copy or fit it.
            staged = DocumentStore()
            staged.ids = self.ids.copy()
            staged.docs = self.docs.copy()
            staged.metadatas = self.metadatas.copy()
            staged._id_to_index = self._id_to_index.copy()

            for doc in documents:
                if not isinstance(doc, dict):
                    continue

                text = doc.get("text") or doc.get("content") or ""
                if not text:
                    continue

                incoming_id = doc.get("id")
                doc_id = str(incoming_id) if incoming_id else f"doc_{len(staged.docs) + 1}"
                metadata = doc.get("metadata") or {}

                existing_index = staged._id_to_index.get(doc_id)
                if existing_index is not None:
                    staged.docs[existing_index] = text
                    staged.metadatas[existing_index] = metadata
                    updated += 1
                else:
                    staged._id_to_index[doc_id] = len(staged.docs)
                    staged.ids.append(doc_id)
                    staged.docs.append(text)
                    staged.metadatas.append(metadata)
                    ingested += 1

            if ingested or updated:
                staged._rebuild_vectorizer()
                with self._lock:
                    self._install_index(staged)

            total_docs = len(self.docs)

        return {
            "received": len(documents),
            "ingested": ingested,
            "updated": updated,
            "total": total_docs,
            "time_s": perf_counter() - start,
        }

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k documents for the query with scores and metadata."""
        if not query:
            return []

        with self._lock:
            if not self.docs or self.vectorizer is None or self.matrix is None:
                return []

            safe_k = max(1, int(k))
            q_vec = self.vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self.matrix)[0]
            idx = np.argsort(sims)[::-1][:safe_k]
            results = []
            for i in idx:
                results.append(
                    {
                        "id": self.ids[i],
                        "score": float(sims[i]),
                        "text": self.docs[i],
                        "metadata": self.metadatas[i],
                    }
                )
            return results

    def save(self, path: str) -> int:
        with self._lock:
            # Capture matching document lists before writing to disk.
            data = {
                "ids": self.ids.copy(),
                "docs": self.docs.copy(),
                "metadatas": self.metadatas.copy(),
            }
        destination = Path(path).resolve()
        staged_path = None
        try:
            with NamedTemporaryFile(
                mode="wb", dir=destination.parent, prefix=".snapshot-", suffix=".tmp", delete=False
            ) as staged:
                staged_path = Path(staged.name)
                pickle.dump(data, staged, protocol=pickle.HIGHEST_PROTOCOL)
            # Close the staging file before replacing the destination, including on Windows.
            os.replace(staged_path, destination)
            staged_path = None
        finally:
            if staged_path is not None:
                staged_path.unlink(missing_ok=True)
        return len(data["docs"])

    def load(self, path: str) -> int:
        with open(path, "rb") as f:
            try:
                data = pickle.load(f)
            except (pickle.UnpicklingError, EOFError) as error:
                raise InvalidSnapshotError("Snapshot could not be decoded.") from error

        if not isinstance(data, dict):
            raise InvalidSnapshotError("Snapshot must be a dictionary.")
        ids = data.get("ids")
        docs = data.get("docs")
        metadatas = data.get("metadatas")
        if not (isinstance(ids, list) and isinstance(docs, list) and isinstance(metadatas, list)):
            raise InvalidSnapshotError("Snapshot must contain ids, docs, and metadatas lists.")
        if len(ids) != len(docs) or len(metadatas) != len(docs):
            raise InvalidSnapshotError(
                "Snapshot ids, docs, and metadatas lists must have the same length."
            )
        if any(not isinstance(text, str) for text in docs):
            raise InvalidSnapshotError("Snapshot document texts must be strings.")
        normalized_ids = [str(doc_id) for doc_id in ids]
        id_to_index = {doc_id: i for i, doc_id in enumerate(normalized_ids)}
        if len(id_to_index) != len(normalized_ids):
            raise InvalidSnapshotError("Snapshot IDs must be unique after conversion to strings.")

        # Fit against a separate store so a failed rebuild leaves live data usable.
        restored = DocumentStore()
        restored.ids = normalized_ids
        restored.docs = docs
        restored.metadatas = metadatas
        restored._id_to_index = id_to_index
        restored._rebuild_vectorizer()
        documents = len(restored.docs)

        with self._writer_lock, self._lock:
            self._install_index(restored)
        return documents
