"""RAG pipeline for ingesting healthcare payer policy PDFs and retrieving relevant rules.

Uses ChromaDB as the primary persistent vector database when installed, with a
lightweight pure-Python/NumPy TF-IDF cosine-similarity fallback so the pipeline
works seamlessly in minimal or offline environments.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from pypdf import PdfReader

from app.config import CHROMA_DIR, POLICY_DIR

try:
    import chromadb  # type: ignore

    CHROMA_AVAILABLE = True
except ImportError:
    chromadb = None
    CHROMA_AVAILABLE = False

COLLECTION_NAME = "payer_policy_docs"
TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-\.]*")


def extract_pdf_chunks(
    policy_dir: Path = POLICY_DIR,
    chunk_size: int = 550,
    chunk_overlap: int = 100,
) -> list[dict[str, Any]]:
    """Read all PDFs in policy_dir and split them into overlapping text chunks."""
    if not policy_dir.exists():
        return []

    chunks: list[dict[str, Any]] = []
    for pdf_path in sorted(policy_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            cleaned = re.sub(r"\s+", " ", raw_text)
            if not cleaned:
                continue

            start = 0
            part_idx = 0
            while start < len(cleaned):
                end = min(len(cleaned), start + chunk_size)
                # Snap to nearest word boundary when possible
                if end < len(cleaned):
                    space_pos = cleaned.rfind(" ", start + int(chunk_size * 0.6), end)
                    if space_pos != -1:
                        end = space_pos
                segment = cleaned[start:end].strip()
                if segment:
                    part_idx += 1
                    chunks.append(
                        {
                            "chunk_id": f"{pdf_path.stem}_p{page_idx}_c{part_idx}",
                            "source_file": pdf_path.name,
                            "page": page_idx,
                            "text": segment,
                        }
                    )
                if end >= len(cleaned):
                    break
                start = max(0, end - chunk_overlap)
    return chunks


class PolicyRAGPipeline:
    """Manages ingestion and semantic retrieval over healthcare payer policy PDFs."""

    def __init__(
        self,
        policy_dir: Path = POLICY_DIR,
        chroma_dir: Path = CHROMA_DIR,
        use_chroma: bool = True,
    ) -> None:
        self.policy_dir = policy_dir
        self.chroma_dir = chroma_dir
        self._use_chroma = use_chroma and CHROMA_AVAILABLE
        self._chroma_collection = None
        self._fallback_chunks: list[dict[str, Any]] = []
        self._idf: dict[str, float] = {}
        self._chunk_vectors: list[dict[str, float]] = []
        self.backend_name = "chromadb" if self._use_chroma else "tfidf-local-fallback"

    def list_policy_files(self) -> list[str]:
        if not self.policy_dir.exists():
            return []
        return [p.name for p in sorted(self.policy_dir.glob("*.pdf"))]

    def _tokenize(self, text: str) -> list[str]:
        return [t.lower() for t in TOKEN_RE.findall(text)]

    def _build_tfidf_index(self, chunks: list[dict[str, Any]]) -> None:
        self._fallback_chunks = chunks
        doc_freq: Counter[str] = Counter()
        tokenized_docs: list[list[str]] = []

        for ch in chunks:
            tokens = self._tokenize(ch["text"] + " " + ch["source_file"].replace("_", " "))
            tokenized_docs.append(tokens)
            for term in set(tokens):
                doc_freq[term] += 1

        n_docs = max(len(chunks), 1)
        self._idf = {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0 for term, df in doc_freq.items()
        }
        self._chunk_vectors = []
        for tokens in tokenized_docs:
            tf = Counter(tokens)
            vec = {term: (count / max(len(tokens), 1)) * self._idf.get(term, 1.0) for term, count in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._chunk_vectors.append({k: v / norm for k, v in vec.items()})

    def ingest(self, force_reindex: bool = False) -> dict[str, Any]:
        chunks = extract_pdf_chunks(self.policy_dir)
        files_count = len(self.list_policy_files())

        if self._use_chroma:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.chroma_dir))
            if force_reindex:
                try:
                    client.delete_collection(COLLECTION_NAME)
                except Exception:
                    pass
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            if chunks and (force_reindex or collection.count() == 0):
                collection.upsert(
                    ids=[c["chunk_id"] for c in chunks],
                    documents=[c["text"] for c in chunks],
                    metadatas=[{"source_file": c["source_file"], "page": c["page"]} for c in chunks],
                )
            self._chroma_collection = collection
            return {
                "status": "indexed",
                "backend": self.backend_name,
                "files_indexed": files_count,
                "chunks_indexed": collection.count(),
            }

        self._build_tfidf_index(chunks)
        return {
            "status": "indexed",
            "backend": self.backend_name,
            "files_indexed": files_count,
            "chunks_indexed": len(chunks),
        }

    def ensure_indexed(self) -> None:
        if self._use_chroma:
            if self._chroma_collection is None:
                self.ingest(force_reindex=False)
        else:
            if not self._fallback_chunks:
                self.ingest(force_reindex=False)

    def retrieve(
        self,
        query: str,
        payer: Optional[str] = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        self.ensure_indexed()
        full_query = f"{payer} {query}".strip() if payer else query

        if self._use_chroma and self._chroma_collection is not None:
            total = self._chroma_collection.count()
            if total == 0:
                return []
            res = self._chroma_collection.query(
                query_texts=[full_query],
                n_results=min(top_k, total),
            )
            results: list[dict[str, Any]] = []
            ids = res.get("ids", [[]])[0]
            docs = res.get("documents", [[]])[0]
            metas = res.get("metadatas", [[]])[0]
            dists = res.get("distances", [[]])[0]
            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                similarity = round(max(0.0, 1.0 - float(dist)), 4)
                results.append(
                    {
                        "chunk_id": cid,
                        "source_file": meta.get("source_file", "unknown.pdf"),
                        "page": int(meta.get("page", 1)),
                        "score": similarity,
                        "text": doc,
                    }
                )
            return results

        # Local TF-IDF cosine similarity fallback
        q_tokens = self._tokenize(full_query)
        q_tf = Counter(q_tokens)
        q_vec = {
            term: (count / max(len(q_tokens), 1)) * self._idf.get(term, 1.0)
            for term, count in q_tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {k: v / q_norm for k, v in q_vec.items()}

        payer_hint = (payer or "").lower().split()[0] if payer else ""
        scored: list[tuple[float, dict[str, Any]]] = []
        for ch, c_vec in zip(self._fallback_chunks, self._chunk_vectors):
            sim = sum(q_vec[t] * c_vec[t] for t in q_vec if t in c_vec)
            # Mild lexical boost if payer name matches policy text
            if payer_hint and payer_hint in ch["text"].lower():
                sim += 0.12
            scored.append((round(min(sim, 0.9999), 4), ch))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "chunk_id": ch["chunk_id"],
                "source_file": ch["source_file"],
                "page": ch["page"],
                "score": score,
                "text": ch["text"],
            }
            for score, ch in scored[:top_k]
        ]


_rag_singleton: Optional[PolicyRAGPipeline] = None


def get_rag_pipeline() -> PolicyRAGPipeline:
    global _rag_singleton
    if _rag_singleton is None:
        _rag_singleton = PolicyRAGPipeline()
        _rag_singleton.ensure_indexed()
    return _rag_singleton
