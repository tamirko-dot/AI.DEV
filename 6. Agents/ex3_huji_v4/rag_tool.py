"""
Custom RAG Tool — full control over chunking and embedding.

Pipeline:
  1. Extract text from the PDF with pdfplumber
  2. Chunk with LangChain's RecursiveCharacterTextSplitter (configurable)
  3. Embed with sentence-transformers (configurable model)
  4. Store & search with FAISS
"""

from __future__ import annotations

import os
from typing import Type

import faiss
import numpy as np
import pdfplumber
from crewai.tools import BaseTool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer


# ── Configuration (tweak these!) ────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"       # 384-dim, fast & good
CHUNK_SIZE      = 400                        # characters per chunk
CHUNK_OVERLAP   = 80                         # overlap between chunks
TOP_K           = 4                          # results to return


class _VectorStore:
    """Lazy-initialised FAISS store backed by a single PDF."""

    def __init__(self, pdf_path: str) -> None:
        self.pdf_path = pdf_path
        self._index: faiss.IndexFlatL2 | None = None
        self._chunks: list[str] = []
        self._model: SentenceTransformer | None = None

    # ── Step 1  Extract ──────────────────────────────────────────────
    def _extract_text(self) -> str:
        pages: list[str] = []
        with pdfplumber.open(self.pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
        return "\n\n".join(pages)

    # ── Step 2  Chunk ────────────────────────────────────────────────
    def _chunk_text(self, raw_text: str) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(raw_text)

    # ── Step 3  Embed ────────────────────────────────────────────────
    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            self._model = SentenceTransformer(EMBEDDING_MODEL)
        return self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    # ── Step 4  Build index ──────────────────────────────────────────
    def _build(self) -> None:
        raw = self._extract_text()
        self._chunks = self._chunk_text(raw)
        vectors = self._embed(self._chunks).astype("float32")
        dim = vectors.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(vectors)
        print(
            f"  [RAG] Indexed {len(self._chunks)} chunks "
            f"({CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap) "
            f"with model '{EMBEDDING_MODEL}'"
        )

    # ── Search ───────────────────────────────────────────────────────
    def search(self, query: str, top_k: int = TOP_K) -> str:
        if self._index is None:
            self._build()
        q_vec = self._embed([query]).astype("float32")
        distances, indices = self._index.search(q_vec, top_k)

        results: list[str] = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
            if idx < len(self._chunks):
                results.append(
                    f"[Result {rank}  score={1/(1+dist):.3f}]\n{self._chunks[idx]}"
                )
        return "\n\n---\n\n".join(results) if results else "No relevant chunks found."


# ── Singleton store (created once, reused across agent calls) ────────
_store: _VectorStore | None = None


def _get_store() -> _VectorStore:
    global _store
    if _store is None:
        pdf_path = os.environ.get(
            "RAG_PDF_PATH",
            os.path.join(os.path.dirname(__file__), "nebulaforge_internal_report.pdf"),
        )
        _store = _VectorStore(pdf_path)
    return _store


# ── crewAI Tool wrapper ─────────────────────────────────────────────
class RAGSearchInput(BaseModel):
    query: str = Field(..., description="Natural-language question to search in the document")


class DocumentRAGTool(BaseTool):
    name: str = "document_rag_search"
    description: str = (
        "Searches the NebulaForge Technologies internal PDF report using semantic "
        "vector search.  Use this whenever you need facts, figures, names, or any "
        "detail that lives inside the company's own documents."
    )
    args_schema: Type[BaseModel] = RAGSearchInput

    def _run(self, query: str) -> str:
        return _get_store().search(query)
