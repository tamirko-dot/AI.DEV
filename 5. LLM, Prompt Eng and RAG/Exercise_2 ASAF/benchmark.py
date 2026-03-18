"""
Hebrew Embedding Benchmark with Ollama
=======================================
Runs a comparative evaluation of embedding models on the collected
Hebrew legal datasets.

Pipeline (identical for every model):
  1. Fixed chunking of documents (configurable size + overlap)
  2. Build a cosine-similarity vector index (in-memory, NumPy)
  3. Run Top-K retrieval for every QA query
  4. Compute standard IR metrics

Metrics reported:
  - Recall@K   — Is the relevant document in the top K results?
  - MRR@K      — Reciprocal rank of first relevant result
  - nDCG@K     — Normalized Discounted Cumulative Gain
  - Latency    — Average milliseconds per query
  - Throughput  — Queries per second
"""

import json
import time
import math
import pickle
import numpy as np
import requests
import faiss
from pathlib import Path
from dataclasses import dataclass, field

# ──────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
INDEX_CACHE_DIR = Path("index_cache")  # Directory for cached FAISS indexes

OLLAMA_URL = "http://localhost:11434"

# Models to benchmark — edit this list based on what you've pulled in Ollama
# Run: ollama pull <model_name> to install each model
MODELS_TO_TEST = [
    "nomic-embed-text",       # 768 dim, good general purpose
    "mxbai-embed-large",      # 1024 dim, strong multilingual
    "all-minilm",             # 384 dim, fast and lightweight
    "bge-m3",                 # 1024 dim, excellent multilingual (Chinese/Hebrew)
    "snowflake-arctic-embed", # 1024 dim, very strong
]

# Chunking parameters
CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 150     # overlap between consecutive chunks
TOP_K_VALUES = [5, 10, 20]  # K values to evaluate


# ──────────────────────────────────────────────
#  Document Chunking
# ──────────────────────────────────────────────
@dataclass
class Chunk:
    """Represents a text chunk derived from a source document."""
    chunk_id: str   # Unique chunk identifier (e.g., "wiki_12345_c0")
    doc_id: str     # Parent document ID
    text: str       # Chunk text content
    source: str     # Dataset source ("wikipedia" or "supreme_court")


def chunk_documents(docs: list[dict]) -> list[Chunk]:
    """
    Split documents into overlapping text chunks.

    Uses a character-based sliding window with sentence-boundary
    awareness: if a period is found in the second half of the window,
    the chunk is trimmed to end at that period.

    Args:
        docs: List of document dicts (must have 'id', 'text', 'source').

    Returns:
        List of Chunk objects.
    """
    chunks = []
    for doc in docs:
        text = doc["text"]
        doc_id = doc["id"]
        source = doc.get("source", "unknown")

        start = 0
        idx = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]

            # Try to cut at a sentence boundary
            if end < len(text):
                last_period = chunk_text.rfind(".")
                if last_period > CHUNK_SIZE * 0.5:
                    chunk_text = chunk_text[: last_period + 1]
                    end = start + last_period + 1

            if len(chunk_text.strip()) > 50:
                chunks.append(Chunk(
                    chunk_id=f"{doc_id}_c{idx}",
                    doc_id=doc_id,
                    text=chunk_text.strip(),
                    source=source,
                ))
                idx += 1

            start = end - CHUNK_OVERLAP

    return chunks


# ──────────────────────────────────────────────
#  Ollama Embedding Client
# ──────────────────────────────────────────────
def get_embedding(text: str, model: str) -> list[float]:
    """
    Get a single embedding vector from Ollama.

    Args:
        text:  Input text string.
        model: Ollama model name (e.g., "nomic-embed-text").

    Returns:
        List of floats representing the embedding vector.
    """
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": model, "input": text},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def get_embeddings_batch(texts: list[str], model: str) -> list[list[float]]:
    """
    Get embedding vectors for a batch of texts from Ollama.

    Args:
        texts: List of input text strings.
        model: Ollama model name.

    Returns:
        List of embedding vectors (one per input text).
    """
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": model, "input": texts},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


# ──────────────────────────────────────────────
#  FAISS Vector Index (with caching)
# ──────────────────────────────────────────────
class FaissVectorIndex:
    """
    A FAISS-based vector index with save/load capabilities.

    Uses inner product (cosine similarity on normalized vectors).
    Supports caching to avoid recomputing embeddings on every run.
    """

    def __init__(self):
        self.index: faiss.IndexFlatIP | None = None
        self.vectors: np.ndarray | None = None
        self.chunk_ids: list[str] = []
        self.doc_ids: list[str] = []
        self.model_name: str = ""

    def _get_cache_path(self, model: str, num_chunks: int) -> tuple[Path, Path]:
        """Get paths for FAISS index and metadata cache files."""
        INDEX_CACHE_DIR.mkdir(exist_ok=True)
        safe_model_name = model.replace("/", "_").replace(":", "_")
        index_path = INDEX_CACHE_DIR / f"{safe_model_name}_{num_chunks}_index.faiss"
        meta_path = INDEX_CACHE_DIR / f"{safe_model_name}_{num_chunks}_meta.pkl"
        return index_path, meta_path

    def load_from_cache(self, model: str, num_chunks: int) -> bool:
        """
        Try to load index from cache.

        Returns:
            True if successfully loaded, False otherwise.
        """
        index_path, meta_path = self._get_cache_path(model, num_chunks)

        if index_path.exists() and meta_path.exists():
            try:
                print(f"    📂 Loading cached index from {index_path}...")
                self.index = faiss.read_index(str(index_path))

                with open(meta_path, "rb") as f:
                    meta = pickle.load(f)

                self.chunk_ids = meta["chunk_ids"]
                self.doc_ids = meta["doc_ids"]
                self.model_name = meta["model_name"]
                self.vectors = meta.get("vectors")  # Optional: for compatibility

                print(f"    ✅ Loaded {len(self.chunk_ids)} vectors from cache")
                return True
            except Exception as e:
                print(f"    ⚠ Failed to load cache: {e}")
                return False
        return False

    def save_to_cache(self, model: str, num_chunks: int):
        """Save index and metadata to cache."""
        index_path, meta_path = self._get_cache_path(model, num_chunks)

        try:
            print(f"    💾 Saving index to cache: {index_path}...")
            faiss.write_index(self.index, str(index_path))

            meta = {
                "chunk_ids": self.chunk_ids,
                "doc_ids": self.doc_ids,
                "model_name": self.model_name,
                "vectors": self.vectors,
            }
            with open(meta_path, "wb") as f:
                pickle.dump(meta, f)

            print(f"    ✅ Index cached successfully")
        except Exception as e:
            print(f"    ⚠ Failed to save cache: {e}")

    def build(self, chunks: list[Chunk], model: str, batch_size: int = 32, use_cache: bool = True):
        """
        Build the index by computing embeddings for all chunks.

        Args:
            chunks:     List of Chunk objects to index.
            model:      Ollama model name for embedding.
            batch_size: Number of texts per API call.
            use_cache:  Whether to use cached index if available.
        """
        # Try loading from cache first
        if use_cache and self.load_from_cache(model, len(chunks)):
            return

        print(f"    🔧 Building FAISS index ({len(chunks)} chunks)...")
        all_vectors = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            try:
                vecs = get_embeddings_batch(texts, model)
                all_vectors.extend(vecs)
            except Exception as e:
                # Fallback: embed one at a time
                print(f"    ⚠ Batch failed, falling back to single: {e}")
                for t in texts:
                    try:
                        vec = get_embedding(t, model)
                        all_vectors.append(vec)
                    except Exception:
                        # Zero-vector placeholder on failure
                        dim = len(all_vectors[0]) if all_vectors else 384
                        all_vectors.append([0.0] * dim)

            if (i // batch_size) % 10 == 0:
                print(f"    📦 {min(i + batch_size, len(chunks))}/{len(chunks)}")

        self.vectors = np.array(all_vectors, dtype=np.float32)

        # L2-normalize for cosine similarity via inner product
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.vectors = self.vectors / norms

        # Build FAISS index (Inner Product for cosine similarity on normalized vectors)
        dim = self.vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.vectors)

        self.chunk_ids = [c.chunk_id for c in chunks]
        self.doc_ids = [c.doc_id for c in chunks]
        self.model_name = model

        # Save to cache
        if use_cache:
            self.save_to_cache(model, len(chunks))

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[str, str, float]]:
        """
        Find the top-K most similar chunks to a query vector.

        Args:
            query_vec: Query embedding vector (will be L2-normalized).
            top_k:     Number of results to return.

        Returns:
            List of (chunk_id, doc_id, similarity_score) tuples,
            sorted by descending similarity.
        """
        qv = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        qv = qv.reshape(1, -1).astype(np.float32)

        scores, indices = self.index.search(qv, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0:  # FAISS returns -1 for invalid indices
                results.append((
                    self.chunk_ids[idx],
                    self.doc_ids[idx],
                    float(scores[0][i]),
                ))
        return results


# Alias for backward compatibility
SimpleVectorIndex = FaissVectorIndex


# ──────────────────────────────────────────────
#  Evaluation Metrics
# ──────────────────────────────────────────────
def recall_at_k(retrieved_doc_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Recall@K: Is at least one relevant document in the top K results?

    Returns:
        1.0 if any relevant doc is found in top K, else 0.0.
    """
    top_k = retrieved_doc_ids[:k]
    return 1.0 if any(d in relevant_ids for d in top_k) else 0.0


def mrr_at_k(retrieved_doc_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    MRR@K: Mean Reciprocal Rank — reciprocal of the rank of the first
    relevant result within the top K.

    Returns:
        1/rank if found, else 0.0.
    """
    for i, doc_id in enumerate(retrieved_doc_ids[:k]):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    nDCG@K: Normalized Discounted Cumulative Gain.

    Uses binary relevance (1 if relevant, 0 otherwise).

    Returns:
        nDCG score in [0, 1].
    """
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_doc_ids[:k]):
        rel = 1.0 if doc_id in relevant_ids else 0.0
        dcg += rel / math.log2(i + 2)  # log2(rank+1), rank is 1-indexed

    # Ideal DCG: all relevant docs ranked first
    n_relevant = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_relevant))

    return dcg / idcg if idcg > 0 else 0.0


# ──────────────────────────────────────────────
#  Benchmark Runner
# ──────────────────────────────────────────────
@dataclass
class SampleResult:
    """Container for a single sample query result for inspection."""
    query: str
    relevant_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    retrieved_texts: list[str]  # First N chars of each retrieved chunk
    scores: list[float]
    hit: bool  # Whether a relevant doc was found in top-k


@dataclass
class BenchmarkResult:
    """Container for benchmark results of a single model."""
    model: str
    num_chunks: int
    num_queries: int
    embedding_dim: int = 0
    index_build_time_s: float = 0.0
    metrics: dict = field(default_factory=dict)  # {k: {recall, mrr, ndcg}}
    avg_latency_ms: float = 0.0
    throughput_qps: float = 0.0
    sample_results: list = field(default_factory=list)  # Sample queries for inspection
    failed_queries: list = field(default_factory=list)  # Queries where no relevant doc was found


def run_benchmark(model: str, chunks: list[Chunk], qa_pairs: list[dict]) -> BenchmarkResult:
    """
    Run the full benchmark pipeline on a single embedding model.

    Steps:
      1. Build the vector index (embed all chunks)
      2. Run all QA queries and record retrieval results
      3. Compute Recall@K, MRR@K, nDCG@K for each K
      4. Measure latency and throughput

    Args:
        model:    Ollama model name.
        chunks:   Pre-chunked document list.
        qa_pairs: List of QA dicts with 'query' and 'relevant_doc_ids'.

    Returns:
        BenchmarkResult with all metrics populated.
    """
    print(f"\n{'='*60}")
    print(f"🚀 Running benchmark: {model}")
    print(f"{'='*60}")

    result = BenchmarkResult(model=model, num_chunks=len(chunks), num_queries=len(qa_pairs))

    # Create chunk lookup for sample output
    chunk_lookup = {c.chunk_id: c.text for c in chunks}

    # Step 1: Build index (with FAISS caching)
    index = FaissVectorIndex()
    t0 = time.time()
    index.build(chunks, model, use_cache=True)
    result.index_build_time_s = time.time() - t0
    result.embedding_dim = index.index.d  # FAISS dimension
    print(f"    ⏱  Index build time: {result.index_build_time_s:.1f}s")
    print(f"    📐 Embedding dimension: {result.embedding_dim}")

    # Step 2: Run queries
    max_k = max(TOP_K_VALUES)
    latencies = []
    all_retrieved = []  # list of ordered unique doc_ids per query
    all_results_raw = []  # store raw results for sample output

    print(f"    🔎 Running {len(qa_pairs)} queries...")
    for i, qa in enumerate(qa_pairs):
        query = qa["query"]

        t_start = time.time()
        query_vec = np.array(get_embedding(query, model), dtype=np.float32)
        results = index.search(query_vec, top_k=max_k)
        t_end = time.time()

        latencies.append((t_end - t_start) * 1000)  # milliseconds

        # Store raw results for sample output
        all_results_raw.append(results)

        # Deduplicate doc_ids while preserving rank order
        seen = set()
        doc_ids_ordered = []
        for _, doc_id, _ in results:
            if doc_id not in seen:
                seen.add(doc_id)
                doc_ids_ordered.append(doc_id)

        all_retrieved.append(doc_ids_ordered)

        if (i + 1) % 50 == 0:
            print(f"    📊 {i+1}/{len(qa_pairs)} queries completed")

    # Step 3: Compute metrics for each K value
    for k in TOP_K_VALUES:
        recalls, mrrs, ndcgs = [], [], []
        for i, qa in enumerate(qa_pairs):
            relevant = set(qa["relevant_doc_ids"])
            retrieved = all_retrieved[i]

            recalls.append(recall_at_k(retrieved, relevant, k))
            mrrs.append(mrr_at_k(retrieved, relevant, k))
            ndcgs.append(ndcg_at_k(retrieved, relevant, k))

        result.metrics[k] = {
            "recall": np.mean(recalls),
            "mrr": np.mean(mrrs),
            "ndcg": np.mean(ndcgs),
        }

    # Step 4: Latency and throughput
    result.avg_latency_ms = np.mean(latencies)
    total_time_s = sum(latencies) / 1000
    result.throughput_qps = len(qa_pairs) / total_time_s if total_time_s > 0 else 0

    # Step 5: Collect sample results and failed queries
    sample_k = 5  # How many results to show per sample
    num_samples = min(10, len(qa_pairs))  # Number of samples to collect

    for i in range(len(qa_pairs)):
        qa = qa_pairs[i]
        relevant = set(qa["relevant_doc_ids"])
        retrieved = all_retrieved[i]
        raw_results = all_results_raw[i]

        hit = any(d in relevant for d in retrieved[:sample_k])

        # Create sample result
        sample = SampleResult(
            query=qa["query"],
            relevant_doc_ids=qa["relevant_doc_ids"],
            retrieved_doc_ids=retrieved[:sample_k],
            retrieved_texts=[chunk_lookup.get(r[0], "")[:200] for r in raw_results[:sample_k]],
            scores=[r[2] for r in raw_results[:sample_k]],
            hit=hit,
        )

        # Collect some successful and some failed samples
        if i < num_samples:
            result.sample_results.append(sample)

        # Track failed queries (no hit in top-10)
        if not any(d in relevant for d in retrieved[:10]):
            result.failed_queries.append(sample)

    return result


def print_results_table(results: list[BenchmarkResult]):
    """Print a formatted comparison table of all benchmark results."""
    print("\n")
    print("=" * 90)
    print("📊  Benchmark Results — Hebrew Embedding Models (Legal Domain)")
    print("=" * 90)

    header = (
        f"{'Model':<25} {'Dim':>5} {'K':>3} "
        f"{'Recall@K':>10} {'MRR@K':>10} {'nDCG@K':>10} "
        f"{'Latency':>10} {'QPS':>8}"
    )
    print(header)
    print("-" * 90)

    for res in results:
        first_row = True
        for k in TOP_K_VALUES:
            m = res.metrics[k]
            model_col = res.model if first_row else ""
            dim_col = str(res.embedding_dim) if first_row else ""
            lat_col = f"{res.avg_latency_ms:.0f}ms" if first_row else ""
            qps_col = f"{res.throughput_qps:.1f}" if first_row else ""

            print(
                f"{model_col:<25} {dim_col:>5} {k:>3} "
                f"{m['recall']:>10.3f} {m['mrr']:>10.3f} {m['ndcg']:>10.3f} "
                f"{lat_col:>10} {qps_col:>8}"
            )
            first_row = False
        print("-" * 90)

    # Summary: best model by Recall@10
    if results:
        best = max(results, key=lambda r: r.metrics[10]["recall"])
        print(f"\n🏆 Best model (Recall@10): {best.model} "
              f"({best.metrics[10]['recall']:.3f})")


def print_sample_outputs(results: list[BenchmarkResult], num_samples: int = 3):
    """Print sample query results for qualitative inspection."""
    print("\n")
    print("=" * 90)
    print("🔍  Sample Query Results (Qualitative Inspection)")
    print("=" * 90)

    for res in results:
        print(f"\n{'─'*60}")
        print(f"📌 Model: {res.model}")
        print(f"{'─'*60}")

        samples_to_show = min(num_samples, len(res.sample_results))
        for i, sample in enumerate(res.sample_results[:samples_to_show]):
            status = "✅ HIT" if sample.hit else "❌ MISS"
            print(f"\n  [{i+1}] Query: {sample.query[:100]}{'...' if len(sample.query) > 100 else ''}")
            print(f"      Status: {status}")
            print(f"      Expected doc(s): {', '.join(sample.relevant_doc_ids[:3])}")
            print(f"      Retrieved docs:  {', '.join(sample.retrieved_doc_ids[:3])}")
            print(f"      Top scores: {[f'{s:.3f}' for s in sample.scores[:3]]}")

            # Show snippets of top 3 retrieved texts
            print(f"      Top 3 result snippets:")
            for j, text in enumerate(sample.retrieved_texts[:3]):
                if text:
                    snippet = text[:150].replace('\n', ' ')
                    doc_id = sample.retrieved_doc_ids[j] if j < len(sample.retrieved_doc_ids) else "?"
                    score = sample.scores[j] if j < len(sample.scores) else 0
                    print(f"        [{j+1}] (doc={doc_id}, score={score:.3f})")
                    print(f"            \"{snippet}...\"")


def print_failed_queries(results: list[BenchmarkResult], max_failures: int = 5):
    """Print queries where retrieval failed to find relevant documents."""
    print("\n")
    print("=" * 90)
    print("❌  Failed Queries Analysis (No relevant doc in top-10)")
    print("=" * 90)

    for res in results:
        num_failed = len(res.failed_queries)
        fail_rate = (num_failed / res.num_queries * 100) if res.num_queries > 0 else 0

        print(f"\n{'─'*60}")
        print(f"📌 Model: {res.model}")
        print(f"   Failed queries: {num_failed}/{res.num_queries} ({fail_rate:.1f}%)")
        print(f"{'─'*60}")

        if num_failed == 0:
            print("   🎉 All queries found relevant documents in top-10!")
            continue

        # Show some failed examples
        for i, sample in enumerate(res.failed_queries[:max_failures]):
            print(f"\n  [{i+1}] Query: {sample.query[:100]}{'...' if len(sample.query) > 100 else ''}")
            print(f"      Expected: {', '.join(sample.relevant_doc_ids[:2])}")
            print(f"      Got:      {', '.join(sample.retrieved_doc_ids[:3])}")
            print(f"      Scores:   {[f'{s:.3f}' for s in sample.scores[:3]]}")

            # Show snippets of top 3 retrieved texts
            print(f"      Top 3 result snippets:")
            for j, text in enumerate(sample.retrieved_texts[:3]):
                if text:
                    snippet = text[:150].replace('\n', ' ')
                    doc_id = sample.retrieved_doc_ids[j] if j < len(sample.retrieved_doc_ids) else "?"
                    score = sample.scores[j] if j < len(sample.scores) else 0
                    print(f"        [{j+1}] (doc={doc_id}, score={score:.3f})")
                    print(f"            \"{snippet}...\"")

        if num_failed > max_failures:
            print(f"\n   ... and {num_failed - max_failures} more failed queries")


def print_detailed_analysis(results: list[BenchmarkResult]):
    """Print detailed analysis comparing models."""
    print("\n")
    print("=" * 90)
    print("📈  Detailed Analysis")
    print("=" * 90)

    if len(results) < 2:
        print("\n   Need at least 2 models for comparative analysis.")
        return

    # Sort by Recall@10
    sorted_by_recall = sorted(results, key=lambda r: r.metrics[10]["recall"], reverse=True)

    print("\n📊 Ranking by Recall@10:")
    for i, res in enumerate(sorted_by_recall):
        recall = res.metrics[10]["recall"]
        bar = "█" * int(recall * 30)
        print(f"   {i+1}. {res.model:<25} {recall:.3f} {bar}")

    # Speed comparison
    print("\n⚡ Speed Comparison:")
    sorted_by_speed = sorted(results, key=lambda r: r.avg_latency_ms)
    for res in sorted_by_speed:
        bar = "█" * min(int(res.throughput_qps), 30)
        print(f"   {res.model:<25} {res.avg_latency_ms:6.0f}ms/query  {res.throughput_qps:5.1f} QPS {bar}")

    # Index build time
    print("\n🔧 Index Build Time:")
    for res in results:
        bar = "█" * min(int(res.index_build_time_s / 10), 30)
        print(f"   {res.model:<25} {res.index_build_time_s:6.1f}s for {res.num_chunks} chunks {bar}")

    # Best tradeoffs
    print("\n🎯 Model Selection Guide:")

    best_accuracy = max(results, key=lambda r: r.metrics[10]["recall"])
    print(f"   • Best accuracy:     {best_accuracy.model} (Recall@10: {best_accuracy.metrics[10]['recall']:.3f})")

    fastest = min(results, key=lambda r: r.avg_latency_ms)
    print(f"   • Fastest queries:   {fastest.model} ({fastest.avg_latency_ms:.0f}ms/query)")

    smallest = min(results, key=lambda r: r.embedding_dim)
    print(f"   • Smallest vectors:  {smallest.model} (dim={smallest.embedding_dim})")

    # Compute a balanced score: (recall + mrr + 1/latency_normalized)
    def balanced_score(r):
        latency_norm = 1 - (r.avg_latency_ms / max(x.avg_latency_ms for x in results))
        return r.metrics[10]["recall"] * 0.5 + r.metrics[10]["mrr"] * 0.3 + latency_norm * 0.2

    best_balanced = max(results, key=balanced_score)
    print(f"   • Best balanced:     {best_balanced.model} (accuracy + speed)")


def save_results(results: list[BenchmarkResult]):
    """Save benchmark results to a JSON file."""
    RESULTS_DIR.mkdir(exist_ok=True)
    out = []
    for r in results:
        # Serialize sample results
        sample_data = []
        for s in r.sample_results[:5]:  # Save up to 5 samples
            sample_data.append({
                "query": s.query,
                "relevant_doc_ids": s.relevant_doc_ids,
                "retrieved_doc_ids": s.retrieved_doc_ids,
                "retrieved_texts": [t[:200] for t in s.retrieved_texts],
                "scores": s.scores,
                "hit": s.hit,
            })

        # Serialize failed queries summary
        failed_data = []
        for s in r.failed_queries[:10]:  # Save up to 10 failed queries
            failed_data.append({
                "query": s.query,
                "relevant_doc_ids": s.relevant_doc_ids,
                "retrieved_doc_ids": s.retrieved_doc_ids,
            })

        out.append({
            "model": r.model,
            "embedding_dim": r.embedding_dim,
            "num_chunks": r.num_chunks,
            "num_queries": r.num_queries,
            "index_build_time_s": r.index_build_time_s,
            "avg_latency_ms": r.avg_latency_ms,
            "throughput_qps": r.throughput_qps,
            "metrics": {str(k): v for k, v in r.metrics.items()},
            "num_failed_queries": len(r.failed_queries),
            "fail_rate_percent": (len(r.failed_queries) / r.num_queries * 100) if r.num_queries > 0 else 0,
            "sample_results": sample_data,
            "failed_queries": failed_data,
        })

    path = RESULTS_DIR / "benchmark_results.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n💾 Results saved to: {path}")


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────
def check_ollama() -> list[str]:
    """
    Verify that Ollama is running and return the list of available models.

    Returns:
        List of installed model names, or empty list if Ollama is unreachable.
    """
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in resp.json().get("models", [])]
        print(f"✅ Ollama is running — available models: {models}")
        return models
    except Exception:
        print("❌ Ollama is not running! Start it with: ollama serve")
        print("   Then install embedding models:")
        for m in MODELS_TO_TEST:
            print(f"   ollama pull {m}")
        return []


def test_model_embedding(model: str) -> bool:
    """
    Test if a model can actually produce embeddings via the API.

    Args:
        model: Ollama model name.

    Returns:
        True if the model works, False otherwise.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": model, "input": "test"},
            timeout=30,
        )
        resp.raise_for_status()
        result = resp.json()
        return "embeddings" in result and len(result["embeddings"]) > 0
    except Exception as e:
        print(f"    ⚠ Model '{model}' failed embedding test: {e}")
        return False


def main():
    """
    Main entry point: load data, chunk documents, and run the benchmark
    on each configured Ollama embedding model.
    """
    # Verify Ollama is available
    available = check_ollama()
    if not available:
        return

    # Load datasets
    print("\n📂 Loading datasets...")
    wiki_docs = json.loads((DATA_DIR / "wikipedia_legal.json").read_text("utf-8"))
    court_docs = json.loads((DATA_DIR / "supreme_court.json").read_text("utf-8"))
    qa_pairs = json.loads((DATA_DIR / "qa_pairs.json").read_text("utf-8"))

    all_docs = wiki_docs + court_docs
    print(f"   Documents: {len(all_docs)}  |  Queries: {len(qa_pairs)}")

    # Chunk all documents
    chunks = chunk_documents(all_docs)
    print(f"   Chunks: {len(chunks)}  (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # Filter to models that are actually installed
    models_to_run = [m for m in MODELS_TO_TEST if any(m in a for a in available)]

    if not models_to_run:
        print(f"\n⚠ None of the requested models are installed.")
        print(f"  Installed: {available}")
        print(f"  Requested: {MODELS_TO_TEST}")
        print(f"\n  Install with: ollama pull <model>")
        return

    # Test each model to ensure it supports embeddings
    print(f"\n🧪 Testing models for embedding support...")
    working_models = []
    for model in models_to_run:
        print(f"  Testing '{model}'...", end=" ")
        if test_model_embedding(model):
            print("✅")
            working_models.append(model)
        else:
            print("❌ (skipping)")

    if not working_models:
        print(f"\n⚠ None of the models support embeddings or are available.")
        return

    print(f"\n🧪 Models to benchmark: {working_models}")

    # Run benchmark for each model
    results = []
    for model in working_models:
        try:
            result = run_benchmark(model, chunks, qa_pairs)
            results.append(result)
        except Exception as e:
            print(f"❌ Error with model {model}: {e}")

    # Print and save results
    if results:
        print_results_table(results)
        print_sample_outputs(results, num_samples=10)
        print_failed_queries(results, max_failures=10)
        print_detailed_analysis(results)
        save_results(results)

if __name__ == "__main__":
    main()
