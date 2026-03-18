import re
import numpy as np
from typing import List
from collections import Counter
import math

# ------------------------------------------------------------
# 1. Fixed-Size Chunking
# ------------------------------------------------------------

def fixed_sized_chunking(text: str, chunk_size: int = 500, overlap: int = 0) -> List[str]:
    """
    Split text into fixed-size character chunks with optional overlap.
    """
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk.strip())
    return chunks


# ------------------------------------------------------------
# 2. Recursive Chunking (natural separators)
# ------------------------------------------------------------

def recursive_chunking(text: str, max_chunk_size: int = 500) -> List[str]:
    """
    Chunk by paragraphs → sentences → fallback to fixed split.
    """
    paragraphs = text.split("\n")
    chunks = []

    for para in paragraphs:
        if len(para) <= max_chunk_size:
            chunks.append(para.strip())
        else:
            sentences = re.split(r'(?<=[.!?])\s+', para)
            current = ""

            for sentence in sentences:
                if len(current) + len(sentence) <= max_chunk_size:
                    current += " " + sentence
                else:
                    chunks.append(current.strip())
                    current = sentence

            if current:
                chunks.append(current.strip())

    return [c for c in chunks if c]


# ------------------------------------------------------------
# 3. Semantic Chunking (TF-IDF similarity between sentences)
# ------------------------------------------------------------

def tokenize(text):
    text = re.sub(r'[^\w\s]', '', text.lower())
    return text.split()


def compute_tf(tokens):
    count = Counter(tokens)
    total = len(tokens)
    return {w: c / total for w, c in count.items()}


def compute_idf(corpus):
    num_docs = len(corpus)
    vocab = set(word for doc in corpus for word in doc)
    idf = {}
    for word in vocab:
        docs_with_word = sum(1 for doc in corpus if word in doc)
        idf[word] = math.log(num_docs / (1 + docs_with_word)) + 1
    return idf


def tfidf_vector(tokens, idf, vocab):
    tf = compute_tf(tokens)
    vec = np.zeros(len(vocab))
    for i, word in enumerate(vocab):
        vec[i] = tf.get(word, 0) * idf.get(word, 0)
    return vec


def cosine_similarity(v1, v2):
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 0.0
    return np.dot(v1, v2) / denom


def semantic_chunking(text: str, threshold: float = 0.2) -> List[str]:
    """
    Merge adjacent sentences if cosine similarity >= threshold.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    tokenized = [tokenize(s) for s in sentences]

    idf = compute_idf(tokenized)
    vocab = sorted(idf.keys())
    vectors = [tfidf_vector(t, idf, vocab) for t in tokenized]

    chunks = []
    current_chunk = sentences[0]

    for i in range(1, len(sentences)):
        sim = cosine_similarity(vectors[i - 1], vectors[i])
        if sim >= threshold:
            current_chunk += " " + sentences[i]
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentences[i]

    chunks.append(current_chunk.strip())
    return chunks


# ------------------------------------------------------------
# 4. Structure-Based Chunking
# ------------------------------------------------------------

def structure_based_chunking(text: str) -> List[str]:
    """
    Split text by headings (lines in ALL CAPS or numbered headings).
    """
    lines = text.split("\n")
    chunks = []
    current = ""

    for line in lines:
        if re.match(r'^\d+\.|^[A-Z\s]{5,}$', line.strip()):
            if current:
                chunks.append(current.strip())
                current = ""
        current += line + "\n"

    if current:
        chunks.append(current.strip())

    return chunks


def count_broken_sentences(chunks: List[str]) -> int:
    """
    Count chunks that do not end with proper punctuation.
    """
    broken = 0
    for chunk in chunks:
        if not re.search(r'[.!?]\s*$', chunk.strip()):
            broken += 1
    return broken


def hybrid_search(query, chunks, alpha=0.6):
    """
    Combine FastText and TF-IDF scores.
    final_score = alpha * fasttext + (1-alpha) * tfidf
    """
    ft_results = fasttext_search(query, chunks)
    tfidf_results = tfidf_search(query, chunks)

    # Convert to dict for fast lookup
    ft_dict = {idx: score for idx, _, score in ft_results}
    tfidf_dict = {idx: score for idx, _, score in tfidf_results}

    combined = []
    for i in range(len(chunks)):
        score = alpha * ft_dict.get(i, 0) + (1 - alpha) * tfidf_dict.get(i, 0)
        combined.append((i, chunks[i], score))

    combined.sort(key=lambda x: x[2], reverse=True)
    return combined


def ask(query: str, chunks: List[str], top_k: int = 3):
    """
    Retrieve top_k relevant chunks using TF-IDF.
    """
    results = tfidf_search(query, chunks)[:top_k]

    for rank, (idx, chunk, score) in enumerate(results, 1):
        print(f"\nRank {rank}")
        print(f"Chunk #{idx}")
        print(f"Score: {score:.4f}")
        print(f"Preview: {chunk[:100]}...")
    
    return results
