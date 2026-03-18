import fasttext
import numpy as np
import os
import sys
from pathlib import Path
from collections import Counter
import math
import re

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def cosine_similarity(v1, v2):
    """The closer the result is to 1.0, the more similar the vectors are."""
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm == 0:
        return 0.0
    return np.dot(v1, v2) / norm


# ============================================================
# TF-IDF IMPLEMENTATION (from scratch, for teaching purposes)
# ============================================================

def tokenize(text):
    """Simple whitespace + punctuation tokenizer for Hebrew."""
    text = re.sub(r'[^\w\s]', '', text)
    return text.split()


def compute_tf(tokens):
    """Term Frequency: count of each word / total words in the chunk."""
    count = Counter(tokens)
    total = len(tokens)
    return {word: freq / total for word, freq in count.items()}


def compute_idf(corpus_tokens):
    """Inverse Document Frequency: log(total docs / docs containing word)."""
    num_docs = len(corpus_tokens)
    all_words = set(w for doc in corpus_tokens for w in doc)
    idf = {}
    for word in all_words:
        docs_with_word = sum(1 for doc in corpus_tokens if word in set(doc))
        idf[word] = math.log(num_docs / (1 + docs_with_word)) + 1  # smoothed IDF
    return idf


def tfidf_vector(tokens, idf, vocab):
    """Create a TF-IDF vector for a list of tokens given a vocabulary."""
    tf = compute_tf(tokens)
    vec = np.zeros(len(vocab))
    for i, word in enumerate(vocab):
        vec[i] = tf.get(word, 0.0) * idf.get(word, 0.0)
    return vec


def tfidf_search(query, chunks):
    """
    Rank chunks by TF-IDF cosine similarity to the query.
    Returns list of (chunk_index, chunk_text, score) sorted by score descending.
    """
    corpus_tokens = [tokenize(c) for c in chunks]
    query_tokens = tokenize(query)

    # Build vocabulary from corpus + query
    all_tokens = corpus_tokens + [query_tokens]
    idf = compute_idf(all_tokens)
    vocab = sorted(idf.keys())

    # Vectorize
    chunk_vecs = [tfidf_vector(t, idf, vocab) for t in corpus_tokens]
    query_vec = tfidf_vector(query_tokens, idf, vocab)

    results = []
    for i, cvec in enumerate(chunk_vecs):
        score = cosine_similarity(query_vec, cvec)
        results.append((i, chunks[i], score))

    results.sort(key=lambda x: x[2], reverse=True)
    return results


# ============================================================
# FASTTEXT MODEL LOADING
# ============================================================

SCRIPT_DIR = Path("/Users/assafspanier/Dropbox/MY_DOC/Teaching/HUJI/cursor_code/")
MODEL_PATH = SCRIPT_DIR / "cc.he.300.bin"

if not MODEL_PATH.exists():
    import subprocess

    # Method 1: Try fasttext's built-in downloader
    try:
        import fasttext.util
        original_dir = os.getcwd()
        os.chdir(SCRIPT_DIR)
        print("Downloading Hebrew FastText model via fasttext.util...")
        fasttext.util.download_model('he', if_exists='ignore')
        os.chdir(original_dir)
    except Exception as e:
        print(f"fasttext.util download failed: {e}")

    # Method 2: Try curl as fallback
    if not MODEL_PATH.exists():
        url = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.he.300.bin.gz"
        gz_path = SCRIPT_DIR / "cc.he.300.bin.gz"
        print(f"Trying curl download from {url}...")
        try:
            subprocess.run(["curl", "-L", "-o", str(gz_path), url], check=True)
            import gzip
            import shutil
            with gzip.open(gz_path, 'rb') as f_in, open(MODEL_PATH, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
            gz_path.unlink()
            print("Download and extraction complete.")
        except Exception as e:
            print(f"curl download failed: {e}")

    if not MODEL_PATH.exists():
        print("ERROR: Could not download the model automatically.")
        print("Please download it manually from:")
        print("  https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.he.300.bin")
        print(f"And place it at: {MODEL_PATH}")
        sys.exit(1)

print("Loading the FastText model... (This may take a moment)")
model = fasttext.load_model(str(MODEL_PATH))


def fasttext_search(query, chunks):
    """
    Rank chunks by FastText cosine similarity to the query.
    Returns list of (chunk_index, chunk_text, score) sorted by score descending.
    """
    query_vec = model.get_sentence_vector(query)
    chunk_vecs = [model.get_sentence_vector(c) for c in chunks]

    results = []
    for i, cvec in enumerate(chunk_vecs):
        score = cosine_similarity(query_vec, cvec)
        results.append((i, chunks[i], score))

    results.sort(key=lambda x: x[2], reverse=True)
    return results


# ============================================================
# HELPER: Run a comparison and print results side by side
# ============================================================

def run_comparison(query, chunks, example_title, expected_winner, correct_chunk_idx):
    """Run both methods on the same query and compare results."""
    print("\n" + "=" * 70)
    print(f"  {example_title}")
    print("=" * 70)
    print(f"\n  Query: '{query}'")
    print(f"  Correct answer: [{correct_chunk_idx}] '{chunks[correct_chunk_idx][:70]}...'")
    print(f"  Expected winner: {expected_winner}")

    # ---- Show sample of the actual vectors (for teaching) ----
    print("\n--- WHAT DO THE VECTORS LOOK LIKE? ---")

    # FastText vectors (dense, 300 dimensions)
    query_ft_vec = model.get_sentence_vector(query)
    correct_ft_vec = model.get_sentence_vector(chunks[correct_chunk_idx])
    print(f"\n  FastText vector (300 dims, dense — every dimension has a value):")
    print(f"    Query vector (first 10 of 300 dims):")
    print(f"      {np.array2string(query_ft_vec[:10], precision=4, separator=', ')}")
    print(f"    Correct chunk vector (first 10 of 300 dims):")
    print(f"      {np.array2string(correct_ft_vec[:10], precision=4, separator=', ')}")
    print(f"    Cosine similarity: {cosine_similarity(query_ft_vec, correct_ft_vec):.4f}")

    # TF-IDF vectors (sparse, high-dimensional)
    corpus_tokens = [tokenize(c) for c in chunks]
    query_tokens = tokenize(query)
    all_tokens = corpus_tokens + [query_tokens]
    idf = compute_idf(all_tokens)
    vocab = sorted(idf.keys())
    query_tfidf_vec = tfidf_vector(query_tokens, idf, vocab)
    correct_tfidf_vec = tfidf_vector(corpus_tokens[correct_chunk_idx], idf, vocab)

    # Show only non-zero entries (sparse vector!)
    query_nonzero = [(vocab[i], query_tfidf_vec[i]) for i in range(len(vocab)) if query_tfidf_vec[i] > 0]
    correct_nonzero = [(vocab[i], correct_tfidf_vec[i]) for i in range(len(vocab)) if correct_tfidf_vec[i] > 0]
    shared_words = set(w for w, _ in query_nonzero) & set(w for w, _ in correct_nonzero)

    print(f"\n  TF-IDF vector ({len(vocab)} dims, sparse — mostly zeros!):")
    print(f"    Query non-zero entries ({len(query_nonzero)} of {len(vocab)} dims):")
    for word, val in sorted(query_nonzero, key=lambda x: -x[1])[:8]:
        in_correct = " *SHARED*" if word in shared_words else ""
        print(f"      '{word}': {val:.4f}{in_correct}")
    if len(query_nonzero) > 8:
        print(f"      ... and {len(query_nonzero) - 8} more")
    print(f"    Correct chunk non-zero entries ({len(correct_nonzero)} of {len(vocab)} dims):")
    for word, val in sorted(correct_nonzero, key=lambda x: -x[1])[:8]:
        in_query = " *SHARED*" if word in shared_words else ""
        print(f"      '{word}': {val:.4f}{in_query}")
    if len(correct_nonzero) > 8:
        print(f"      ... and {len(correct_nonzero) - 8} more")
    print(f"    Shared keywords: {shared_words if shared_words else '{none!}'}")
    print(f"    Cosine similarity: {cosine_similarity(query_tfidf_vec, correct_tfidf_vec):.4f}")

    # --- FastText ---
    ft_results = fasttext_search(query, chunks)
    ft_top_idx = ft_results[0][0]
    ft_correct = "CORRECT" if ft_top_idx == correct_chunk_idx else "WRONG"

    print(f"\n--- FastText (Semantic Embeddings) --- Top pick: {ft_correct}")
    for rank, (idx, chunk, score) in enumerate(ft_results[:5], 1):
        marker = " <-- TOP" if rank == 1 else ""
        correct = " <-- CORRECT ANSWER" if idx == correct_chunk_idx and rank > 1 else ""
        print(f"  #{rank} [{idx:2d}] [{score:.4f}] {chunk[:65]}...{marker}{correct}")
    print(f"  ... ({len(ft_results) - 5} more chunks omitted)")

    # --- TF-IDF ---
    tfidf_results = tfidf_search(query, chunks)
    tfidf_top_idx = tfidf_results[0][0]
    tfidf_correct = "CORRECT" if tfidf_top_idx == correct_chunk_idx else "WRONG"

    print(f"\n--- TF-IDF (Keyword Matching) --- Top pick: {tfidf_correct}")
    for rank, (idx, chunk, score) in enumerate(tfidf_results[:5], 1):
        marker = " <-- TOP" if rank == 1 else ""
        correct = " <-- CORRECT ANSWER" if idx == correct_chunk_idx and rank > 1 else ""
        print(f"  #{rank} [{idx:2d}] [{score:.4f}] {chunk[:65]}...{marker}{correct}")
    print(f"  ... ({len(tfidf_results) - 5} more chunks omitted)")

    # --- Verdict ---
    print(f"\n--- VERDICT ---")
    print(f"  FastText top:  [{ft_top_idx:2d}] {ft_correct}  '{chunks[ft_top_idx][:55]}...'")
    print(f"  TF-IDF top:    [{tfidf_top_idx:2d}] {tfidf_correct}  '{chunks[tfidf_top_idx][:55]}...'")

    if ft_top_idx == correct_chunk_idx and tfidf_top_idx != correct_chunk_idx:
        print("  >>> FastText WINS — understood meaning despite no shared keywords!")
    elif tfidf_top_idx == correct_chunk_idx and ft_top_idx != correct_chunk_idx:
        print("  >>> TF-IDF WINS — precise keyword matching beat semantic confusion!")
    elif ft_top_idx == correct_chunk_idx and tfidf_top_idx == correct_chunk_idx:
        print("  >>> Both methods found the correct answer!")
    else:
        print("  >>> Neither method found the correct answer.")

    return ft_top_idx, tfidf_top_idx


# ============================================================
# THE DOCUMENT: A rich Hebrew knowledge base
# ============================================================
# Designed with "distractor" chunks — chunks that are semantically
# similar to each other (e.g., multiple CS topics, multiple health
# topics) to make it harder for embedding-based search.
# ============================================================

document = """
שפת פייתון פותחה על ידי גווידו ואן רוסום בתחילת שנות התשעים והיא נחשבת לאחת השפות הקלות ביותר ללמידה בזכות התחביר הנקי והפשוט שלה.
ג'אווה היא שפת תכנות פופולרית שמשמשת רבות בפיתוח אפליקציות לאנדרואיד ובמערכות ארגוניות גדולות ומורכבות.
בינה מלאכותית מודרנית מסתמכת רבות על למידה עמוקה ורשתות נוירונים מלאכותיות כדי לזהות דפוסים במידע.
עיבוד שפה טבעית הוא תחום במדעי המחשב העוסק בהבנה וייצור של טקסט אנושי על ידי מחשבים ומערכות אוטומטיות.
למידת מכונה היא ענף של בינה מלאכותית שבו המחשב לומד מדוגמאות במקום להיות מתוכנת במפורש עם חוקים קבועים.
העיר ירושלים מוקפת בהרים ונחשבת לאחת הערים העתיקות בעולם והיא משמשת כבירת מדינת ישראל.
תל אביב היא העיר הגדולה ביותר במטרופולין המרכזי של ישראל ומהווה מרכז כלכלי ותרבותי מוביל.
כדי לשמור על בריאות הלב מומלץ לבצע פעילות אירובית כמו ריצה או שחייה לפחות שלוש פעמים בשבוע.
תזונה מאוזנת הכוללת ירקות פירות דגנים מלאים וחלבון דל שומן חיונית לשמירה על מצב בריאותי תקין.
רופאים ממליצים לישון בין שבע לשמונה שעות בלילה כדי לאפשר לגוף להתאושש ולשמור על תפקוד מיטבי של המוח.
אלגוריתם החיפוש הבינארי מחלק את מערך הנתונים לשניים בכל צעד ולכן סיבוכיות הזמן שלו היא לוגריתמית.
מבנה הנתונים של עץ חיפוש בינארי מאפשר הכנסה חיפוש ומחיקה ביעילות כאשר העץ מאוזן.
הפרוטוקול של HTTP הוא הבסיס לתקשורת באינטרנט ומאפשר העברת דפי אינטרנט בין שרתים ודפדפנים.
מסד נתונים רלציוני מארגן מידע בטבלאות עם שורות ועמודות ומשתמש בשפת SQL לביצוע שאילתות.
אלברט איינשטיין פרסם את תורת היחסות הפרטית בשנת 1905 ושינה את הבנת המדע של חלל זמן ואנרגיה.
המהפכה התעשייתית שהחלה באנגליה במאה השמונה עשרה שינתה את פני החברה האנושית מקצה לקצה.
ספריית NumPy בפייתון מספקת כלים יעילים לחישובים מתמטיים על מערכים ומטריצות מספריות.
הצפנת מידע באמצעות פרוטוקול TLS מגנה על נתונים רגישים שעוברים ברשת מפני ציתות וגניבה.
החללית אפולו 11 נחתה על הירח ביולי 1969 וניל ארמסטרונג היה האדם הראשון שדרך על פני הירח.
המדען יצחק ניוטון גילה את חוקי התנועה וכוח הכבידה שהניחו את הבסיס לפיזיקה הקלאסית.
"""

# Split into chunks (sentences)
chunks = [chunk.strip() for chunk in document.split('.') if chunk.strip()]

print(f"\nLoaded {len(chunks)} chunks from document.\n")
print("Chunks overview:")
for i, c in enumerate(chunks):
    print(f"  [{i:2d}] {c[:70]}...")


print("\n\n" + "#" * 70)
print("#  RUNNING COMPARISONS")
print("#" * 70)


# ============================================================
# EXAMPLE 1: FastText WINS
# ============================================================
# DESIGN RATIONALE:
#   Query: "How can a machine identify patterns and improve by itself?"
#   Correct answer: [4] Machine Learning — "the computer learns from
#   examples instead of being explicitly programmed"
#
#   WHY FASTTEXT WINS:
#   - The query says "מכונה" "לזהות" "דפוסים" "להשתפר" — NONE of
#     these exact words appear in chunk [4].
#   - FastText understands that "להשתפר בעצמה" means something like
#     "לומד מדוגמאות" (learning from examples).
#
#   WHY TF-IDF FAILS:
#   - "לזהות" and "דפוסים" DO appear in chunk [2] (AI/deep learning),
#     so TF-IDF will match the WRONG chunk.
#   - Zero keyword overlap with the correct chunk [4].

run_comparison(
    query="איך מכונה יכולה לזהות דפוסים ולהשתפר בעצמה?",
    chunks=chunks,
    example_title="EXAMPLE 1: FastText WINS — Semantic Understanding",
    expected_winner="FastText — understands meaning despite zero keyword overlap",
    correct_chunk_idx=4  # Machine learning chunk
)


# ============================================================
# EXAMPLE 2: TF-IDF WINS
# ============================================================
# DESIGN RATIONALE:
#   Query: "What does the TLS protocol do to protect data on the network?"
#   Correct answer: [17] TLS encryption chunk
#
#   WHY TF-IDF WINS:
#   - "TLS", "פרוטוקול", "נתונים", "רשת", "להגן" are rare and
#     specific — they appear ONLY in chunk [17].
#   - TF-IDF's IDF component gives huge weight to "TLS".
#
#   WHY FASTTEXT STRUGGLES:
#   - Multiple networking chunks compete: HTTP (#12), databases (#13),
#     encryption (#17). They all live in the same semantic neighborhood.
#   - FastText may rank HTTP (#12) higher because "פרוטוקול" and
#     "רשת" are semantically very close to HTTP concepts.

run_comparison(
    query="מה עושה פרוטוקול TLS כדי להגן על נתונים ברשת?",
    chunks=chunks,
    example_title="EXAMPLE 2: TF-IDF WINS — Specific Keywords",
    expected_winner="TF-IDF — rare terms (TLS) directly match the correct chunk",
    correct_chunk_idx=17  # TLS encryption chunk
)


# ============================================================
# EXAMPLE 3: FastText WINS — Paraphrased history
# ============================================================
# Query: "Who changed the way we understand the universe?"
# Correct: [14] Einstein — "changed understanding of space, time, energy"
#
# "היקום" (universe) doesn't appear in the chunk, but FastText
# connects it to "חלל זמן ואנרגיה" (space, time, energy).
# TF-IDF only sees "שינה" which appears in multiple chunks.

run_comparison(
    query="מי שינה את הדרך שבה אנחנו מבינים את היקום?",
    chunks=chunks,
    example_title="EXAMPLE 3: FastText WINS — Paraphrased History",
    expected_winner="FastText — connects 'היקום' (universe) to 'חלל זמן' (space-time)",
    correct_chunk_idx=14  # Einstein chunk
)


# ============================================================
# EXAMPLE 4: TF-IDF WINS — SQL jargon
# ============================================================
# Query: "How does SQL work with tables, rows and columns?"
# Correct: [13] SQL/relational database chunk
#
# "SQL", "טבלאות", "שורות", "עמודות" are unique to chunk [13].
# FastText sees all data-related chunks as similar.

run_comparison(
    query="איך SQL עובד עם טבלאות שורות ועמודות?",
    chunks=chunks,
    example_title="EXAMPLE 4: TF-IDF WINS — Technical Jargon",
    expected_winner="TF-IDF — SQL, טבלאות, שורות, עמודות are unique to one chunk",
    correct_chunk_idx=13  # SQL database chunk
)


# ============================================================
# BONUS: Great for class discussion
# ============================================================
# Query uses casual everyday language to describe "machine learning"
# without any technical terms.

run_comparison(
    query="איך מחשב יכול ללמוד לבד בלי שמתכנת אותו?",
    chunks=chunks,
    example_title="BONUS: Discuss in class — everyday language for a technical concept",
    expected_winner="FastText likely — casual paraphrase of 'machine learning'",
    correct_chunk_idx=4  # Machine learning chunk
)


# ============================================================
# SUMMARY TABLE
# ============================================================

print("\n\n" + "=" * 70)
print("  SUMMARY: WHEN TO USE WHICH METHOD?")
print("=" * 70)
print("""
+---------------------------------------------------------------------+
|                    FastText (Semantic Embeddings)                    |
+---------------------------------------------------------------------+
| STRENGTHS:                                                          |
|   - Understands synonyms and paraphrasing                           |
|   - Works when query uses different words than the document         |
|   - Captures semantic relationships (king-queen, doctor-hospital)   |
| WEAKNESSES:                                                         |
|   - Confuses topics in the same domain (all CS chunks look alike)   |
|   - Requires a large pretrained model (~4-7 GB)                     |
|   - Slower to load and compute                                      |
+---------------------------------------------------------------------+

+---------------------------------------------------------------------+
|                       TF-IDF (Keyword Matching)                     |
+---------------------------------------------------------------------+
| STRENGTHS:                                                          |
|   - Excellent when query contains rare/unique keywords              |
|   - Fast, lightweight, no model to download                         |
|   - Very precise for domain-specific jargon and proper nouns        |
| WEAKNESSES:                                                         |
|   - Fails when user uses different words for the same concept       |
|   - No understanding of meaning — purely statistical                |
|   - Can't handle typos or morphological variations well             |
+---------------------------------------------------------------------+

KEY INSIGHT:
  In practice, modern RAG systems often combine BOTH approaches
  (called "hybrid search") to get the best of both worlds!

  Hybrid formula:  final_score = a * fasttext_score + (1-a) * tfidf_score
  where 'a' is a tunable weight, typically between 0.5 and 0.7.
""")