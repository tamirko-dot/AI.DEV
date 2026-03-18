import fasttext
import faiss
import numpy as np
from pathlib import Path

print("Loading FastText model...")
# Load the Hebrew FastText model

SCRIPT_DIR = Path("/Users/assafspanier/Dropbox/MY_DOC/Teaching/HUJI/cursor_code/")
MODEL_PATH = SCRIPT_DIR / "cc.he.300.bin"

model = fasttext.load_model(str(MODEL_PATH))

# 1. Prepare a larger dataset of chunks (representing our "Database")
# In a real scenario, this could be millions of rows loaded from a file/DB.
database_chunks = [
    "שפת פייתון פותחה בשנות התשעים והיא נחשבת קלה ללמידה.",
    "בינה מלאכותית מודרנית מסתמכת רבות על רשתות נוירונים עמוקות.",
    "העיר ירושלים הרים סביב לה והיא בירת ישראל.",
    "כדי לשמור על כושר מומלץ לבצע פעילות גופנית לפחות שלוש פעמים בשבוע.",
    "אלגוריתמים של למידת מכונה דורשים כוח עיבוד משמעותי.",
    "תל אביב היא עיר חוף מרכזית בישראל המוכרת בזכות חיי הלילה שלה.",
    "תזונה נכונה עשירה בירקות וחלבונים תורמת לבריאות הכללית."
]

print("Generating vectors for the database...")
# 2. Vectorize all chunks
# FastText outputs vectors of size 300.
dimension = 300
chunk_vectors = [model.get_sentence_vector(chunk) for chunk in database_chunks]

# FAISS requires vectors to be in a numpy array of type float32
vector_matrix = np.array(chunk_vectors).astype('float32')

# 3. Normalize vectors to prepare for Cosine Similarity search
# In FAISS, doing Inner Product (IP) on L2-normalized vectors is mathematically equivalent to Cosine Similarity.
faiss.normalize_L2(vector_matrix)

# 4. Build the FAISS Index
print("Building FAISS index...")
# IndexFlatIP creates a basic, exact-search index using Inner Product
index = faiss.IndexFlatIP(dimension)

# Add our vectorized database into the index
index.add(vector_matrix)
print(f"Total vectors currently in the FAISS index: {index.ntotal}")

# 5. The User Query (Retrieval)
query = "איזו עיר מתאימה לבילויים וקרובה לים?"
query_vector = model.get_sentence_vector(query)

# Convert query to float32 matrix and normalize it (just like the database vectors)
query_matrix = np.array([query_vector]).astype('float32')
faiss.normalize_L2(query_matrix)

# 6. Search the Index
# 'k' is the number of top results we want to retrieve
k = 2
print(f"\nSearching for: '{query}'")
print("-" * 50)

# index.search returns the similarity scores (distances) and the indices of the best matches
scores, indices = index.search(query_matrix, k)

# Print the top 'k' results
for i in range(k):
    # Get the index of the matching chunk
    match_index = indices[0][i]
    score = scores[0][i]
    matched_text = database_chunks[match_index]

    print(f"Rank {i + 1}:")
    print(f"Text: '{matched_text}'")
    print(f"Similarity Score: {score:.4f}\n")