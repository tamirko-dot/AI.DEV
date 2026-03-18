"""
Exercise: Building a RAG-Powered CRM Assistant
================================================
In this exercise you'll build a system that lets users ask
free-text questions about customer interactions — and get
accurate, context-grounded answers.

Setup:
    pip install chromadb openai

Environment:
    export OPENAI_API_KEY="sk-..."
"""

import chromadb
from openai import OpenAI
from config import API_KEY

client = OpenAI(api_key=API_KEY)

# ============================================================
# STEP 1: CRM Data — Customer Interaction Records
# ============================================================

crm_records = [
    {
        "id": "rec_001",
        "customer": "Dana Cohen",
        "date": "2025-01-15",
        "type": "complaint",
        "text": "Dana Cohen called to report that her shipment arrived damaged. She requested an immediate replacement. The agent promised a new shipment within 3 business days."
    },
    {
        "id": "rec_002",
        "customer": "Joe Levy",
        "date": "2025-02-03",
        "type": "sale",
        "text": "Joe Levy purchased an annual premium package. He mentioned interest in personal onboarding training. A follow-up call was scheduled for next week."
    },
    {
        "id": "rec_003",
        "customer": "Michelle Abraham",
        "date": "2025-02-10",
        "type": "support",
        "text": "Michelle Abraham opened a technical ticket — the system won't let her log in from her mobile device. A password reset was performed and a verification email was sent."
    },
    {
        "id": "rec_004",
        "customer": "Dana Cohen",
        "date": "2025-02-20",
        "type": "follow-up",
        "text": "Follow-up call with Dana Cohen. She confirmed the replacement product arrived in good condition. She is satisfied. A 15% discount on her next purchase was offered as compensation."
    },
    {
        "id": "rec_005",
        "customer": "Joe Levy",
        "date": "2025-03-01",
        "type": "support",
        "text": "Joe Levy requested an upgrade to his package — adding 3 additional user seats. He was referred to the sales department to finalize the deal."
    },
    {
        "id": "rec_006",
        "customer": "Ron Mizrahi",
        "date": "2025-03-05",
        "type": "complaint",
        "text": "Ron Mizrahi complained that his invoice shows a double charge. He was transferred to the finance team for investigation. Ron warned that if it isn't resolved within two days, he will cancel his account."
    },
]

# ============================================================
# STEP 2: Load Data into ChromaDB (Vector Store)
# ============================================================

chroma_client = chromadb.Client()  # In-memory — no server needed

collection = chroma_client.create_collection(
    name="crm_interactions",
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=[r["id"] for r in crm_records],
    documents=[r["text"] for r in crm_records],
    metadatas=[
        {"customer": r["customer"], "date": r["date"], "type": r["type"]}
        for r in crm_records
    ],
)

print(f"Loaded {collection.count()} records into ChromaDB\n")

# ============================================================
# STEP 3: The RAG Function — Retrieve + Generate
# ============================================================

def ask_crm(question: str, n_results: int = 3) -> str:
    """
    Takes a free-text question, retrieves relevant CRM records,
    and passes them as context to an LLM that composes an answer.
    """

    # --- Part A: Retrieval ---
    results = collection.query(
        query_texts=[question],
        n_results=n_results,
    )

    retrieved_docs = results["documents"][0]
    retrieved_meta = results["metadatas"][0]

    # Print what was retrieved (for learning purposes)
    print("Retrieved records:")
    for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_meta)):
        print(f"   {i+1}. [{meta['date']}] {meta['customer']} ({meta['type']})")
    print()

    # --- Part B: Build the Prompt ---
    context = "\n---\n".join(retrieved_docs)

    prompt = f"""You are an intelligent CRM assistant. Answer the question based ONLY on the records below.
If the information is insufficient, say so explicitly. Do NOT make up information.

Records:
{context}

Question: {question}
"""

    # --- Part C: Generation ---
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )

    return response.choices[0].message.content


# ============================================================
# STEP 4: Run — Sample Questions
# ============================================================

questions = [
    "What is the status of Dana Cohen's complaint?",
    "Which customers might be at risk of churning?",
    "What did Joe Levy purchase and what did he ask for afterwards?",
]

for q in questions:
    print(f"Question: {q}")
    answer = ask_crm(q)
    print(f"Answer:   {answer}")
    print("=" * 60 + "\n")
