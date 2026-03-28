"""
vector_store.py
---------------
Handles all RAG operations against the Supabase / pgvector backend.

Table schema expected in Supabase (run once):
  create extension if not exists vector;

  create table legal_documents (
      id          bigserial primary key,
      content     text,
      metadata    jsonb,
      embedding   vector(1536)   -- matches text-embedding-3-small dimensions
  );

  create index on legal_documents
      using ivfflat (embedding vector_cosine_ops)
      with (lists = 100);
"""

import os
from typing import List

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain.schema import Document
from supabase import create_client, Client
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# Supabase client
# ---------------------------------------------------------------------------

def _get_supabase_client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    return create_client(url, key)


# ---------------------------------------------------------------------------
# Embeddings model
# ---------------------------------------------------------------------------

def _get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.environ["OPENAI_API_KEY"],
    )


# ---------------------------------------------------------------------------
# LangChain vector store wrapper
# ---------------------------------------------------------------------------

def get_vector_store() -> SupabaseVectorStore:
    """Return a ready-to-query LangChain SupabaseVectorStore."""
    client = _get_supabase_client()
    embeddings = _get_embeddings()
    return SupabaseVectorStore(
        client=client,
        embedding=embeddings,
        table_name="legal_documents",
        query_name="match_legal_documents",   # Supabase RPC function (see below)
    )


# ---------------------------------------------------------------------------
# Utility: ingest documents (run this offline to populate the DB)
# ---------------------------------------------------------------------------

def ingest_documents(documents: List[Document]) -> None:
    """
    Embed and store a list of LangChain Documents in Supabase.

    Usage example:
        from langchain.schema import Document
        docs = [Document(page_content="Consumer Protection Act §5 ...", metadata={"source": "FTC"})]
        ingest_documents(docs)
    """
    store = get_vector_store()
    store.add_documents(documents)
    print(f"[vector_store] Ingested {len(documents)} document(s).")


# ---------------------------------------------------------------------------
# CrewAI Tool: query the RAG store
# ---------------------------------------------------------------------------

class RAGQueryInput(BaseModel):
    query: str = Field(..., description="Legal question or consumer complaint topic to search for.")
    k: int = Field(default=5, description="Number of relevant document chunks to retrieve.")


class LegalRAGTool(BaseTool):
    """Search the Supabase vector store for relevant consumer-law statutes and precedents."""

    name: str = "legal_rag_search"
    description: str = (
        "Search the internal legal knowledge base (Supabase pgvector) for statutes, "
        "regulations, and consumer-protection precedents relevant to a given complaint. "
        "Returns the top-k most semantically similar document chunks."
    )
    args_schema: type[BaseModel] = RAGQueryInput

    def _run(self, query: str, k: int = 5) -> str:
        store = get_vector_store()
        results: List[Document] = store.similarity_search(query, k=k)

        if not results:
            return "No relevant legal documents found in the knowledge base."

        formatted = []
        for i, doc in enumerate(results, 1):
            source = doc.metadata.get("source", "Unknown")
            formatted.append(f"[{i}] Source: {source}\n{doc.page_content}")

        return "\n\n---\n\n".join(formatted)


# ---------------------------------------------------------------------------
# Supabase RPC function (create this in the Supabase SQL editor)
# ---------------------------------------------------------------------------
# Run this SQL once in your Supabase project:
#
# create or replace function match_legal_documents(
#     query_embedding  vector(1536),
#     match_count      int default 5
# )
# returns table (
#     id        bigint,
#     content   text,
#     metadata  jsonb,
#     similarity float
# )
# language plpgsql
# as $$
# begin
#     return query
#     select
#         legal_documents.id,
#         legal_documents.content,
#         legal_documents.metadata,
#         1 - (legal_documents.embedding <=> query_embedding) as similarity
#     from legal_documents
#     order by legal_documents.embedding <=> query_embedding
#     limit match_count;
# end;
# $$;
