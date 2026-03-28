#!/usr/bin/env python3
"""
CrewAI Multi-Agent Pipeline — NebulaForge Intelligence Crew
============================================================
Agents:
  1. Web Researcher        — searches the live web via Serper
  2. Document Analyst       — searches the internal PDF via custom RAG
  3. Faithfulness Auditor   — verifies Document Analyst answers against source
  4. Report Compiler        — merges findings into a final brief
  5. Email Dispatcher       — sends the brief via Gmail (Composio)

Run:
    cp .env.example .env   # fill in your keys
    pip install -r requirements.txt
    python main.py
"""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()  # reads .env

# ── crewAI imports ──────────────────────────────────────────────────
from crewai import Agent, Crew, LLM, Process, Task
from crewai_tools import SerperDevTool

# ── Composio imports (crewAI 1.10.1 pattern) ──────────────────────
from composio import Composio
from composio_crewai import CrewAIProvider

# ── Our custom RAG tool ─────────────────────────────────────────────
from rag_tool import DocumentRAGTool


# ═══════════════════════════════════════════════════════════════════
# LLM CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

llm = LLM(
    model="openai/gpt-4o-mini",
    api_key=os.environ.get("OPENAI_API_KEY"),
    temperature=0.7,
    max_tokens=1000,
    max_retry_limit=5,
)


# ═══════════════════════════════════════════════════════════════════
# TOOLS
# ═══════════════════════════════════════════════════════════════════

# 1) Serper web search  (needs SERPER_API_KEY in env)
serper_tool = SerperDevTool()

# 2) Custom document RAG  (no API key needed — runs locally)
#    The PDF path is set here — change it to point to any PDF you want.
PDF_PATH = os.path.join(os.path.dirname(__file__), "nebulaforge_internal_report.pdf")
rag_tool = DocumentRAGTool(pdf_path=PDF_PATH)

# 3) Composio Gmail tools  (needs COMPOSIO_API_KEY + connected Gmail)
user_id = os.environ.get("USER_ID")

composio = Composio(provider=CrewAIProvider())

gmail_tools = composio.tools.get(
    user_id=user_id,
    tools=["GMAIL_SEND_EMAIL", "GMAIL_CREATE_EMAIL_DRAFT"],
)


# ═══════════════════════════════════════════════════════════════════
# AGENTS
# ═══════════════════════════════════════════════════════════════════

web_researcher = Agent(
    role="Senior Web Researcher",
    goal=(
        "Find the latest public information about quantum-hybrid computing "
        "and post-quantum cryptography trends in the enterprise SaaS space."
    ),
    backstory=(
        "You are an elite technology analyst who monitors the cutting edge "
        "of quantum computing and cybersecurity for a top-tier advisory firm."
    ),
    tools=[serper_tool],
    llm=llm,
    verbose=True,
    max_iter=5,
)

document_analyst = Agent(
    role="Internal Document Analyst",
    goal=(
        "Extract precise facts, figures, and strategic details from "
        "NebulaForge Technologies' confidential Q4 2025 report."
    ),
    backstory=(
        "You are a meticulous business analyst with access to NebulaForge's "
        "internal knowledge base. You always cite specific numbers and names."
    ),
    tools=[rag_tool],
    llm=llm,
    verbose=True,
    max_iter=5,
)

report_compiler = Agent(
    role="Executive Report Compiler",
    goal=(
        "Synthesize web research and internal document findings into a "
        "clear, concise executive brief (under 500 words)."
    ),
    backstory=(
        "You are a seasoned communications director who distills complex "
        "technical and financial information into board-ready summaries."
    ),
    llm=llm,
    verbose=True,
    max_iter=3,
)

email_dispatcher = Agent(
    role="Email Dispatcher",
    goal="Send the final executive brief to the specified recipient via Gmail.",
    backstory=(
        "You are an executive assistant responsible for distributing "
        "confidential reports to the leadership team."
    ),
    tools=gmail_tools,
    llm=llm,
    verbose=True,
    max_iter=3,
)

faithfulness_checker = Agent(
    role="Faithfulness Auditor",
    goal=(
        "Verify that every claim in the Document Analyst's answers is "
        "directly supported by the retrieved document chunks. Flag any "
        "hallucinated or unsupported claims."
    ),
    backstory=(
        "You are a rigorous QA auditor specializing in AI-generated content. "
        "You compare answers against source material word by word. You never "
        "let an unsupported claim pass. You are skeptical by nature."
    ),
    tools=[rag_tool],
    llm=LLM(
        model="openai/gpt-4o-mini",
        api_key=os.environ.get("OPENAI_API_KEY"),
        temperature=0,       # deterministic for consistent auditing
        max_tokens=1500,
        max_retry_limit=5,
    ),
    verbose=True,
    max_iter=5,
)


# ═══════════════════════════════════════════════════════════════════
# TASKS
# ═══════════════════════════════════════════════════════════════════

task_web_research = Task(
    description=(
        "Search the web for the latest developments (2025-2026) in:\n"
        "  - Quantum-hybrid computing for enterprise workloads\n"
        "  - Post-quantum / lattice-based cryptography standards\n"
        "  - Any public mentions of 'Prismatic Resonance Engine' or 'NebulaForge'\n"
        "Summarise your findings in 3-5 bullet points with sources."
    ),
    expected_output=(
        "A bullet-point summary of current industry trends and any public "
        "mentions of NebulaForge or the Prismatic Resonance Engine."
    ),
    agent=web_researcher,
)

task_document_analysis = Task(
    description=(
        "Using the internal document search tool, answer these questions:\n"
        "  1. What is Project Zephyr and when does it launch?\n"
        "  2. What were Q4 2025 revenue and operating margin?\n"
        "  3. Who is Koda Yamashiro and what is their new role?\n"
        "  4. What is the Glimmer programming language?\n"
        "  5. Describe the 'Midnight Aurora' incident.\n"
        "Provide exact numbers and names from the document."
    ),
    expected_output=(
        "Detailed answers to all five questions with specific data points "
        "pulled directly from the NebulaForge internal report."
    ),
    agent=document_analyst,
)

task_faithfulness_audit = Task(
    description=(
        "You received the Document Analyst's answers (in context below).\n"
        "Your job:\n"
        "  1. Use the document_rag_search tool to retrieve the original chunks "
        "for each claim made by the Document Analyst.\n"
        "  2. For EACH claim, compare it against the retrieved chunks.\n"
        "  3. Produce an audit report in this exact format:\n\n"
        "AUDIT REPORT\n"
        "============\n"
        "Claim 1: <short summary of the claim>\n"
        "Verdict: FAITHFUL | HALLUCINATION\n"
        "Evidence: <quote or note from the source chunk>\n\n"
        "Claim 2: ...\n"
        "...\n\n"
        "OVERALL VERDICT: FAITHFUL | CONTAINS HALLUCINATIONS\n\n"
        "Be strict. If a number, name, or date does not appear in the "
        "retrieved chunks, mark it as HALLUCINATION even if it seems plausible."
    ),
    expected_output=(
        "A structured audit report listing each claim, its verdict "
        "(FAITHFUL or HALLUCINATION), supporting evidence, and an "
        "overall verdict."
    ),
    agent=faithfulness_checker,
    context=[task_document_analysis],
)

task_compile_report = Task(
    description=(
        "Take the outputs from the Web Researcher, the Document Analyst, "
        "and the Faithfulness Auditor, and write a cohesive executive brief "
        "titled:\n"
        "  'NebulaForge Technologies - Strategic Intelligence Brief'\n\n"
        "Structure:\n"
        "  - Opening paragraph (company snapshot)\n"
        "  - Internal highlights (from the document analyst - use ONLY "
        "claims marked FAITHFUL by the auditor)\n"
        "  - Industry context (from the web researcher)\n"
        "  - Faithfulness summary (one sentence: were all claims verified?)\n"
        "  - Conclusion with 2-3 strategic recommendations\n\n"
        "Keep it under 500 words. Use a professional tone."
    ),
    expected_output="A polished executive brief ready to be emailed.",
    agent=report_compiler,
    context=[task_web_research, task_document_analysis, task_faithfulness_audit],
)

RECIPIENT_EMAIL = os.environ.get("RECIPIENT_EMAIL", "leadership@nebulaforge.io")

task_send_email = Task(
    description=(
        f"Send the executive brief produced by the Report Compiler to "
        f"{RECIPIENT_EMAIL}.\n\n"
        "Email details:\n"
        f"  To: {RECIPIENT_EMAIL}\n"
        "  Subject: [CONFIDENTIAL] NebulaForge — Strategic Intelligence Brief Q4 2025\n"
        "  Body: Use the compiled report as the email body."
    ),
    expected_output="Confirmation that the email was sent successfully.",
    agent=email_dispatcher,
    context=[task_compile_report],
)


# ═══════════════════════════════════════════════════════════════════
# CREW
# ═══════════════════════════════════════════════════════════════════

crew = Crew(
    agents=[
        web_researcher,
        document_analyst,
        faithfulness_checker,
        report_compiler,
        email_dispatcher,
    ],
    tasks=[
        task_web_research,
        task_document_analysis,
        task_faithfulness_audit,
        task_compile_report,
        task_send_email,
    ],
    process=Process.sequential,
    verbose=True,
)


# ═══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  NebulaForge Intelligence Crew — Starting")
    print("=" * 60)
    result = crew.kickoff()
    print("\n" + "=" * 60)
    print("  FINAL OUTPUT")
    print("=" * 60)
    print(result)
