"""
crew_logic.py
-------------
Defines the hierarchical CrewAI system with three agents:
  1. Manager      – orchestrates the overall workflow
  2. Researcher   – queries RAG (Supabase) + DuckDuckGo web search
  3. Legal Writer – drafts the consumer-justice email with Reply-To logic
"""

import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from langchain_openai import ChatOpenAI
from duckduckgo_search import DDGS
from pydantic import BaseModel, Field

from vector_store import LegalRAGTool

load_dotenv()

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def _get_llm(temperature: float = 0.2) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ.get("MODEL_NAME", "gpt-4o"),
        temperature=temperature,
        openai_api_key=os.environ["OPENAI_API_KEY"],
    )


# ---------------------------------------------------------------------------
# Custom Tools
# ---------------------------------------------------------------------------

class WebSearchInput(BaseModel):
    query: str = Field(..., description="Search query for consumer law or company complaints.")
    max_results: int = Field(default=5, description="Number of web results to return.")


class DuckDuckGoSearchTool(BaseTool):
    """Search the web for consumer protection news, complaint boards, and legal resources."""

    name: str = "web_search"
    description: str = (
        "Search the public web using DuckDuckGo for consumer protection laws, "
        "regulatory actions, company complaint history, and legal precedents."
    )
    args_schema: type[BaseModel] = WebSearchInput

    def _run(self, query: str, max_results: int = 5) -> str:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}")
        return "\n\n---\n\n".join(results) if results else "No web results found."


class SendEmailInput(BaseModel):
    to_address: str = Field(..., description="Recipient email (the company/regulator).")
    reply_to: str = Field(..., description="Consumer's email address for Reply-To header.")
    subject: str = Field(..., description="Email subject line.")
    body: str = Field(..., description="Full email body text.")


class SendEmailTool(BaseTool):
    """Send the drafted consumer-justice email via SMTP with a Reply-To header."""

    name: str = "send_email"
    description: str = (
        "Send a formatted consumer-justice complaint email to the target company or "
        "regulatory body. The Reply-To is set to the consumer's email so responses "
        "go directly to them."
    )
    args_schema: type[BaseModel] = SendEmailInput

    def _run(self, to_address: str, reply_to: str, subject: str, body: str) -> str:
        smtp_server = os.environ["SMTP_SERVER"]
        smtp_port = int(os.environ["SMTP_PORT"])
        smtp_user = os.environ["SMTP_USER"]
        smtp_pass = os.environ["SMTP_PASS"]

        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = smtp_user
        msg["To"] = to_address
        msg["Reply-To"] = reply_to

        msg.attach(MIMEText(body, "plain"))

        try:
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, to_address, msg.as_string())
            return f"Email successfully sent to {to_address}. Replies will go to {reply_to}."
        except Exception as e:
            return f"Failed to send email: {e}"


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

def build_crew(claim_data: dict) -> Crew:
    """
    Assemble the hierarchical crew for a given consumer claim.

    claim_data keys:
        consumer_name  – full name of the complainant
        consumer_email – Reply-To address
        company_name   – name of the offending company
        company_email  – where to send the complaint
        issue          – brief description of the problem
        desired_outcome – what the consumer wants (refund, repair, apology…)
    """

    llm = _get_llm()
    manager_llm = _get_llm(temperature=0.0)   # deterministic for orchestration

    # ── Tools ────────────────────────────────────────────────────────────────
    rag_tool = LegalRAGTool()
    web_tool = DuckDuckGoSearchTool()
    email_tool = SendEmailTool()

    # ── Agents ───────────────────────────────────────────────────────────────
    researcher = Agent(
        role="Consumer Rights Researcher",
        goal=(
            "Identify the most relevant consumer-protection statutes, regulations, "
            "and precedents that apply to the complaint. Use both the internal legal "
            "knowledge base and current web sources."
        ),
        backstory=(
            "You are a paralegal specialist with deep expertise in consumer law. "
            "You excel at finding the exact statute or regulation that empowers a "
            "consumer against unfair business practices."
        ),
        tools=[rag_tool, web_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    legal_writer = Agent(
        role="Consumer Justice Legal Writer",
        goal=(
            "Draft a firm, professional, and legally grounded complaint email "
            "that clearly states the violation, cites applicable law, and demands "
            "a specific remedy within a defined timeframe."
        ),
        backstory=(
            "You are a consumer-rights attorney who has successfully resolved "
            "hundreds of consumer disputes. Your letters are polished, intimidating "
            "to bad actors, and always compliant with professional standards."
        ),
        tools=[email_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    # ── Tasks ─────────────────────────────────────────────────────────────────
    research_task = Task(
        description=(
            f"Research the following consumer complaint thoroughly:\n\n"
            f"Consumer: {claim_data['consumer_name']}\n"
            f"Company:  {claim_data['company_name']}\n"
            f"Issue:    {claim_data['issue']}\n"
            f"Desired outcome: {claim_data['desired_outcome']}\n\n"
            "1. Query the RAG knowledge base for applicable consumer-protection laws.\n"
            "2. Perform a web search for any regulatory actions or complaint history "
            "   related to the company and the issue type.\n"
            "3. Compile a structured legal brief with: applicable laws, consumer rights, "
            "   recommended remedies, and relevant precedents."
        ),
        expected_output=(
            "A structured legal brief (markdown) containing:\n"
            "- Applicable statutes / regulations (name, section, jurisdiction)\n"
            "- Consumer rights in this situation\n"
            "- Recommended demands and deadlines\n"
            "- Supporting web sources"
        ),
        agent=researcher,
    )

    writing_task = Task(
        description=(
            f"Using the legal brief from the researcher, draft and send a consumer-"
            f"justice complaint email.\n\n"
            f"Send TO:     {claim_data['company_email']}\n"
            f"Reply-To:    {claim_data['consumer_email']}  ← MUST be set as Reply-To\n"
            f"Consumer:    {claim_data['consumer_name']}\n"
            f"Company:     {claim_data['company_name']}\n"
            f"Issue:       {claim_data['issue']}\n"
            f"Desired:     {claim_data['desired_outcome']}\n\n"
            "Requirements:\n"
            "- Professional, firm tone\n"
            "- Cite at least two specific laws from the research brief\n"
            "- State the violation clearly\n"
            "- Issue a clear demand with a 14-day deadline\n"
            "- Note that unresolved matters will be escalated to regulators / small claims\n"
            "- Sign as acting on behalf of the consumer\n"
            "After drafting, use the send_email tool to dispatch the email."
        ),
        expected_output=(
            "Confirmation that the email was sent, plus the full text of the email."
        ),
        agent=legal_writer,
        context=[research_task],
    )

    # ── Crew (Hierarchical) ───────────────────────────────────────────────────
    crew = Crew(
        agents=[researcher, legal_writer],
        tasks=[research_task, writing_task],
        process=Process.hierarchical,
        manager_llm=manager_llm,
        verbose=True,
    )

    return crew


# ---------------------------------------------------------------------------
# Entry point (for quick local testing)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample = {
        "consumer_name": "Jane Doe",
        "consumer_email": "jane.doe@example.com",
        "company_name": "Acme Corp",
        "company_email": "support@acme.com",
        "issue": "Charged twice for the same subscription and refused a refund for 3 months.",
        "desired_outcome": "Full refund of the duplicate charge ($49.99).",
    }
    crew = build_crew(sample)
    result = crew.kickoff()
    print("\n=== CREW RESULT ===\n", result)
