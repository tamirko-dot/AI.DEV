"""
app.py
------
Flask backend for the Consumer Justice AI Agent.
Exposes a single POST endpoint:  /submit-claim
"""

import os
import traceback

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

from crew_logic import build_crew

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

load_dotenv()

app = Flask(__name__)

# Allow any origin in development; lock this down in production via env var
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*")
CORS(app, resources={r"/*": {"origins": ALLOWED_ORIGINS}})


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "consumer-justice-backend"}), 200


# ---------------------------------------------------------------------------
# Main endpoint
# ---------------------------------------------------------------------------

@app.route("/submit-claim", methods=["POST"])
def submit_claim():
    """
    Accepts a JSON body with consumer claim details, kicks off the CrewAI
    hierarchical process, and returns the result.

    Expected JSON:
    {
        "consumer_name":    "Jane Doe",
        "consumer_email":   "jane.doe@example.com",
        "company_name":     "Acme Corp",
        "company_email":    "support@acme.com",
        "issue":            "Charged twice…",
        "desired_outcome":  "Full refund of $49.99"
    }
    """

    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Invalid or missing JSON body."}), 400

    # ── Validate required fields ──────────────────────────────────────────────
    required = [
        "consumer_name",
        "consumer_email",
        "company_name",
        "company_email",
        "issue",
        "desired_outcome",
    ]
    missing = [f for f in required if not data.get(f, "").strip()]
    if missing:
        return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 422

    # ── Sanitize (basic) ──────────────────────────────────────────────────────
    claim_data = {k: str(data[k]).strip() for k in required}

    # ── Run CrewAI ────────────────────────────────────────────────────────────
    try:
        crew = build_crew(claim_data)
        result = crew.kickoff()
        return jsonify({"status": "success", "result": str(result)}), 200
    except Exception:
        error_detail = traceback.format_exc()
        print(f"[app] CrewAI error:\n{error_detail}")
        return jsonify({"error": "Agent processing failed.", "detail": error_detail}), 500


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
