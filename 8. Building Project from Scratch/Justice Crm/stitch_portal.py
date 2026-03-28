"""
stitch_portal.py
----------------
Bridges the Consumer Justice backend with Google Stitch to:
  1. Initialize (or reuse) a Stitch project named "Consumer Justice Portal"
  2. Generate 3 landing-page variations (A / B / C)
  3. Download each as HTML + extract CSS into modular files
  4. Export to:
       frontend/templates/  ← HTML files (CSS link-referenced)
       frontend/static/css/ ← extracted stylesheets
       frontend/static/js/  ← shared progress-tracker + file-upload JS

Usage:
    python stitch_portal.py              # generate all 3
    python stitch_portal.py --export A   # export variation A after reviewing
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# ── Load env ─────────────────────────────────────────────────────────────────
load_dotenv(Path(__file__).parent / ".env")

STITCH_API_KEY   = os.environ["STITCH_API_KEY"]
STITCH_MCP_URL   = "https://stitch.googleapis.com/mcp"
EXISTING_PROJECT = os.environ.get("STITCH_PROJECT_ID", "")   # reuse if set

HEADERS = {
    "X-Goog-Api-Key": STITCH_API_KEY,
    "Content-Type":   "application/json",
}

BASE_DIR       = Path(__file__).parent
TEMPLATES_DIR  = BASE_DIR / "frontend" / "templates"
STATIC_CSS_DIR = BASE_DIR / "frontend" / "static" / "css"
STATIC_JS_DIR  = BASE_DIR / "frontend" / "static" / "js"

for d in (TEMPLATES_DIR, STATIC_CSS_DIR, STATIC_JS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── Shared UI requirements appended to every prompt ──────────────────────────
SHARED_REQUIREMENTS = """
Required UI components (must be present):
1. FILE UPLOAD ZONE — a drag-and-drop evidence upload area that accepts PDF,
   images, and documents. Show file name + size after selection.
2. PROGRESS TRACKER — a horizontal 4-step indicator showing:
   Step 1: Claim Submitted  |  Step 2: Research  |  Step 3: Drafting  |  Step 4: Sent
   The tracker reflects the CrewAI agent pipeline status.
3. FORM FIELDS — Consumer Name, Consumer Email (Reply-To), Company Name,
   Company Email, Issue textarea, Desired Outcome textarea.
4. SUBMIT BUTTON — labeled "Send Complaint via AI".
5. RESULT PANEL — hidden area below the form that shows the agent's output
   once the backend responds.

Technical constraints:
- Desktop-first responsive layout (max-width: 900px centered).
- All CSS must be embedded in a single <style> block — no external CDN links.
- Use CSS custom properties (--var) for colors/fonts so they can be extracted
  into a modular stylesheet.
- Semantic HTML5 elements (<main>, <section>, <form>, <article>).
- JavaScript for the progress tracker must be in a <script> block using
  a global object window.JusticeTracker = { step: (n) => ... }.
"""

# ── Variation definitions ──────────────────────────────────────────────────────
VARIATIONS = [
    {
        "id":    "A",
        "slug":  "variation_a_professional",
        "label": "Professional & Legal",
        "prompt": (
            "Design a landing page for 'Consumer Justice Portal' — a legal-tech AI app "
            "that helps consumers write and send formal complaint letters backed by law. "
            "Style: Professional & Legal. Trust-focused. Color palette: deep navy blue (#0D2B55) "
            "as primary, clean white (#FFFFFF) background, gold accent (#C9A84C) for CTAs. "
            "Typography: serif headings (Georgia), clean sans-serif body. "
            "Layout: hero banner with tagline 'Your Rights. Enforced by AI.', then the complaint "
            "form in a card. Feels like a law firm website — authoritative and credible."
            + SHARED_REQUIREMENTS
        ),
    },
    {
        "id":    "B",
        "slug":  "variation_b_minimalist",
        "label": "Modern & Minimalist",
        "prompt": (
            "Design a landing page for 'Consumer Justice Portal' — a legal-tech AI app "
            "that helps consumers write and send formal complaint letters backed by law. "
            "Style: Modern & Minimalist. High-contrast, action-oriented. Color palette: "
            "pure black (#0A0A0A) and white (#FFFFFF) base, electric blue (#0066FF) as the "
            "single accent. Typography: Inter or Helvetica Neue — tight tracking, bold weight. "
            "Layout: full-width header with a single bold headline 'Fight Back. In Seconds.', "
            "the form directly below with minimal decoration. Feels like a modern SaaS product."
            + SHARED_REQUIREMENTS
        ),
    },
    {
        "id":    "C",
        "slug":  "variation_c_empowering",
        "label": "User-Friendly & Empowering",
        "prompt": (
            "Design a landing page for 'Consumer Justice Portal' — a legal-tech AI app "
            "that helps consumers write and send formal complaint letters backed by law. "
            "Style: User-Friendly & Empowering. Warm, approachable, wizard-style. Color palette: "
            "warm coral (#E8553A) primary, soft cream (#FFF8F0) background, teal (#0B9E8E) for "
            "success states. Typography: Poppins or Nunito — rounded, friendly. "
            "Layout: step-by-step wizard with visible progress steps at the top, each form "
            "section revealed one at a time. Encouraging microcopy ('You got this!', "
            "'Almost there…'). Feels like a consumer-rights app, not a law firm."
            + SHARED_REQUIREMENTS
        ),
    },
]


# ── MCP helpers ──────────────────────────────────────────────────────────────

def mcp(method: str, params: dict, req_id: int = 1, timeout: int = 30) -> dict:
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
    r = requests.post(STITCH_MCP_URL, json=payload, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def tool_call(name: str, arguments: dict, req_id: int = 1, timeout: int = 240) -> dict:
    return mcp("tools/call", {"name": name, "arguments": arguments}, req_id, timeout)


# ── Project ───────────────────────────────────────────────────────────────────

def ensure_project() -> str:
    """Return an existing project ID or create a new one."""
    if EXISTING_PROJECT:
        print(f"  Reusing project ID: {EXISTING_PROJECT}")
        return EXISTING_PROJECT

    print("  Creating new Stitch project 'Consumer Justice Portal'...")
    result = tool_call("create_project", {"title": "Consumer Justice Portal"}, req_id=0)
    text = result.get("result", {}).get("content", [{}])[0].get("text", "")
    try:
        data = json.loads(text)
        name_field = data.get("name", "")   # "projects/1234567890"
        pid = name_field.split("/")[-1]
        if pid:
            print(f"  Created project ID: {pid}")
            # Persist to .env so next run reuses it
            _update_env("STITCH_PROJECT_ID", pid)
            return pid
    except Exception:
        pass
    match = re.search(r'projects/(\d+)', text)
    if match:
        return match.group(1)
    raise RuntimeError(f"Could not create project. Response: {text[:300]}")


def _update_env(key: str, value: str):
    env_path = BASE_DIR / ".env"
    content = env_path.read_text(encoding="utf-8")
    if f"{key}=" in content:
        content = re.sub(rf'^{key}=.*$', f'{key}={value}', content, flags=re.MULTILINE)
    else:
        content += f'\n{key}={value}\n'
    env_path.write_text(content, encoding="utf-8")


# ── Screen generation ─────────────────────────────────────────────────────────

def generate_screen(project_id: str, variation: dict, req_id: int) -> dict:
    """Call Stitch to generate a screen and return raw outputComponents."""
    print(f"\n  [{variation['id']}] Generating '{variation['label']}'  (this takes ~60-120s)...")
    result = tool_call(
        "generate_screen_from_text",
        {
            "projectId":  project_id,
            "prompt":     variation["prompt"],
            "deviceType": "DESKTOP",
            "modelId":    "GEMINI_3_1_PRO",
        },
        req_id=req_id,
        timeout=300,
    )
    text = result.get("result", {}).get("content", [{}])[0].get("text", "")
    is_error = result.get("result", {}).get("isError", False)
    if is_error:
        raise RuntimeError(f"Stitch error for variation {variation['id']}: {text}")
    return json.loads(text)


def download_html(parsed: dict) -> str:
    """Pull the htmlCode downloadUrl from outputComponents and fetch the HTML."""
    for comp in parsed.get("outputComponents", []):
        if "design" in comp:
            for scr in comp["design"].get("screens", []):
                url = scr.get("htmlCode", {}).get("downloadUrl", "")
                if url:
                    r = requests.get(url, timeout=60)
                    r.raise_for_status()
                    return r.text
    raise RuntimeError("No htmlCode.downloadUrl found in Stitch response.")


def get_screenshot_url(parsed: dict) -> str:
    for comp in parsed.get("outputComponents", []):
        if "design" in comp:
            for scr in comp["design"].get("screens", []):
                return scr.get("screenshot", {}).get("downloadUrl", "")
    return ""


def get_stitch_screen_url(parsed: dict, project_id: str) -> str:
    """Return the Stitch web UI URL for the generated screen."""
    for comp in parsed.get("outputComponents", []):
        if "design" in comp:
            for scr in comp["design"].get("screens", []):
                name = scr.get("name", "")   # "projects/PID/screens/SID"
                if name:
                    parts = name.split("/")
                    if len(parts) >= 4:
                        pid, sid = parts[1], parts[3]
                        return f"https://stitch.withgoogle.com/projects/{pid}/screens/{sid}"
    return ""


# ── CSS / JS extraction ───────────────────────────────────────────────────────

def extract_css(html: str) -> tuple[str, str]:
    """
    Pull <style>…</style> into a separate CSS file.
    Returns (html_without_inline_style, css_content).
    """
    css_blocks = re.findall(r'<style[^>]*>(.*?)</style>', html, re.DOTALL | re.IGNORECASE)
    css = "\n\n".join(css_blocks)

    # Strip inline style tags from HTML
    html_clean = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
    return html_clean, css


def inject_css_link(html: str, css_filename: str) -> str:
    """Insert a <link rel='stylesheet'> in the <head>."""
    link = f'  <link rel="stylesheet" href="../static/css/{css_filename}">\n'
    if '</head>' in html:
        return html.replace('</head>', link + '</head>', 1)
    return link + html


def inject_shared_js(html: str) -> str:
    """Insert the shared progress-tracker script reference before </body>."""
    tag = '  <script src="../static/js/justice_tracker.js"></script>\n'
    if '</body>' in html:
        return html.replace('</body>', tag + '</body>', 1)
    return html + tag


# ── Export ────────────────────────────────────────────────────────────────────

def export_variation(html_raw: str, variation: dict):
    """Split HTML/CSS, write to templates/ and static/css/, return file paths."""
    slug = variation["slug"]

    html_clean, css = extract_css(html_raw)
    css_file = f"{slug}.css"
    html_file = f"{slug}.html"

    # Write CSS
    css_path = STATIC_CSS_DIR / css_file
    css_path.write_text(css, encoding="utf-8")

    # Patch HTML: link external CSS + shared JS
    html_final = inject_css_link(html_clean, css_file)
    html_final = inject_shared_js(html_final)

    # Write HTML
    html_path = TEMPLATES_DIR / html_file
    html_path.write_text(html_final, encoding="utf-8")

    return html_path, css_path


# ── Shared JS ─────────────────────────────────────────────────────────────────

SHARED_JS = """\
/**
 * justice_tracker.js
 * Shared module for the Consumer Justice Portal.
 *
 * Usage:
 *   window.JusticeTracker.step(2);   // highlight step 2
 *   window.JusticeTracker.reset();
 *   window.JusticeTracker.complete(); // mark all done
 *
 * Expects the page to have elements with  data-step="1..4"
 * and a class of  .progress-step  on each indicator node.
 */
(function () {
  "use strict";

  const STEPS = ["Claim Submitted", "Research", "Drafting", "Sent"];

  function getStepEls() {
    return Array.from(document.querySelectorAll("[data-step]"));
  }

  function setStep(n) {
    getStepEls().forEach((el) => {
      const s = parseInt(el.dataset.step, 10);
      el.classList.remove("active", "done", "pending");
      if (s < n)       el.classList.add("done");
      else if (s === n) el.classList.add("active");
      else              el.classList.add("pending");
    });
    // Dispatch event so individual pages can hook in
    document.dispatchEvent(new CustomEvent("tracker:step", { detail: { step: n } }));
  }

  function reset()    { setStep(1); }
  function complete() { setStep(STEPS.length + 1); }

  // Expose globally
  window.JusticeTracker = { step: setStep, reset, complete, STEPS };

  // Auto-initialise on DOM ready
  document.addEventListener("DOMContentLoaded", reset);
})();
"""

def write_shared_js():
    path = STATIC_JS_DIR / "justice_tracker.js"
    path.write_text(SHARED_JS, encoding="utf-8")
    print(f"  Shared JS written → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def generate_all():
    print("\n=== Consumer Justice Portal — Stitch UI Generator ===\n")

    # Write shared JS first (always)
    write_shared_js()

    project_id = ensure_project()
    print(f"  Project: https://stitch.withgoogle.com/projects/{project_id}\n")

    results = []
    for i, var in enumerate(VARIATIONS, start=1):
        try:
            parsed   = generate_screen(project_id, var, req_id=i)
            html_raw = download_html(parsed)
            html_path, css_path = export_variation(html_raw, var)

            stitch_url     = get_stitch_screen_url(parsed, project_id)
            screenshot_url = get_screenshot_url(parsed)

            results.append({
                "variation":    var["id"],
                "label":        var["label"],
                "html":         str(html_path),
                "css":          str(css_path),
                "stitch_url":   stitch_url,
                "screenshot":   screenshot_url,
            })
            print(f"  [{var['id']}] Exported:")
            print(f"       HTML → {html_path}")
            print(f"       CSS  → {css_path}")
            if stitch_url:
                print(f"       Preview → {stitch_url}")

        except Exception as e:
            import traceback
            print(f"  [{var['id']}] FAILED: {e}")
            traceback.print_exc()

        if i < len(VARIATIONS):
            print("  Waiting 5s before next generation...")
            time.sleep(5)

    # Summary
    print("\n=== SUMMARY ===")
    for r in results:
        print(f"\n  Variation {r['variation']} — {r['label']}")
        print(f"    HTML     : {r['html']}")
        print(f"    CSS      : {r['css']}")
        if r.get("stitch_url"):
            print(f"    Stitch   : {r['stitch_url']}")
        if r.get("screenshot"):
            print(f"    Screenshot: {r['screenshot']}")

    print("\n  Shared JS : frontend/static/js/justice_tracker.js")
    print("\nSelect a variation and run:  python stitch_portal.py --export A|B|C")
    return results


def promote_variation(var_id: str):
    """Copy the chosen variation to frontend/index.html + frontend/static/css/main.css."""
    var = next((v for v in VARIATIONS if v["id"].upper() == var_id.upper()), None)
    if not var:
        print(f"Unknown variation '{var_id}'. Choose A, B, or C.")
        return

    src_html = TEMPLATES_DIR / f"{var['slug']}.html"
    src_css  = STATIC_CSS_DIR / f"{var['slug']}.css"

    if not src_html.exists():
        print(f"Variation {var_id} not yet generated. Run without --export first.")
        return

    # Read, fix CSS reference to point to main.css
    html = src_html.read_text(encoding="utf-8")
    html = html.replace(f"../static/css/{var['slug']}.css", "../static/css/main.css")
    (BASE_DIR / "frontend" / "index.html").write_text(html, encoding="utf-8")

    css  = src_css.read_text(encoding="utf-8")
    (STATIC_CSS_DIR / "main.css").write_text(css, encoding="utf-8")

    print(f"\nVariation {var_id} ({var['label']}) promoted to:")
    print(f"  frontend/index.html")
    print(f"  frontend/static/css/main.css")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stitch UI generator for Consumer Justice Portal")
    parser.add_argument("--export", metavar="A|B|C",
                        help="Promote a variation to frontend/index.html after reviewing")
    args = parser.parse_args()

    if args.export:
        promote_variation(args.export)
    else:
        generate_all()
