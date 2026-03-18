"""
Hebrew Legal Dataset Collector
==============================
Collects two types of datasets for embedding benchmarks:
1. Israeli Supreme Court landmark case summaries (via Hebrew Wikipedia)
2. 100 Hebrew Wikipedia articles on legal topics

Outputs:
  - data/wikipedia_legal.json   — Wikipedia legal articles
  - data/supreme_court.json     — Supreme Court case documents
  - data/qa_pairs.json          — Auto-generated query-document pairs for retrieval evaluation
"""

import json
import os
import re
import time
import random
import requests
from pathlib import Path

# ──────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────
DATA_DIR = Path("data")
WIKI_FILE = DATA_DIR / "wikipedia_legal.json"
COURT_FILE = DATA_DIR / "supreme_court.json"
QA_FILE = DATA_DIR / "qa_pairs.json"

WIKI_API = "https://he.wikipedia.org/w/api.php"

# Wikipedia API requires a proper User-Agent header
HEADERS = {
    "User-Agent": "HebrewLegalBenchmark/1.0 (Educational project; contact@example.com)"
}

def _wiki_request(params: dict, max_retries: int = 3) -> dict | None:
    """
    Make a request to Wikipedia API with proper headers and retry logic.

    Args:
        params: Query parameters for the API.
        max_retries: Number of retry attempts on failure.

    Returns:
        Parsed JSON response or None on failure.
    """
    for attempt in range(max_retries):
        try:
            resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15)
            resp.raise_for_status()  # Raise exception for HTTP errors

            # Check if response has content
            if not resp.text or not resp.text.strip():
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return None

            return resp.json()
        except requests.exceptions.HTTPError as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return None
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return None
        except json.JSONDecodeError as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return None
    return None

# Legal topics to search in Hebrew Wikipedia (Hebrew keywords for API queries)
LEGAL_TOPICS = [
    "חוקה", "בית משפט עליון", "חוק יסוד", "משפט פלילי",
    "משפט אזרחי", "דיני חוזים", "דיני נזיקין", "דיני עבודה",
    "חוק העונשין", "בג\"ץ", "זכויות אדם", "חופש הביטוי",
    "הליך הוגן", "דיני ראיות", "סדר דין פלילי", "סדר דין אזרחי",
    "דיני משפחה", "דיני ירושה", "דיני קניין", "דיני מקרקעין",
    "משפט מנהלי", "משפט חוקתי", "משפט בינלאומי", "דיני חברות",
    "דיני מסים", "משפט עברי", "בית דין רבני", "פרקליטות",
    "סנגוריה ציבורית", "לשכת עורכי הדין", "עורך דין",
    "שופט", "חוק יסוד כבוד האדם וחירותו", "חוק יסוד חופש העיסוק",
    "עתירה", "ערעור", "צו ביניים", "צו מניעה", "פשיטת רגל",
    "הוצאה לפועל", "בוררות", "גישור", "תביעה ייצוגית",
    "דיני הגנת הפרטיות", "חוק הגנת הצרכן", "דיני תחרות",
    "קניין רוחני", "זכויות יוצרים", "פטנט", "סימן מסחרי",
    "דיני אינטרנט", "הגנת מידע", "חוק חופש המידע",
    "רשות מנהלית", "רשות שופטת", "רשות מחוקקת", "כנסת",
    "חקיקה", "פסיקה", "תקדים משפטי", "עקרון החוקיות",
    "עקרון המידתיות", "שוויון בפני החוק", "אפליה",
    "דיני צבא", "בית דין צבאי", "משפט משמעתי",
    "דיני תכנון ובנייה", "דיני סביבה", "רישוי עסקים",
    "דיני ביטוח", "דיני בנקאות", "ניירות ערך",
    "הלבנת הון", "עבירות מס", "עבירות צווארון לבן",
    "סחר בסמים", "עבירות אלימות", "עבירות מין",
    "מעצר", "שחרור בערובה", "מאסר", "עבודות שירות",
    "מבחן", "חנינה", "התיישנות", "דיני הסגרה",
    "אמנת ג׳נבה", "בית הדין הבינלאומי", "משפט הומניטרי",
    "זכויות פליטים", "אזרחות", "הגירה", "מעמד אישי",
    "נישואין וגירושין", "אפוטרופסות", "אימוץ ילדים",
    "דיני חינוך", "דיני בריאות", "רשלנות רפואית",
    "הסכמה מדעת", "צוואה", "נאמנות", "שליחות",
    "עשיית עושר ולא במשפט", "דיני תרומות", "עמותה",
]


def fetch_wikipedia_articles(max_articles: int = 100) -> list[dict]:
    """
    Fetch Hebrew Wikipedia articles on legal topics.

    Uses the Wikipedia Search API to find articles matching each legal
    topic keyword, then retrieves full plain-text content via the
    extracts API.

    Args:
        max_articles: Maximum number of unique articles to collect.

    Returns:
        List of dicts with keys: id, title, text, url, source.
    """
    articles = {}
    print(f"🔍 Searching for up to {max_articles} Hebrew Wikipedia legal articles...")

    for topic in LEGAL_TOPICS:
        if len(articles) >= max_articles:
            break

        params = {
            "action": "query",
            "list": "search",
            "srsearch": topic,
            "srlimit": 5,
            "format": "json",
        }

        data = _wiki_request(params)
        if data is None:
            print(f"  ⚠ Error searching '{topic}': API request failed")
            continue

        results = data.get("query", {}).get("search", [])

        for item in results:
            if len(articles) >= max_articles:
                break
            page_id = item["pageid"]
            if page_id in articles:
                continue

            content = _get_page_content(page_id)
            if content and len(content["text"]) > 500:
                articles[page_id] = content
                print(f"  ✅ [{len(articles):3d}/{max_articles}] {content['title']}")

        time.sleep(0.3)  # Rate-limit courtesy

    result = list(articles.values())
    print(f"\n📚 Collected {len(result)} Wikipedia articles")
    return result


def _get_page_content(page_id: int) -> dict | None:
    """
    Fetch full plain-text content of a Wikipedia page by its ID.

    Args:
        page_id: Wikipedia numeric page ID.

    Returns:
        Dict with keys (id, title, text, url, source) or None on failure.
    """
    params = {
        "action": "query",
        "pageids": page_id,
        "prop": "extracts|info",
        "explaintext": True,
        "exsectionformat": "plain",
        "inprop": "url",
        "format": "json",
    }

    data = _wiki_request(params)
    if data is None:
        return None

    try:
        pages = data["query"]["pages"]
        page = pages[str(page_id)]
        text = page.get("extract", "")
        # Basic cleanup: collapse triple+ newlines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return {
            "id": f"wiki_{page_id}",
            "title": page["title"],
            "text": text,
            "url": page.get("fullurl", ""),
            "source": "wikipedia",
        }
    except (KeyError, TypeError):
        return None


def fetch_supreme_court_docs(max_docs: int = 50) -> list[dict]:
    """
    Fetch Israeli Supreme Court landmark case documents.

    Uses Hebrew Wikipedia as a publicly accessible source for case
    summaries (avoids complex scraping of paid legal databases like Nevo).

    Args:
        max_docs: Maximum number of case documents to collect.

    Returns:
        List of dicts with keys: id, title, text, url, source.
    """
    print("⚖️  Collecting Supreme Court documents...")

    # Famous Israeli landmark cases (Hebrew names for Wikipedia search)
    landmark_cases = [
        "פרשת קול העם", "בג\"ץ ירדור", "בג\"ץ ברגמן",
        "בג\"ץ אלון מורה", "פרשת כך", "בג\"ץ מזרחי",
        "בג\"ץ בנק המזרחי", "פרשת קטלן", "בג\"ץ קעדאן",
        "בג\"ץ חוק טל", "בג\"ץ גדרת ההפרדה", "פרשת דרעי",
        "פרשת אריה דרעי", "פרשת אולמרט", "בג\"ץ שארית ישראל",
        "פרשת ויסותיק", "עניין קסטנר", "פרשת גרינוולד",
        "בג\"ץ לאור", "בג\"ץ רסלר", "בג\"ץ שליט",
        "בג\"ץ מיטראל", "בג\"ץ קנאדי", "בג\"ץ עדאלה",
        "בג\"ץ איגוד הבנקים", "פרשת חברון", "בג\"ץ עמותת מחסום",
        "בג\"ץ זכות הנשים", "עניין אייזנברג", "בג\"ץ פלונית",
        "בג\"ץ תנועת נשים", "פרשת אמיר", "משפט אייכמן",
        "פרשת דמיאניוק", "בג\"ץ המרכז האקדמי", "בג\"ץ קוטלי",
        "בג\"ץ התנועה לאיכות השלטון", "פרשת הולילנד",
        "בג\"ץ חיים רמון", "בג\"ץ משמרת הנגב",
        "בג\"ץ נוער כהלכה", "עניין שירות לאומי",
        "בג\"ץ ועדת אור", "ועדת וינוגרד", "ועדת אגרנט",
        "ועדת כהן", "בג\"ץ שדולת הנשים", "פרשת בר און",
        "בג\"ץ פורום הערים", "בג\"ץ זכויות האזרח",
    ]

    docs = {}

    for case_name in landmark_cases:
        if len(docs) >= max_docs:
            break

        params = {
            "action": "query",
            "list": "search",
            "srsearch": case_name,
            "srlimit": 2,
            "format": "json",
        }

        data = _wiki_request(params)
        if data is None:
            continue

        results = data.get("query", {}).get("search", [])

        for item in results:
            page_id = item["pageid"]
            if page_id in docs:
                continue
            content = _get_page_content(page_id)
            if content and len(content["text"]) > 300:
                content["source"] = "supreme_court"
                content["id"] = f"court_{page_id}"
                docs[page_id] = content
                print(f"  ⚖️  [{len(docs):3d}/{max_docs}] {content['title']}")
                break

        time.sleep(0.3)

    result = list(docs.values())
    print(f"\n📜 Collected {len(result)} Supreme Court documents")
    return result


def generate_qa_pairs(wiki_docs: list[dict], court_docs: list[dict]) -> list[dict]:
    """
    Generate query-document pairs (ground truth) for retrieval evaluation.

    For each document, creates 2-3 natural Hebrew questions whose answer
    should be found in that document. Each QA pair maps a query string
    to the relevant document ID(s).

    Args:
        wiki_docs:  List of Wikipedia legal article dicts.
        court_docs: List of Supreme Court document dicts.

    Returns:
        Shuffled list of dicts with keys: query, relevant_doc_ids, source.
    """
    print("\n📝 Generating QA pairs...")
    qa_pairs = []

    all_docs = wiki_docs + court_docs

    for doc in all_docs:
        title = doc["title"]
        source = doc["source"]

        questions = []

        # Question type 1: definitional ("What is X?")
        questions.append(f"מהו {title}?")

        # Question type 2: domain-specific follow-ups
        if source == "supreme_court":
            questions.append(f"מה נפסק בעניין {title}?")          # "What was ruled in X?"
            questions.append(f"מה המשמעות המשפטית של {title}?")    # "What is the legal significance of X?"
        else:
            questions.append(f"הסבר את המושג {title} במשפט הישראלי")  # "Explain X in Israeli law"
            questions.append(f"מה הרלוונטיות של {title} לשיטת המשפט?")  # "What is X's relevance to the legal system?"

        for q in questions:
            qa_pairs.append({
                "query": q,
                "relevant_doc_ids": [doc["id"]],
                "source": source,
            })

    random.shuffle(qa_pairs)
    print(f"✅ Generated {len(qa_pairs)} QA pairs")
    return qa_pairs


def main():
    """
    Main entry point: collect all datasets and save to disk as JSON.
    Skips datasets that already exist (delete the JSON files to force re-collection).
    """
    DATA_DIR.mkdir(exist_ok=True)

    # 1) Wikipedia legal articles
    if WIKI_FILE.exists():
        print(f"📂 {WIKI_FILE} already exists — skipping")
        wiki_docs = json.loads(WIKI_FILE.read_text("utf-8"))
    else:
        wiki_docs = fetch_wikipedia_articles(max_articles=100)
        WIKI_FILE.write_text(json.dumps(wiki_docs, ensure_ascii=False, indent=2), "utf-8")

    # 2) Supreme Court documents
    if COURT_FILE.exists():
        print(f"📂 {COURT_FILE} already exists — skipping")
        court_docs = json.loads(COURT_FILE.read_text("utf-8"))
    else:
        court_docs = fetch_supreme_court_docs(max_docs=50)
        COURT_FILE.write_text(json.dumps(court_docs, ensure_ascii=False, indent=2), "utf-8")

    # 3) QA pairs (always regenerated)
    qa_pairs = generate_qa_pairs(wiki_docs, court_docs)
    QA_FILE.write_text(json.dumps(qa_pairs, ensure_ascii=False, indent=2), "utf-8")

    # Summary
    print("\n" + "=" * 50)
    print(f"📊 Summary:")
    print(f"   Wikipedia:        {len(wiki_docs)} documents")
    print(f"   Supreme Court:    {len(court_docs)} documents")
    print(f"   QA pairs:         {len(qa_pairs)} queries")
    print(f"   Saved to:         {DATA_DIR.absolute()}")
    print("=" * 50)


if __name__ == "__main__":
    main()
