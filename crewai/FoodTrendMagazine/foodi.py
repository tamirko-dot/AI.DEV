"""
The Viral Kitchen — Automated Monthly Culinary Intelligence Pipeline
====================================================================
4-agent CrewAI system:
  Phase 1 (parallel): Food Scout + Instagram Scout
  Phase 2 (sequential): Recipe Engineer
  Phase 3 (sequential): Cookbook Editor
"""

import os
import json
import asyncio
import base64
import datetime
import requests
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, Type

from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from crewai_tools import (
    SerperDevTool,
    ScrapeWebsiteTool,
    FileWriterTool,
    FileReadTool,
    DirectoryReadTool,
)

from pydantic import BaseModel, Field
from openai import OpenAI
from apify_client import ApifyClient

# ─────────────────────────────────────────────
# 1. ENVIRONMENT CONFIGURATION
# ─────────────────────────────────────────────
load_dotenv()

OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL           = os.getenv("LLM_MODEL", "gpt-4o")
LLM_VISION_MODEL    = os.getenv("LLM_VISION_MODEL", "gpt-4o")
LLM_TEMPERATURE     = float(os.getenv("LLM_TEMPERATURE", "0.7"))
MANAGER_TEMPERATURE = float(os.getenv("LLM_MANAGER_TEMPERATURE", "0.0"))
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
SERPER_API_KEY      = os.getenv("SERPER_API_KEY", "")
APIFY_API_KEY       = os.getenv("APIFY_API_KEY", "")

# Current month/year for cookbook title
NOW           = datetime.datetime.now()
MONTH_YEAR    = NOW.strftime("%B_%Y")          # e.g. "March_2026"
MONTH_DISPLAY = NOW.strftime("%B %Y")          # e.g. "March 2026"

# Output paths
OUT_DIR          = "output"
RECIPES_DIR      = os.path.join(OUT_DIR, "recipes")
WEB_JSON         = os.path.join(OUT_DIR, "web_dishes.json")
IG_JSON          = os.path.join(OUT_DIR, "ig_dishes.json")
FINAL_JSON       = os.path.join(OUT_DIR, "trending_dishes_final.json")
COOKBOOK_FILE    = os.path.join(OUT_DIR, f"cookbook_{MONTH_YEAR}.md")

os.environ["OPENAI_API_KEY"]  = OPENAI_API_KEY
os.environ["SERPER_API_KEY"]  = SERPER_API_KEY


# ─────────────────────────────────────────────
# 2. CUSTOM TOOL — Instagram Reels Scraper
# ─────────────────────────────────────────────
class InstagramReelsInput(BaseModel):
    hashtags: list = Field(
        default=["foodtrend", "viralrecipe", "foodtok", "reelsfood",
                 "mukbang", "foodie", "cheflife", "streetfood", "newrecipe"],
        description="List of hashtags to search (without #)"
    )
    max_items: int = Field(default=10, description="Maximum reels to fetch per hashtag")


class InstagramReelsTool(BaseTool):
    name: str = "InstagramReelsTool"
    description: str = (
        "Scrapes recent Instagram Reels by food hashtag using Apify. "
        "Returns a JSON list of reels with: caption, url, thumbnail_url, likes, views."
    )
    args_schema: Type[BaseModel] = InstagramReelsInput

    def _run(self, hashtags: list = None, max_items: int = 10) -> str:
        if not APIFY_API_KEY:
            return json.dumps({"error": "APIFY_API_KEY not set"})
        if hashtags is None:
            hashtags = ["foodtrend", "viralrecipe", "foodtok", "reelsfood",
                        "mukbang", "foodie", "cheflife", "streetfood", "newrecipe"]

        client = ApifyClient(APIFY_API_KEY)
        results = []

        for tag in hashtags[:5]:  # limit to 5 hashtags to control cost
            try:
                run = client.actor("apify/instagram-hashtag-scraper").call(
                    run_input={
                        "hashtags": [tag],
                        "resultsLimit": max_items,
                        "addParentData": False,
                    }
                )
                dataset_id = run.get("defaultDatasetId")
                if not dataset_id:
                    continue

                for item in client.dataset(dataset_id).iterate_items():
                    results.append({
                        "caption":       item.get("caption", ""),
                        "url":           item.get("url", ""),
                        "thumbnail_url": item.get("displayUrl", ""),
                        "likes":         item.get("likesCount", 0),
                        "views":         item.get("videoViewCount", 0),
                        "hashtag":       tag,
                    })
            except Exception as e:
                results.append({"error": f"Hashtag #{tag} failed: {str(e)}"})

        return json.dumps(results[:50], ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# 3. CUSTOM TOOL — Vision Analysis (GPT-4o)
# ─────────────────────────────────────────────
class VisionAnalysisInput(BaseModel):
    thumbnail_url: str = Field(description="Public URL of the food image/thumbnail to analyze")


class VisionAnalysisTool(BaseTool):
    name: str = "VisionAnalysisTool"
    description: str = (
        "Analyzes a food image URL using GPT-4o vision. "
        "Returns JSON with: dish_name, visible_ingredients (list), "
        "cooking_technique, visual_appeal_score (1-10), trend_potential (1-10)."
    )
    args_schema: Type[BaseModel] = VisionAnalysisInput

    def _run(self, thumbnail_url: str) -> str:
        if not OPENAI_API_KEY:
            return json.dumps({"error": "OPENAI_API_KEY not set"})
        if not thumbnail_url or thumbnail_url.startswith("http") is False:
            return json.dumps({"error": "Invalid or missing thumbnail_url"})

        try:
            # Download and base64-encode the image
            response = requests.get(thumbnail_url, timeout=10)
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "image/jpeg")
            b64_image = base64.b64encode(response.content).decode("utf-8")
            data_uri = f"data:{content_type};base64,{b64_image}"
        except Exception as e:
            return json.dumps({"error": f"Image download failed: {str(e)}"})

        prompt = (
            "You are a culinary expert and food trend analyst. "
            "Analyze this food image carefully and return ONLY valid JSON (no markdown) with:\n"
            "- dish_name: string\n"
            "- visible_ingredients: list of strings\n"
            "- cooking_technique: string\n"
            "- visual_appeal_score: integer 1-10\n"
            "- trend_potential: integer 1-10\n"
            "Base your scores on food aesthetics, presentation, and current food trend patterns."
        )

        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            completion = client.chat.completions.create(
                model=LLM_VISION_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_uri}},
                        ],
                    }
                ],
                max_tokens=500,
            )
            raw = completion.choices[0].message.content.strip()
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
        except Exception as e:
            return json.dumps({"error": f"Vision analysis failed: {str(e)}"})


# ─────────────────────────────────────────────
# 4. LLM INSTANCES
# ─────────────────────────────────────────────
main_llm = LLM(
    model=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
    api_key=OPENAI_API_KEY,
)

vision_llm = LLM(
    model=LLM_VISION_MODEL,
    temperature=0.5,
    api_key=OPENAI_API_KEY,
)

manager_llm = LLM(
    model=LLM_MODEL,
    temperature=MANAGER_TEMPERATURE,
    api_key=OPENAI_API_KEY,
)


# ─────────────────────────────────────────────
# 5. TOOL INSTANCES
# ─────────────────────────────────────────────
serper_tool  = SerperDevTool()
scrape_tool  = ScrapeWebsiteTool()
file_writer  = FileWriterTool()
file_reader  = FileReadTool()
dir_reader   = DirectoryReadTool()
ig_tool      = InstagramReelsTool()
vision_tool  = VisionAnalysisTool()


# ─────────────────────────────────────────────
# 6. AGENTS
# ─────────────────────────────────────────────
food_scout = Agent(
    role="Viral Food Scout",
    goal=(
        f"Search the web and identify the 10 most trending and talked-about dishes of {MONTH_DISPLAY}. "
        "Focus on food blogs, culinary news sites, and major food publications "
        "(Eater, Food52, Bon Appétit, NYT Cooking, Serious Eats). "
        "For each dish collect: name, country of origin, 3-5 key ingredients, "
        "reason for trending, and 2 verified source URLs. "
        f"Save the result as a JSON array to {WEB_JSON}."
    ),
    backstory=(
        "A seasoned food journalist with 15 years of experience tracking global culinary trends "
        "for Michelin-starred restaurants and leading food publications. Expert at spotting "
        "emerging food culture patterns across written media before they hit mainstream menus. "
        "Methodical, source-focused, and deeply knowledgeable about global cuisine history."
    ),
    tools=[serper_tool, scrape_tool, file_writer],
    llm=main_llm,
    memory=True,
    max_iter=8,
    verbose=True,
)

instagram_scout = Agent(
    role="Instagram Culinary Intelligence Agent",
    goal=(
        "Scan viral Instagram Reels and food videos using high-signal food hashtags "
        "(#foodtrend, #viralrecipe, #foodtok, #reelsfood, #mukbang, #foodie, "
        "#cheflife, #streetfood, #newrecipe). "
        "For each reel: analyze the thumbnail using VisionAnalysisTool, extract dish name and "
        "visible ingredients, read and interpret captions (translating non-English text where needed), "
        "and score engagement using likes and view counts. "
        "Identify the top 10 trending dishes based on combined visual appeal and engagement metrics. "
        f"Save the result as a JSON array to {IG_JSON}."
    ),
    backstory=(
        "A social media food intelligence specialist who has spent years monitoring Instagram and TikTok "
        "for emerging food trends before they reach mainstream media. Combines visual AI analysis with "
        "engagement data to predict which dishes will go viral. Fluent in reading food aesthetics, "
        "plating styles, and cross-cultural food fusion from a single video frame. Works fast, parallel "
        "to other scouts, and is trained to distinguish genuine viral trends from sponsored content."
    ),
    tools=[ig_tool, vision_tool, file_writer],
    llm=vision_llm,
    memory=True,
    max_iter=10,
    verbose=True,
)

recipe_engineer = Agent(
    role="Culinary Recipe Engineer",
    goal=(
        f"Read both {WEB_JSON} and {IG_JSON}. "
        "Merge and deduplicate the two lists: dishes appearing in both sources receive "
        "a cross_platform: true flag and a ranking bonus. "
        "Score each dish on a combined trend index (web editorial coverage + Instagram engagement). "
        f"Select the final top 10 ranked dishes and save as {FINAL_JSON}. "
        "Then, for each of the 10 dishes, research and reconstruct a complete, accurate, "
        "home-cook-friendly recipe with: dish title, 2-3 sentence description, servings, "
        "prep time, cook time, full ingredient list with gram/ml measurements, "
        "numbered step-by-step method, one chef tip, and substitution options. "
        "For Instagram-sourced dishes add a note: "
        "'First spotted on Instagram — recipe reconstructed from visual analysis.' "
        f"Save each recipe as output/recipes/dish_01.md through dish_10.md."
    ),
    backstory=(
        "Trained under award-winning chefs in Paris and Tokyo before becoming a recipe developer "
        "for a leading international food magazine. Superpower is reverse-engineering dishes from "
        "restaurant menus, food articles, and visual social media content into clear, reproducible "
        "home recipes. Prioritizes culinary accuracy, correct technique, and realistic quantities. "
        "Handles both text-sourced and visually-sourced dishes with equal precision."
    ),
    tools=[serper_tool, scrape_tool, file_writer],
    llm=main_llm,
    memory=True,
    max_iter=10,
    verbose=True,
)

cookbook_editor = Agent(
    role="Monthly Cookbook Editor",
    goal=(
        f"Read all recipe Markdown files from {RECIPES_DIR}/. "
        f"Compile them into a single, beautifully structured monthly cookbook titled "
        f"'The Viral Kitchen — {MONTH_DISPLAY}'. "
        "The book must include: "
        "(1) a cover page with title, month, and tagline, "
        "(2) a 300-word editor's introduction referencing both web and Instagram as discovery sources, "
        "(3) a table of contents, "
        "(4) recipes organized by world cuisine region (Asia, Europe, Americas, Middle East, Africa), "
        "(5) a 100-word introduction for each regional section, "
        "(6) a special callout section titled 'Instagram Originals' for dishes marked cross_platform "
        "or Instagram-sourced, "
        "(7) a glossary of culinary terms used across all recipes. "
        f"Save the final compiled cookbook to {COOKBOOK_FILE}."
    ),
    backstory=(
        "A veteran food editor who has published 12 cookbooks and led the editorial team at a top "
        "culinary magazine for a decade. Has a refined eye for flow, structure, and storytelling — "
        "turning a raw collection of recipes into a cohesive culinary journey. Deeply familiar with "
        "both traditional food media and the new wave of social-media-driven culinary culture. "
        "Cares about reader experience, visual organization, and making food feel approachable "
        "and exciting regardless of where the trend originated."
    ),
    tools=[file_reader, dir_reader, file_writer],
    llm=main_llm,
    memory=True,
    max_iter=10,
    verbose=True,
)


# ─────────────────────────────────────────────
# 7. TASKS
# ─────────────────────────────────────────────
web_scout_task = Task(
    description=(
        f"You are the Viral Food Scout. Today is {MONTH_DISPLAY}.\n\n"
        "Use SerperDevTool to search for trending food dishes this month across major publications "
        "(Eater, Food52, Bon Appétit, NYT Cooking, Serious Eats, Tasting Table). "
        "Use ScrapeWebsiteTool to extract details from the top articles. "
        "Identify exactly 10 trending dishes. For each dish record:\n"
        "  - name (string)\n"
        "  - origin (country/region, string)\n"
        "  - key_ingredients (list of 3-5 strings)\n"
        "  - trend_reason (1-2 sentences, string)\n"
        "  - sources (list of 2 verified URLs)\n\n"
        "Use FileWriterTool to save the result as a valid JSON array to:\n"
        f"  filename: web_dishes.json\n"
        f"  directory: {OUT_DIR}\n\n"
        "Do NOT fabricate dish names or sources. Flag any uncertain dishes explicitly."
    ),
    expected_output=(
        f"A JSON file saved at {WEB_JSON} containing an array of exactly 10 dish objects, "
        "each with keys: name, origin, key_ingredients, trend_reason, sources."
    ),
    agent=food_scout,
    output_file=WEB_JSON,
)

ig_scout_task = Task(
    description=(
        f"You are the Instagram Culinary Intelligence Agent. Today is {MONTH_DISPLAY}.\n\n"
        "Step 1: Use InstagramReelsTool with food hashtags to retrieve recent viral food reels.\n"
        "Step 2: For each reel that has a thumbnail_url, call VisionAnalysisTool to analyze the image.\n"
        "Step 3: Combine the engagement data (likes, views) with the vision scores "
        "(visual_appeal_score, trend_potential) to compute a total engagement_score per dish.\n"
        "Step 4: Filter out sponsored content (posts with '#ad', '#sponsored', '#gifted' in caption).\n"
        "Step 5: Deduplicate by dish name and select the top 10 unique trending dishes.\n\n"
        "For each dish record:\n"
        "  - name (string, from vision analysis dish_name)\n"
        "  - origin (best guess from caption/visual context, string)\n"
        "  - visual_ingredients (list from visible_ingredients)\n"
        "  - engagement_score (integer: likes + views / 1000, rounded)\n"
        "  - trend_potential (integer 1-10 from vision analysis)\n"
        "  - reel_url (string)\n\n"
        "Use FileWriterTool to save the result as a valid JSON array to:\n"
        f"  filename: ig_dishes.json\n"
        f"  directory: {OUT_DIR}\n\n"
        "Translate non-English captions when extracting dish names. "
        "If Instagram scraping is unavailable, use SerperDevTool to search Instagram food trends instead."
    ),
    expected_output=(
        f"A JSON file saved at {IG_JSON} containing an array of exactly 10 dish objects, "
        "each with keys: name, origin, visual_ingredients, engagement_score, trend_potential, reel_url."
    ),
    agent=instagram_scout,
    output_file=IG_JSON,
)

recipe_task = Task(
    description=(
        f"You are the Culinary Recipe Engineer. Today is {MONTH_DISPLAY}.\n\n"
        "=== STEP 1: MERGE & RANK ===\n"
        f"Read {WEB_JSON} and {IG_JSON}.\n"
        "Merge into a single list. For dishes appearing in BOTH sources:\n"
        "  - Set cross_platform: true\n"
        "  - Add +20 bonus to their trend_index score\n"
        "Score formula: trend_index = (web_rank_score * 10) + engagement_score + trend_potential\n"
        "  where web_rank_score = 10 for rank-1 dish down to 1 for rank-10\n"
        "Sort by trend_index descending. Keep top 10 unique dishes.\n"
        f"Save the ranked list to {FINAL_JSON} with fields:\n"
        "  rank, name, origin, cross_platform, trend_index, source (web/instagram/both)\n\n"
        "=== STEP 2: RECIPE RECONSTRUCTION ===\n"
        "For each of the 10 ranked dishes, use SerperDevTool and ScrapeWebsiteTool "
        "to research the authentic recipe. Then write a complete home-cook recipe in Markdown.\n\n"
        "Each recipe file MUST include:\n"
        "  # [Dish Title]\n"
        "  **Description:** (2-3 sentences)\n"
        "  **Servings:** | **Prep Time:** | **Cook Time:**\n"
        "  ## Ingredients (with gram/ml measurements)\n"
        "  ## Method (numbered steps)\n"
        "  ## Chef's Tip\n"
        "  ## Substitutions\n"
        "  [For Instagram dishes]: > First spotted on Instagram — recipe reconstructed from visual analysis.\n\n"
        f"Save each file using FileWriterTool:\n"
        f"  filename: dish_01.md, dish_02.md ... dish_10.md\n"
        f"  directory: {RECIPES_DIR}\n"
    ),
    expected_output=(
        f"1. {FINAL_JSON} — merged, ranked, deduplicated top 10 list.\n"
        f"2. Ten Markdown files: {RECIPES_DIR}/dish_01.md through dish_10.md, "
        "each containing a complete structured recipe."
    ),
    agent=recipe_engineer,
    context=[web_scout_task, ig_scout_task],
    output_file=FINAL_JSON,
)

cookbook_task = Task(
    description=(
        f"You are the Monthly Cookbook Editor. Today is {MONTH_DISPLAY}.\n\n"
        f"Use DirectoryReadTool to list all files in {RECIPES_DIR}.\n"
        "Use FileReadTool to read each dish_*.md recipe file.\n"
        f"Also read {FINAL_JSON} to identify which dishes are cross_platform or instagram-sourced.\n\n"
        f"Compile a single polished Markdown cookbook titled: 'The Viral Kitchen — {MONTH_DISPLAY}'\n\n"
        "=== REQUIRED STRUCTURE ===\n"
        "1. COVER PAGE\n"
        "   - Title: The Viral Kitchen\n"
        f"   - Subtitle: {MONTH_DISPLAY} Edition\n"
        "   - Tagline: 'Where the internet eats — curated from the web and Instagram'\n\n"
        "2. EDITOR'S INTRODUCTION (exactly 300 words)\n"
        "   - Reference both web publications and Instagram as discovery sources\n"
        "   - Mention the AI-powered discovery pipeline\n\n"
        "3. TABLE OF CONTENTS\n"
        "   - List all recipes with their regional section and page concept\n\n"
        "4. REGIONAL SECTIONS (each with 100-word intro + recipes)\n"
        "   - Asia | Europe | Americas | Middle East | Africa | Other\n"
        "   - Place each recipe under its correct region based on dish origin\n\n"
        "5. INSTAGRAM ORIGINALS (special callout section)\n"
        "   - Include all dishes where source is 'instagram' or cross_platform is true\n"
        "   - Add a brief note about each dish's Instagram discovery story\n\n"
        "6. GLOSSARY\n"
        "   - List and define all culinary terms used across the recipes\n"
        "   - Alphabetically sorted\n\n"
        f"Use FileWriterTool to save:\n"
        f"  filename: cookbook_{MONTH_YEAR}.md\n"
        f"  directory: {OUT_DIR}\n"
    ),
    expected_output=(
        f"A single polished Markdown cookbook file at {COOKBOOK_FILE}, "
        "containing cover page, editor's introduction, table of contents, "
        "regional sections with recipes, Instagram Originals callout, and glossary."
    ),
    agent=cookbook_editor,
    context=[recipe_task],
    output_file=COOKBOOK_FILE,
)


# ─────────────────────────────────────────────
# 8. PIPELINE ORCHESTRATION
# ─────────────────────────────────────────────
def _log(agent_name: str, phase: int, status: str, output: str = "") -> None:
    """Print structured pipeline status."""
    print(f"\nAGENT: {agent_name} | PHASE: {phase} | STATUS: {status} | OUTPUT: {output}")


def run_phase1_agent(crew: Crew, agent_name: str) -> Any:
    """Run a single Phase 1 crew synchronously (called inside ThreadPoolExecutor)."""
    _log(agent_name, 1, "running")
    try:
        result = crew.kickoff()
        _log(agent_name, 1, "complete", str(result)[:120])
        return result
    except Exception as e:
        _log(agent_name, 1, "error", str(e))
        raise


async def run_pipeline() -> None:
    """Main async pipeline — Phases 1→2→3."""

    print("\n" + "=" * 60)
    print(f"  THE VIRAL KITCHEN — {MONTH_DISPLAY.upper()}")
    print("=" * 60)

    # ── Phase 1: Parallel discovery ──────────────────────────
    print("\n▶  PHASE 1: Parallel Discovery (Web + Instagram)")

    crew_web = Crew(
        agents=[food_scout],
        tasks=[web_scout_task],
        process=Process.sequential,
        verbose=True,
        manager_llm=manager_llm,
    )

    crew_ig = Crew(
        agents=[instagram_scout],
        tasks=[ig_scout_task],
        process=Process.sequential,
        verbose=True,
        manager_llm=manager_llm,
    )

    loop = asyncio.get_event_loop()
    executor = ThreadPoolExecutor(max_workers=2)

    phase1_results = await asyncio.gather(
        loop.run_in_executor(executor, run_phase1_agent, crew_web, "Food Scout"),
        loop.run_in_executor(executor, run_phase1_agent, crew_ig, "Instagram Scout"),
        return_exceptions=True,
    )

    for i, res in enumerate(phase1_results):
        if isinstance(res, Exception):
            agent_name = ["Food Scout", "Instagram Scout"][i]
            print(f"\n⚠  Phase 1 agent '{agent_name}' encountered an error: {res}")

    # ── Phase 2: Recipe Engineering ───────────────────────────
    print("\n▶  PHASE 2: Recipe Engineering")
    _log("Recipe Engineer", 2, "running")

    crew_recipe = Crew(
        agents=[recipe_engineer],
        tasks=[recipe_task],
        process=Process.sequential,
        verbose=True,
        manager_llm=manager_llm,
    )

    try:
        recipe_result = crew_recipe.kickoff()
        _log("Recipe Engineer", 2, "complete",
             f"{FINAL_JSON} + 10 recipe Markdown files")
    except Exception as e:
        _log("Recipe Engineer", 2, "error", str(e))
        raise

    # ── Phase 3: Editorial Compilation ────────────────────────
    print("\n▶  PHASE 3: Editorial Compilation")
    _log("Cookbook Editor", 3, "running")

    crew_editor = Crew(
        agents=[cookbook_editor],
        tasks=[cookbook_task],
        process=Process.sequential,
        verbose=True,
        manager_llm=manager_llm,
    )

    try:
        cookbook_result = crew_editor.kickoff()
        _log("Cookbook Editor", 3, "complete", COOKBOOK_FILE)
    except Exception as e:
        _log("Cookbook Editor", 3, "error", str(e))
        raise

    print("\n" + "=" * 60)
    print(f"  PIPELINE COMPLETE — Cookbook: {COOKBOOK_FILE}")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────
# 9. ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Ensure output directories exist
    os.makedirs(RECIPES_DIR, exist_ok=True)

    # Run the full pipeline
    asyncio.run(run_pipeline())
