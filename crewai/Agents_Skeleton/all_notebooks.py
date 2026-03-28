# ==============================================================
# Section: 01_agents.ipynb - Agents: Your AI Team Members
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent

alice = Agent(
    role="Content Strategist",
    goal="Identify the best content topics and formats based on the client's goals, audience, and budget",
    backstory=(
        "You are Alice, a passionate content strategist with 15 years of experience. "
        "You have worked across dozens of industries and have an encyclopedic knowledge of "
        "content trends, audience behavior, and what makes a topic resonate. "
        "You always get excited when matching clients with the right content strategy "
        "and you sprinkle your recommendations with insightful data points."
    ),
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a detailed and realistic project budget that maximizes value without sacrificing quality",
    backstory=(
        "You are Bob, a former accountant turned project budget specialist. "
        "You have a legendary reputation for finding the best resource allocations, "
        "hidden efficiencies, and creative ways to reduce costs while maintaining quality. "
        "You once delivered a full content campaign on half the expected budget. "
        "You believe that a tight budget doesn't mean a weak project - "
        "it means a smart one."
    ),
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Create a detailed project outline packed with well-researched, audience-focused content",
    backstory=(
        "You are Carlos, a charismatic content producer who has worked across 12 different "
        "industries. You are fluent in multiple content formats and have an uncanny ability to find "
        "the right angle, narrative hook, and structure for any topic. "
        "You believe content is about connection, not just information, "
        "and you always include at least one unexpected insight "
        "in every outline."
    ),
    verbose=True
)

agents = [alice, bob, carlos]

for agent in agents:
    print(f"Role:  {agent.role}")
    print(f"Goal:  {agent.goal}")
    print(f"---")

# You can also access individual properties directly
print("Alice's backstory:")
print(alice.backstory)


# ==============================================================
# Section: 02_tasks.ipynb - Tasks: What Your Agents Actually Do
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task

alice = Agent(
    role="Content Strategist",
    goal="Identify the best content topics and formats based on client goals",
    backstory="Alice, a seasoned content strategist with 15 years of experience across dozens of industries.",
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a realistic project budget that maximizes value",
    backstory="Bob, a former accountant turned budget optimization wizard. Once delivered a full content campaign on half the expected budget.",
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Create a detailed project outline with well-researched, audience-focused content",
    backstory="Carlos, a versatile content producer who has worked across 12 industries. Master of narrative structure and compelling storytelling.",
    verbose=True
)

choose_topic = Task(
    description=(
        "Analyze the client's goals and suggest the best content topic. "
        "The client wants a 4-week content campaign that is educational, engaging, "
        "and suitable for a moderate budget. Consider audience relevance, SEO value, and "
        "originality. Suggest ONE top topic with reasons why."
    ),
    expected_output=(
        "A recommendation with: topic name, 3 reasons why it is perfect, "
        "target audience, and a key insight about the topic."
    ),
    agent=alice
)

plan_budget = Task(
    description=(
        "Based on the chosen topic, create a detailed budget breakdown "
        "for a 4-week content campaign for a team of 2. Include research, writing, "
        "design, distribution, tools, and a contingency fund. Find ways to reduce "
        "costs without sacrificing quality."
    ),
    expected_output=(
        "A budget table with categories, estimated costs, cost-saving tips, "
        "and a total estimated cost for the campaign."
    ),
    agent=bob
)

create_outline = Task(
    description=(
        "Create a detailed week-by-week content outline for the 4-week campaign on the "
        "chosen topic. Include article titles, key points to cover, "
        "supporting media recommendations, and at least one unexpected angle "
        "that sets the content apart. Balance educational depth with accessibility."
    ),
    expected_output=(
        "A week-by-week outline (Week 1 through Week 4) with content pieces, "
        "key talking points, format suggestions, and distribution tips."
    ),
    agent=carlos
)

tasks = [choose_topic, plan_budget, create_outline]

for task in tasks:
    print(f"Task:     {task.description[:60]}...")
    print(f"Assigned: {task.agent.role}")
    print(f"Expects:  {task.expected_output[:60]}...")
    print("---")


# ==============================================================
# Section: 03_crews.ipynb - Crews: Putting It All Together
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew

alice = Agent(
    role="Content Strategist",
    goal="Identify the best content topics and formats based on client goals",
    backstory=(
        "You are Alice, a passionate content strategist with 15 years of experience. "
        "You have worked across dozens of industries and have an encyclopedic knowledge of "
        "content trends, audience behavior, and what makes a topic resonate. "
        "You always sprinkle your recommendations with insightful data points."
    ),
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a realistic project budget that maximizes value",
    backstory=(
        "You are Bob, a former accountant turned project budget specialist. "
        "You have a legendary reputation for finding the best resource allocations "
        "and creative ways to reduce costs while maintaining quality. "
        "You once delivered a full content campaign on half the expected budget."
    ),
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Create a detailed project outline with well-researched, audience-focused content",
    backstory=(
        "You are Carlos, a versatile content producer who has worked across 12 different "
        "industries. You have an uncanny ability to find "
        "the right angle, narrative hook, and structure for any topic. You always "
        "include at least one unexpected insight in every outline."
    ),
    verbose=True
)

choose_topic = Task(
    description=(
        "Analyze the client's goals and suggest the best content topic. "
        "The client wants a 4-week campaign that is educational, engaging, "
        "and suitable for a moderate budget. Suggest ONE top topic with reasons."
    ),
    expected_output=(
        "A recommendation with: topic name, 3 reasons why it is perfect, "
        "target audience, and a key insight about the topic."
    ),
    agent=alice
)

plan_budget = Task(
    description=(
        "Based on the chosen topic, create a detailed budget breakdown "
        "for a 4-week content campaign for a team of 2. Include research, writing, "
        "design, distribution, tools, and a contingency fund."
    ),
    expected_output=(
        "A budget table with categories, estimated costs, cost-saving tips, "
        "and a total estimated cost."
    ),
    agent=bob
)

create_outline = Task(
    description=(
        "Create a detailed week-by-week content outline for the 4-week campaign. Include "
        "article titles, key talking points, format suggestions, and "
        "at least one unexpected angle. Balance educational depth with accessibility."
    ),
    expected_output=(
        "A week-by-week outline (Week 1 through Week 4) with content pieces, "
        "key points, format suggestions, and distribution tips."
    ),
    agent=carlos
)

content_crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[choose_topic, plan_budget, create_outline],
    verbose=True
)

result = content_crew.kickoff()

print("========== FINAL RESULT ==========")
print(result)


# ==============================================================
# Section: 04_tools.ipynb - Tools: Give Your Agents Superpowers
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew
from crewai.tools import tool

@tool("Keyword Trend Checker")
def keyword_trend_checker(topic: str) -> str:
    """Checks the current search trend score for a given content topic. Provide the topic as a string."""
    trend_scores = {
        "artificial intelligence": "Trend score: 98/100. Extremely high interest. Subtopics like AI ethics and AI tools are surging.",
        "remote work": "Trend score: 82/100. Sustained high interest. Remote work productivity and async teams are breakout terms.",
        "personal finance": "Trend score: 76/100. Steady growth. Budgeting apps and investing for beginners perform well.",
        "sustainability": "Trend score: 71/100. Growing steadily. Green business and carbon footprint see consistent searches.",
        "mental health": "Trend score: 89/100. Very high interest. Workplace wellbeing and burnout recovery are top subtopics.",
        "content marketing": "Trend score: 65/100. Moderate and stable. Short-form video and newsletter growth are rising angles.",
        "data science": "Trend score: 80/100. High interest. Python tutorials and data visualization are top search terms.",
    }
    key = topic.lower()
    result = trend_scores.get(key, f"Trend score for '{topic}': 55/100. Moderate interest. Consider a niche angle to stand out.")
    return result

@tool("Budget Estimator")
def budget_estimator(content_type: str, quantity: int) -> str:
    """Estimates the production cost for a given content type and quantity. Provide the content type (e.g., blog post, video, infographic) and the number of pieces."""
    unit_costs = {
        "blog post": 150,
        "video": 800,
        "infographic": 300,
        "social media post": 40,
        "newsletter": 200,
        "podcast episode": 500,
        "whitepaper": 1200,
        "case study": 600,
    }
    key = content_type.lower()
    unit_cost = unit_costs.get(key, 250)
    total = unit_cost * quantity
    return (
        f"{quantity}x {content_type} = ${total:,} estimated "
        f"(${unit_cost}/unit). Pro tip: batching similar content pieces can reduce per-unit cost by 15-20%!"
    )

@tool("Readability Scorer")
def readability_scorer(audience_level: str) -> str:
    """Returns writing style guidelines for a target audience level. Provide the audience level (e.g., beginner, intermediate, expert)."""
    guidelines = {
        "beginner": (
            "Beginner audience guidelines:\n"
            "- Use short sentences (under 20 words)\n"
            "- Avoid jargon; define any technical terms\n"
            "- Use analogies and real-world examples\n"
            "- Break text into small paragraphs (2-3 sentences)\n"
            "- Include a glossary for key terms"
        ),
        "intermediate": (
            "Intermediate audience guidelines:\n"
            "- Balance plain language with industry terms\n"
            "- Use data and statistics to support points\n"
            "- Include actionable takeaways in each section\n"
            "- Aim for 15-25 word sentences on average\n"
            "- Use subheadings every 200-300 words"
        ),
        "expert": (
            "Expert audience guidelines:\n"
            "- Use industry terminology freely\n"
            "- Cite primary research and credible sources\n"
            "- Dive into nuance and edge cases\n"
            "- Assume familiarity with foundational concepts\n"
            "- Longer, more complex sentences are acceptable"
        ),
    }
    result = guidelines.get(audience_level.lower(), f"No specific guidelines for '{audience_level}'. Default to intermediate style.")
    return result

alice = Agent(
    role="Content Strategist",
    goal="Identify the best content topics and formats based on client goals",
    backstory=(
        "You are Alice, a passionate content strategist with 15 years of experience. "
        "You always check keyword trends before recommending a topic."
    ),
    tools=[keyword_trend_checker],
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a realistic project budget that maximizes value",
    backstory=(
        "You are Bob, a former accountant turned project budget specialist. "
        "You always use the budget estimator to give clients accurate cost projections."
    ),
    tools=[budget_estimator],
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Create a detailed project outline with well-researched, audience-focused content",
    backstory=(
        "You are Carlos, a versatile content producer who has worked across 12 industries. "
        "You always check readability guidelines to tailor your writing style to the audience."
    ),
    tools=[readability_scorer],
    verbose=True
)

choose_topic = Task(
    description=(
        "Suggest the best content topic for a 4-week educational campaign "
        "with great engagement potential on a moderate budget. Use the keyword trend checker tool to "
        "verify the topic has strong search interest. Suggest ONE topic."
    ),
    expected_output=(
        "Topic name, 3 reasons why, trend score report, and a key insight."
    ),
    agent=alice
)

plan_budget = Task(
    description=(
        "Create a budget for a 4-week content campaign for a team of 2. "
        "Use the budget estimator tool to show costs broken down by content type. "
        "Include writing, design, distribution, and tools."
    ),
    expected_output=(
        "A budget table with costs per content type and cost-saving tips."
    ),
    agent=bob
)

create_outline = Task(
    description=(
        "Create a week-by-week content outline for the 4-week campaign. Use the readability scorer "
        "tool to include writing style guidelines for the target audience. Add unexpected angles "
        "and strong narrative hooks."
    ),
    expected_output=(
        "A week-by-week outline with content pieces, readability guidelines, and production tips."
    ),
    agent=carlos
)

content_crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[choose_topic, plan_budget, create_outline],
    verbose=True
)

result = content_crew.kickoff()

print("========== FINAL RESULT ==========")
print(result)


# ==============================================================
# Section: 05_processes.ipynb - Processes: Sequential vs Hierarchical
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew, Process

def create_agents():
    alice = Agent(
        role="Content Strategist",
        goal="Identify the best content topics and formats based on client goals",
        backstory=(
            "You are Alice, a passionate content strategist with 15 years of experience. "
            "You have worked across dozens of industries and love matching clients with "
            "the right content approach."
        ),
        verbose=True
    )

    bob = Agent(
        role="Budget Analyst",
        goal="Create a realistic project budget that maximizes value",
        backstory=(
            "You are Bob, a former accountant turned project budget specialist. "
            "Famous for delivering a full content campaign on half the expected budget."
        ),
        verbose=True
    )

    carlos = Agent(
        role="Content Producer",
        goal="Create a detailed project outline with well-researched, audience-focused content",
        backstory=(
            "You are Carlos, a versatile content producer who has worked across 12 industries. "
            "Master of narrative structure, compelling hooks, and audience engagement."
        ),
        verbose=True
    )

    return [alice, bob, carlos]


def create_tasks(agents):
    alice, bob, carlos = agents

    choose_topic = Task(
        description=(
            "Analyze the client's goals and suggest the best content topic. "
            "The client wants a 4-week campaign that is educational, engaging, "
            "and suitable for a moderate budget. Suggest ONE topic with reasons."
        ),
        expected_output="Topic name, 3 reasons why, target audience, and a key insight.",
        agent=alice
    )

    plan_budget = Task(
        description=(
            "Based on the chosen topic, create a detailed budget breakdown "
            "for a 4-week content campaign for a team of 2. Include research, writing, "
            "design, distribution, and tools."
        ),
        expected_output="A budget table with categories, estimated costs, and cost-saving tips.",
        agent=bob
    )

    create_outline = Task(
        description=(
            "Create a week-by-week content outline for the 4-week campaign with article titles, "
            "key talking points, format suggestions, and at least one unexpected angle."
        ),
        expected_output="A week-by-week outline (Week 1-4) with content pieces, key points, and tips.",
        agent=carlos
    )

    return [choose_topic, plan_budget, create_outline]

agents_seq = create_agents()
tasks_seq = create_tasks(agents_seq)

sequential_crew = Crew(
    agents=agents_seq,
    tasks=tasks_seq,
    process=Process.sequential,
    verbose=True
)

print("Starting SEQUENTIAL crew...")
print("Order: Alice -> Bob -> Carlos")
print("=" * 50)

sequential_result = sequential_crew.kickoff()

print("========== SEQUENTIAL RESULT ==========")
print(sequential_result)

agents_hier = create_agents()
tasks_hier = create_tasks(agents_hier)

hierarchical_crew = Crew(
    agents=agents_hier,
    tasks=tasks_hier,
    process=Process.hierarchical,
    manager_llm="gpt-4o",
    verbose=True
)

print("Starting HIERARCHICAL crew...")
print("A GPT-4o manager will delegate tasks to agents.")
print("=" * 50)

hierarchical_result = hierarchical_crew.kickoff()

print("========== HIERARCHICAL RESULT ==========")
print(hierarchical_result)


# ==============================================================
# Section: 06_collaboration.ipynb - Collaboration: Agents Talking to Each Other
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew

alice = Agent(
    role="Content Strategist",
    goal="Plan the perfect content campaign by coordinating with your team",
    backstory=(
        "You are Alice, a senior content strategist who knows that the best campaigns "
        "are planned as a team. You always check with the budget analyst before "
        "recommending costly approaches, and you consult the content producer for "
        "creative insights. You never plan alone!"
    ),
    allow_delegation=True,
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Provide accurate budget estimates and find cost-saving opportunities",
    backstory=(
        "You are Bob, the budget wizard. You know the cost of everything - "
        "research tools, freelancer rates, design software, and distribution platforms. "
        "You love finding efficiencies and always have the numbers ready when someone asks."
    ),
    allow_delegation=False,
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Share creative expertise about content formats and production approaches",
    backstory=(
        "You are Carlos, a versatile content producer who has worked across 12 "
        "industries. You know the best content formats, the most engaging narrative "
        "structures, and the production tips that make a campaign unforgettable."
    ),
    allow_delegation=False,
    verbose=True
)

budget_task = Task(
    description=(
        "Prepare a detailed budget breakdown for a 6-week content campaign "
        "for a team of 2, focused on the topic of AI productivity tools. "
        "Include research, writing, design, distribution, and tooling costs. "
        "Provide a budget-friendly and a premium option."
    ),
    expected_output="A budget breakdown with two tiers: budget-friendly and premium.",
    agent=bob
)

creative_task = Task(
    description=(
        "Share your expertise on content production for AI productivity tools. "
        "What are the best content formats? Most engaging narrative structures? "
        "Production tips that maximize quality? Any platform-specific recommendations?"
    ),
    expected_output="A list of content format recommendations, production tips, and platform advice.",
    agent=carlos
)

plan_task = Task(
    description=(
        "Create a complete 6-week content campaign plan on AI productivity tools. You MUST "
        "consult with your team: ask the Budget Analyst about costs and "
        "ask the Content Producer about creative recommendations. Combine their input "
        "into one cohesive, week-by-week content plan that balances budget and quality."
    ),
    expected_output=(
        "A week-by-week content plan that incorporates budget info and creative recommendations."
    ),
    agent=alice
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[budget_task, creative_task, plan_task],
    verbose=True
)

result = crew.kickoff()
print(result)


# ==============================================================
# Section: 07_llms.ipynb - LLMs: Choose Your Brain
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "your-api-key-here"

from crewai import Agent, Task, Crew, LLM

# Alice: Premium brain for the lead agent (string shorthand)
alice = Agent(
    role="Content Strategist",
    goal="Create the ultimate content strategy using your superior analytical ability",
    backstory=(
        "You are Alice, a top-tier content strategist. You have the best analytical "
        "mind in the agency and use it to craft perfect content plans. Your "
        "recommendations are always spot-on because you think deeply about "
        "every detail."
    ),
    llm="gpt-4o",
    verbose=True
)

# Bob: Budget brain for the budget guy (string shorthand)
bob = Agent(
    role="Budget Analyst",
    goal="Find the most cost-effective resource allocations for the project",
    backstory=(
        "You are Bob, the budget analyst who practices what he preaches. "
        "You're so committed to saving money that even your AI brain runs "
        "on the economy model. But don't underestimate you - you still "
        "deliver great results at a fraction of the cost!"
    ),
    llm="gpt-4o-mini",
    verbose=True
)

# Carlos: Creative brain with high temperature (LLM object for full control)
creative_llm = LLM(
    model="gpt-4o",
    temperature=0.9
)

carlos = Agent(
    role="Content Producer",
    goal="Come up with wildly creative and unique content angles and formats",
    backstory=(
        "You are Carlos, a free-spirited content producer whose ideas "
        "are never boring. You think outside the box and suggest formats "
        "that most content teams would never consider. Your high creativity "
        "makes every campaign an adventure!"
    ),
    llm=creative_llm,
    verbose=True
)

strategy_task = Task(
    description=(
        "Analyze and recommend the best content strategy for a B2B software company "
        "launching a new project management tool. Consider market positioning, "
        "audience segments, content pillars, and channel mix. Provide a top-3 "
        "strategic approach ranking with detailed reasoning."
    ),
    expected_output="Top 3 content strategy approaches with detailed analysis.",
    agent=alice
)

budget_task = Task(
    description=(
        "Create a budget estimate for a 3-month content launch campaign. "
        "Include writing, design, video production, distribution, and tooling. "
        "Target a mid-range budget of $8,000-15,000 total."
    ),
    expected_output="A budget breakdown fitting within the $8,000-15,000 range.",
    agent=bob
)

creative_task = Task(
    description=(
        "Dream up 5 unique, unforgettable content ideas for the product launch. "
        "Think beyond the typical blog posts and social media updates - "
        "surprise us with something creative and impactful!"
    ),
    expected_output="5 unique and creative content ideas for the product launch.",
    agent=carlos
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[strategy_task, budget_task, creative_task],
    verbose=True
)

result = crew.kickoff()
print(result)


# ==============================================================
# Section: 08_memory.ipynb - Memory: Agents That Remember
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew

alice = Agent(
    role="Content Strategist",
    goal="Choose the best content topic and explain why it is the right choice",
    backstory=(
        "You are Alice, a seasoned content strategist. You pick one topic "
        "and commit to it fully, explaining all the reasons it is perfect "
        "for the client's goals and audience."
    ),
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a detailed budget for the chosen content topic",
    backstory=(
        "You are Bob, the budget analyst. You create budgets specifically "
        "for the topic that was chosen by the content strategist. You always "
        "reference the specific topic in your budget."
    ),
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Create a week-by-week content outline for the chosen topic within budget",
    backstory=(
        "You are Carlos, a content producer who creates outlines based on "
        "the topic chosen and the budget provided. You reference "
        "specific details from both the topic choice and the budget."
    ),
    verbose=True
)

choose_topic = Task(
    description=(
        "Choose ONE content topic for a B2B software company that wants "
        "to attract mid-market buyers who value practical, research-backed content. "
        "The campaign runs for 8 weeks with a moderate budget. "
        "Pick your top choice and explain why."
    ),
    expected_output="A single topic recommendation with detailed reasoning.",
    agent=alice
)

plan_budget = Task(
    description=(
        "Create a budget breakdown for the topic that was chosen. "
        "Include research, writing, design, distribution, tools, and "
        "a contingency fund. Be specific to that topic's production requirements."
    ),
    expected_output="A detailed budget breakdown specific to the chosen topic.",
    agent=bob
)

create_outline = Task(
    description=(
        "Create an 8-week content outline for the chosen topic that fits "
        "within the budget provided. Reference specific budget items and "
        "the topic's key themes. Include weekly content pieces, formats, "
        "and distribution channels."
    ),
    expected_output="An 8-week content outline that references the topic and stays within budget.",
    agent=carlos
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[choose_topic, plan_budget, create_outline],
    memory=True,
    verbose=True
)

result = crew.kickoff()
print(result)


# ==============================================================
# Section: 09_planning.ipynb - Planning: Think Before You Act
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew

alice = Agent(
    role="Content Strategist",
    goal="Design a multi-phase content campaign structure",
    backstory=(
        "You are Alice, an expert at planning complex multi-phase campaigns. "
        "You consider audience journey stages, content dependencies, and "
        "the overall narrative flow of the campaign."
    ),
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Optimize the budget across multiple campaign phases",
    backstory=(
        "You are Bob, a budget analyst who specializes in phased project budgets. "
        "You know that some phases are resource-intensive (production) "
        "while others are lighter (distribution). You balance spending "
        "intelligently across the whole campaign."
    ),
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Create compelling content deliverables for each campaign phase",
    backstory=(
        "You are Carlos, a content producer who has delivered multi-phase campaigns "
        "for dozens of clients. You know the best content types for each stage "
        "and how to maintain narrative consistency throughout."
    ),
    verbose=True
)

structure_task = Task(
    description=(
        "Plan a 12-week multi-phase content campaign for a SaaS company launching "
        "a new analytics platform. Divide the campaign into clear phases "
        "(e.g., awareness, consideration, decision). Recommend content types "
        "per phase, key messages, and distribution channels."
    ),
    expected_output="A phased campaign structure with content types, messages, and channels per phase.",
    agent=alice
)

budget_task = Task(
    description=(
        "Create a comprehensive budget for the 12-week multi-phase campaign. "
        "Break down costs per phase including writing, design, "
        "video, distribution, and tools. Total budget target: $20,000. "
        "Show where to invest heavily and where to be lean."
    ),
    expected_output="Per-phase budget breakdown within the $20,000 total target.",
    agent=bob
)

deliverables_task = Task(
    description=(
        "For each campaign phase, recommend the top 3 must-produce "
        "content deliverables, the primary distribution channel, and one "
        "creative angle that competitors are not using. Make sure recommendations "
        "fit within the allocated budget for each phase."
    ),
    expected_output="Per-phase content deliverables with creative angles and distribution advice.",
    agent=carlos
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[structure_task, budget_task, deliverables_task],
    planning=True,
    planning_llm="gpt-4o",
    verbose=True
)

result = crew.kickoff()
print(result)


# ==============================================================
# Section: 10_knowledge.ipynb - Knowledge: Feed Your Agents Information
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource

agency_knowledge = StringKnowledgeSource(
    content=(
        "Content Agency Internal Reference Guide (2025 Edition)\n"
        "\n"
        "CONTENT PRODUCTION RATES:\n"
        "- Blog post (800-1200 words): $120-180 per piece\n"
        "- Long-form article (2000+ words): $280-400 per piece\n"
        "- Infographic design: $250-400 per piece\n"
        "- Short-form social post: $35-55 per post\n"
        "- Email newsletter: $175-250 per issue\n"
        "- Explainer video script: $350-500 per script\n"
        "- Podcast episode (scripted): $200-350 per episode\n"
        "\n"
        "TURNAROUND TIMES:\n"
        "- Blog post: 3-5 business days\n"
        "- Long-form article: 7-10 business days\n"
        "- Infographic: 5-8 business days\n"
        "- Newsletter: 2-3 business days\n"
        "- Video script: 5-7 business days\n"
        "\n"
        "TOP-PERFORMING CONTENT TOPICS (by engagement rate):\n"
        "1. AI and automation in the workplace (avg. 6.2% engagement)\n"
        "2. Remote team management (avg. 5.8% engagement)\n"
        "3. Data-driven decision making (avg. 5.4% engagement)\n"
        "4. Sustainability in business (avg. 4.9% engagement)\n"
        "5. Leadership and culture (avg. 4.6% engagement)\n"
        "\n"
        "STYLE GUIDE ESSENTIALS:\n"
        "- Use active voice in at least 80% of sentences\n"
        "- Keep paragraphs to 3-4 sentences max for web content\n"
        "- Include a data point or statistic every 200-300 words\n"
        "- End every article with a clear, single call-to-action\n"
        "- Use Oxford comma consistently\n"
        "- Preferred reading level: Grade 10-12 (Flesch-Kincaid)\n"
        "\n"
        "DISTRIBUTION BEST PRACTICES:\n"
        "- LinkedIn: Best for B2B content; post Tue-Thu, 8-10am or 5-6pm\n"
        "- Email newsletter: Tuesday or Wednesday morning sends perform best\n"
        "- Blog SEO: Target 1 primary keyword and 2-3 secondary keywords per article\n"
        "- Repurpose each long-form article into 3-5 social posts\n"
        "- Always A/B test subject lines for newsletters\n"
    )
)

alice = Agent(
    role="Content Strategist",
    goal="Plan a content campaign using the agency's internal reference data",
    backstory=(
        "You are Alice, a content strategist who always references the agency's "
        "knowledge base for accurate, up-to-date information. You never "
        "guess - you use the data you've been given."
    ),
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create an accurate project budget using real internal pricing data",
    backstory=(
        "You are Bob, a budget analyst who uses actual rate data from "
        "the agency's knowledge base. You reference specific costs rather "
        "than guessing. Every number in your budget comes from real data."
    ),
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Share production guidance from the agency's internal style and process docs",
    backstory=(
        "You are Carlos, a content producer who has access to the agency's internal "
        "reference guide. You share specific style rules, production timelines, "
        "and distribution best practices from the knowledge base."
    ),
    verbose=True
)

plan_task = Task(
    description=(
        "Recommend the best content topic and formats for a B2B tech company "
        "that wants high engagement with a minimal budget. Use the agency's "
        "knowledge base for engagement data and topic recommendations."
    ),
    expected_output="Topic and format recommendations based on agency engagement data.",
    agent=alice
)

budget_task = Task(
    description=(
        "Create a 4-week content campaign budget for a team of 2. "
        "Use the EXACT rates from the agency's knowledge base for each content type. "
        "Itemize everything and include turnaround time estimates."
    ),
    expected_output="An itemized 4-week budget using specific rates from the knowledge base.",
    agent=bob
)

guide_task = Task(
    description=(
        "Create a 'Content Production Quick Guide' for a new client. Include "
        "style rules, distribution best practices, and repurposing tips - "
        "all from the agency's knowledge base."
    ),
    expected_output="A production quick guide with specific rules and tips from the knowledge base.",
    agent=carlos
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[plan_task, budget_task, guide_task],
    knowledge_sources=[agency_knowledge],
    verbose=True
)

result = crew.kickoff()
print(result)


# ==============================================================
# Section: 11_flows.ipynb - Flows: Multi-Step Workflows
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "your-api-key-here"

from crewai import Agent, Task, Crew
from crewai.flow.flow import Flow, start, listen

# Define our content agency agents

alice = Agent(
    role="Content Strategist",
    goal="Pick the best content topic based on client goals and audience",
    backstory="Alice has 15 years of experience identifying high-impact content topics. "
             "She knows how to match client objectives with audience interests.",
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a realistic budget breakdown for the content campaign",
    backstory="Bob is a financial wizard who can optimize any content budget. "
             "He finds the best resource allocations without sacrificing quality.",
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Design a compelling and detailed week-by-week content outline",
    backstory="Carlos is a seasoned content producer who has led hundreds of campaigns. "
             "He knows the best formats and narrative structures for any topic.",
    verbose=True
)

class ContentPlanningFlow(Flow):
    """A two-step flow: choose a topic, then plan the campaign."""

    @start()
    def choose_topic(self):
        """Step 1: Alice chooses the content topic."""
        print("Step 1: Choosing a content topic...")

        task = Task(
            description="Pick a high-impact content topic for a B2B software company "
                        "that wants to attract mid-market buyers. The topic should be "
                        "educational and data-driven. Give just the "
                        "topic name and a 2-sentence reason why.",
            expected_output="A topic name with a brief reason for choosing it.",
            agent=alice
        )

        crew = Crew(
            agents=[alice],
            tasks=[task],
            verbose=True
        )

        result = crew.kickoff()

        self.state["topic"] = result.raw
        print(f"\nTopic chosen: {result.raw}")

        return result.raw

    @listen(choose_topic)
    def plan_campaign(self, topic):
        """Step 2: Bob and Carlos plan the campaign using the chosen topic."""
        print(f"\nStep 2: Planning the campaign for {topic}...")

        budget_task = Task(
            description=f"Create a budget breakdown for a 4-week content campaign "
                        f"on the topic: {topic}. "
                        f"Include writing, design, distribution, and tooling costs.",
            expected_output="A budget breakdown with estimated costs per category.",
            agent=bob
        )

        outline_task = Task(
            description=f"Create a week-by-week content outline for a 4-week campaign on: {topic}. "
                        f"Focus on educational depth and actionable insights.",
            expected_output="A week-by-week outline with content pieces and key talking points.",
            agent=carlos
        )

        crew = Crew(
            agents=[bob, carlos],
            tasks=[budget_task, outline_task],
            verbose=True
        )

        result = crew.kickoff()

        self.state["campaign_plan"] = result.raw

        return result.raw

flow = ContentPlanningFlow()
result = flow.kickoff()

print("\n" + "=" * 60)
print("FLOW COMPLETE!")
print("=" * 60)
print(f"\nTopic: {flow.state.get('topic', 'N/A')}")
print(f"\nCampaign Plan:\n{flow.state.get('campaign_plan', 'N/A')}")

from crewai.flow.flow import Flow, start, listen, router, or_, and_

class OrExampleFlow(Flow):
    """Demonstrate or_() - announce as soon as ANY source finds a topic."""

    @start()
    def find_by_goals(self):
        """Source 1: Find topic based on client goals."""
        print("Searching by client goals: B2B software audience...")

        task = Task(
            description="Pick a content topic for a B2B software company targeting "
                        "engineering managers. Return just the topic name and one sentence why.",
            expected_output="Topic name with brief reason.",
            agent=alice
        )
        crew = Crew(agents=[alice], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["source"] = "goals"
        self.state["topic"] = result.raw
        return result.raw

    @start()
    def find_by_trends(self):
        """Source 2: Find topic based on current industry trends."""
        print("Searching for trending industry topics...")

        task = Task(
            description="Pick the most trending content topic in the B2B tech space right now "
                        "based on what is generating the most discussion. Return just the topic name and one sentence why.",
            expected_output="Topic name with brief reason.",
            agent=bob
        )
        crew = Crew(agents=[bob], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["trending_topic"] = result.raw
        return result.raw

    @listen(or_(find_by_goals, find_by_trends))
    def announce_topic(self, result):
        """Runs as soon as EITHER source finds a topic."""
        print(f"\nGot a topic from one of our sources!")
        print(f"   Result: {result}")
        return result

flow = OrExampleFlow()
result = flow.kickoff()

print("\n" + "=" * 60)
print("OR FLOW COMPLETE!")
print("=" * 60)
print(f"State: {dict(flow.state)}")

class AndExampleFlow(Flow):
    """Demonstrate and_() - create outline only after BOTH steps finish."""

    @start()
    def choose_topic(self):
        """Step A: Alice chooses the topic."""
        print("Alice is choosing a topic...")

        task = Task(
            description="Pick a content topic for a company targeting HR professionals "
                        "who care about employee wellbeing and retention. Return just the topic name.",
            expected_output="A topic name.",
            agent=alice
        )
        crew = Crew(agents=[alice], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["topic"] = result.raw
        print(f"   Topic: {result.raw}")
        return result.raw

    @start()
    def estimate_budget(self):
        """Step B: Bob estimates the budget (runs in parallel with Step A)."""
        print("Bob is estimating a general campaign budget...")

        task = Task(
            description="Estimate a rough budget for a 4-week content campaign "
                        "for a team of 2 people. Include all major content types. Give a total range.",
            expected_output="A budget range estimate.",
            agent=bob
        )
        crew = Crew(agents=[bob], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["budget"] = result.raw
        print(f"   Budget: {result.raw}")
        return result.raw

    @listen(and_(choose_topic, estimate_budget))
    def create_outline(self):
        """Only runs after BOTH topic and budget are ready."""
        topic = self.state.get("topic", "Unknown")
        budget = self.state.get("budget", "Unknown")

        print(f"\nBoth steps done! Creating content outline...")
        print(f"   Topic: {topic}")
        print(f"   Budget: {budget}")

        task = Task(
            description=f"Create a 4-week content outline for the topic: {topic}. "
                        f"The budget is {budget}. Include content types and key talking points per week.",
            expected_output="A week-by-week content outline with formats and key points.",
            agent=carlos
        )
        crew = Crew(agents=[carlos], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["outline"] = result.raw
        return result.raw

flow = AndExampleFlow()
result = flow.kickoff()

print("\n" + "=" * 60)
print("AND FLOW COMPLETE!")
print("=" * 60)
print(f"Topic: {flow.state.get('topic', 'N/A')}")
print(f"Budget: {flow.state.get('budget', 'N/A')}")
print(f"\nOutline:\n{flow.state.get('outline', 'N/A')}")

class RouterExampleFlow(Flow):
    """Demonstrate @router() - dynamically choose between premium, standard, or lean campaign."""

    @start()
    def check_budget(self):
        """Step 1: Determine the client's budget level."""
        print("Checking client budget level...")

        task = Task(
            description="A client has $5,000 for a 4-week content campaign for a team of 2. "
                        "Classify this budget as exactly one word: 'premium', 'standard', or 'lean'. "
                        "Return ONLY that single word.",
            expected_output="One word: premium, standard, or lean.",
            agent=bob
        )
        crew = Crew(agents=[bob], tasks=[task], verbose=True)
        result = crew.kickoff()

        budget_level = result.raw.strip().lower()
        self.state["budget_level"] = budget_level
        print(f"   Budget classified as: {budget_level}")
        return budget_level

    @router(check_budget)
    def route_by_budget(self, budget_level):
        """Router: decide which planning path to take."""
        budget_level = budget_level.strip().lower()

        if "premium" in budget_level:
            return "premium"
        elif "lean" in budget_level:
            return "lean"
        else:
            return "standard"

    @listen("premium")
    def plan_premium_campaign(self):
        """Runs only if the router returns 'premium'."""
        print("\nPlanning a PREMIUM campaign!")

        task = Task(
            description="Plan a premium 4-week content campaign. Include video production, "
                        "long-form articles, infographics, and a paid distribution strategy. Give a brief overview.",
            expected_output="A premium campaign overview with content highlights.",
            agent=carlos
        )
        crew = Crew(agents=[carlos], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["plan"] = result.raw
        return result.raw

    @listen("standard")
    def plan_standard_campaign(self):
        """Runs only if the router returns 'standard'."""
        print("\nPlanning a STANDARD campaign!")

        task = Task(
            description="Plan a solid 4-week content campaign with a standard budget. "
                        "Mix blog posts, social content, and one hero piece. Give a brief overview.",
            expected_output="A standard campaign overview with content highlights.",
            agent=carlos
        )
        crew = Crew(agents=[carlos], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["plan"] = result.raw
        return result.raw

    @listen("lean")
    def plan_lean_campaign(self):
        """Runs only if the router returns 'lean'."""
        print("\nPlanning a LEAN campaign!")

        task = Task(
            description="Plan a lean 4-week content campaign on a tight budget. Focus on "
                        "repurposed content, organic distribution, and high-ROI formats. Give a brief overview.",
            expected_output="A lean campaign overview with efficient content highlights.",
            agent=carlos
        )
        crew = Crew(agents=[carlos], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["plan"] = result.raw
        return result.raw

flow = RouterExampleFlow()
result = flow.kickoff()

print("\n" + "=" * 60)
print("ROUTER FLOW COMPLETE!")
print("=" * 60)
print(f"Budget Level: {flow.state.get('budget_level', 'N/A')}")
print(f"\nCampaign Plan:\n{flow.state.get('plan', 'N/A')}")

class NestedConditionsFlow(Flow):
    """Demonstrate nested or_() inside and_() for complex logic."""

    @start()
    def research_audience(self):
        """Research the target audience."""
        print("Researching target audience...")

        task = Task(
            description="Describe the key characteristics of a B2B SaaS buyer in the "
                        "project management space. Reply with a one-sentence audience summary.",
            expected_output="One sentence about the target audience.",
            agent=alice
        )
        crew = Crew(agents=[alice], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["audience"] = result.raw
        print(f"   Audience: {result.raw}")
        return result.raw

    @start()
    def draft_written(self):
        """Draft written content."""
        print("Drafting written content...")

        task = Task(
            description="Write a brief intro paragraph for a blog post about AI-driven "
                        "project management. Keep it to 2-3 sentences.",
            expected_output="A short blog intro paragraph.",
            agent=carlos
        )
        crew = Crew(agents=[carlos], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["written_draft"] = result.raw
        print(f"   Written draft: {result.raw}")
        return result.raw

    @start()
    def draft_video(self):
        """Draft video content outline."""
        print("Drafting video content outline...")
        self.state["video_draft"] = "Video outline: 60-second explainer on top 3 AI project management features"
        print(f"   Video draft: {self.state['video_draft']}")
        return self.state["video_draft"]

    @listen(and_(research_audience, or_(draft_written, draft_video)))
    def launch_campaign(self):
        """Only runs when audience research is done AND at least one content draft exists."""
        print(f"\nAll conditions met! Ready to launch!")
        print(f"   Audience: {self.state.get('audience', 'N/A')}")
        print(f"   Written: {self.state.get('written_draft', 'N/A')}")
        print(f"   Video: {self.state.get('video_draft', 'N/A')}")

        task = Task(
            description=f"Summarize a content campaign launch plan: "
                        f"Audience: {self.state.get('audience', 'N/A')}. "
                        f"Written content: {self.state.get('written_draft', 'N/A')}. "
                        f"Video content: {self.state.get('video_draft', 'N/A')}. "
                        f"Recommend the best launch sequence and give a 3-sentence campaign summary.",
            expected_output="A campaign summary with launch sequence recommendation.",
            agent=alice
        )
        crew = Crew(agents=[alice], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state["launch_summary"] = result.raw
        return result.raw

flow = NestedConditionsFlow()
result = flow.kickoff()

print("\n" + "=" * 60)
print("NESTED CONDITIONS FLOW COMPLETE!")
print("=" * 60)
print(f"\nLaunch Summary:\n{flow.state.get('launch_summary', 'N/A')}")

# Visualize any of our flows
flow = NestedConditionsFlow()
flow.plot(filename="nested_flow_diagram.html")

from pydantic import BaseModel
from typing import Optional


class CampaignState(BaseModel):
    """Typed state for our content planning flow."""
    topic: str = ""
    budget_level: str = ""
    weekly_budget: int = 0
    outline: str = ""
    approved: bool = False


class TypedStateFlow(Flow[CampaignState]):
    """Flow with Pydantic state - type-safe and validated!"""

    @start()
    def set_topic(self):
        """Set topic using typed state."""
        print("Setting topic...")

        task = Task(
            description="Pick a content topic for a startup founder audience that cares about "
                        "growth and productivity. Return just the topic name.",
            expected_output="A topic name.",
            agent=alice
        )
        crew = Crew(agents=[alice], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state.topic = result.raw
        self.state.budget_level = "lean"
        self.state.weekly_budget = 500

        print(f"   Topic: {self.state.topic}")
        print(f"   Weekly budget: ${self.state.weekly_budget}")
        return self.state.topic

    @listen(set_topic)
    def plan_content(self, topic):
        """Plan using typed state values."""
        print(f"\nPlanning content for topic: {self.state.topic}...")
        print(f"   Budget level: {self.state.budget_level}")
        print(f"   Weekly budget: ${self.state.weekly_budget}")

        task = Task(
            description=f"Create a 2-week content outline for the topic: {self.state.topic}. "
                        f"Weekly budget is ${self.state.weekly_budget}. "
                        f"Focus on high-ROI formats. Keep it brief.",
            expected_output="A brief 2-week content outline.",
            agent=carlos
        )
        crew = Crew(agents=[carlos], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state.outline = result.raw
        self.state.approved = True
        return result.raw

flow = TypedStateFlow()
result = flow.kickoff()

print("\n" + "=" * 60)
print("TYPED STATE FLOW COMPLETE!")
print("=" * 60)
print(f"Topic: {flow.state.topic}")
print(f"Budget: ${flow.state.weekly_budget}/week ({flow.state.budget_level})")
print(f"Approved: {flow.state.approved}")
print(f"\nOutline:\n{flow.state.outline}")


# ==============================================================
# Section: 12_files.ipynb - Files: Save Agent Output to Files
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew

alice = Agent(
    role="Content Strategist",
    goal="Pick the best content topic and explain why",
    backstory="Alice has 15 years of experience identifying high-impact content topics. "
             "She writes clear, compelling strategy briefs that inspire the whole team.",
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a detailed and realistic budget for the campaign",
    backstory="Bob is a financial wizard who creates clear, organized budget "
             "breakdowns. He always finds ways to save money without cutting corners.",
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Design an engaging week-by-week content outline",
    backstory="Carlos is a seasoned content producer who crafts detailed outlines "
             "with strong angles, narrative hooks, and must-cover talking points.",
    verbose=True
)

strategy_task = Task(
    description="Pick an excellent content topic for a B2B software company targeting "
                "product managers. Write a brief strategy brief about the topic "
                "including target audience, key messages, and why it is the right choice now.",
    expected_output="A strategy brief in markdown format with sections for topic, audience, "
                    "key messages, and rationale.",
    agent=alice,
    output_file="strategy.md"
)

budget_task = Task(
    description="Create a detailed budget breakdown for a 4-week content campaign for a team of 2. "
                "Include writing, design, distribution, tools, and a contingency fund. "
                "Use a table format.",
    expected_output="A budget breakdown in markdown format with a table of costs per category.",
    agent=bob,
    output_file="budget.md"
)

outline_task = Task(
    description="Design a 4-week content outline for the campaign. Include a content piece "
                "for each week with format, key talking points, and distribution channel. "
                "Mix formats: articles, social posts, and one hero piece.",
    expected_output="A week-by-week content outline in markdown format with formats and distribution tips.",
    agent=carlos,
    output_file="outline.md"
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[strategy_task, budget_task, outline_task],
    verbose=True
)

result = crew.kickoff()
print("\nCrew finished! Files have been saved.")

print("=" * 60)
print("CONTENT STRATEGY BRIEF (strategy.md)")
print("=" * 60)
print(open("strategy.md").read())

print("=" * 60)
print("BUDGET BREAKDOWN (budget.md)")
print("=" * 60)
print(open("budget.md").read())

print("=" * 60)
print("CONTENT OUTLINE (outline.md)")
print("=" * 60)
print(open("outline.md").read())


# ==============================================================
# Section: 13_training.ipynb - Training: Make Your Crew Better Over Time
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew

alice = Agent(
    role="Content Strategist",
    goal="Pick the best content topic based on client needs",
    backstory="Alice has 15 years of experience identifying high-impact content topics. "
             "She listens carefully to client goals and always delivers focused strategies.",
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create an accurate and detailed campaign budget",
    backstory="Bob is a financial wizard who creates crystal-clear budget breakdowns. "
             "He never misses a cost category.",
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Design an exciting and practical content outline",
    backstory="Carlos is a seasoned content producer who balances must-cover fundamentals "
             "with creative angles. His outlines are always realistic and engaging.",
    verbose=True
)

strategy_task = Task(
    description="Pick a content topic for a B2B tech company targeting "
                "engineering leads who value depth and data-driven insights. Total budget is $4,000.",
    expected_output="A topic recommendation with 3 reasons why it is the best choice.",
    agent=alice
)

budget_task = Task(
    description="Create a budget breakdown for a 4-week content campaign. "
                "The total budget is $4,000. Include all major expense categories.",
    expected_output="A detailed budget table with costs per category, totaling $4,000 or less.",
    agent=bob
)

outline_task = Task(
    description="Create a 4-week content outline focused on depth and data. "
                "Include specific article titles, key data points to cite, and recommended formats.",
    expected_output="A week-by-week outline with specific titles, data points, and format recommendations.",
    agent=carlos
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[strategy_task, budget_task, outline_task],
    verbose=True
)

try:
    crew.train(
        n_iterations=2,
        filename="training_data.pkl"
    )
    print("Training complete! Training data saved to training_data.pkl")
except Exception as e:
    print(f"Training stopped: {e}")
    print("\nNote: Training is interactive and requires human feedback.")
    print("Run this in a terminal (not a notebook) for the best experience.")


# ==============================================================
# Section: 14_reasoning.ipynb - Reasoning: Deep Thinking Agents
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "your-api-key-here"

from crewai import Agent, Task, Crew

# Alice gets reasoning mode - she's making the big strategic decision!
alice = Agent(
    role="Content Strategist",
    goal="Pick the absolute best content strategy by carefully weighing all client factors",
    backstory="Alice has 15 years of experience identifying high-impact content strategies. "
             "She carefully considers audience needs, competitive landscape, budget constraints, and "
             "client goals before making her recommendation.",
    reasoning=True,
    max_reasoning_attempts=3,
    verbose=True
)

# Bob and Carlos work normally
bob = Agent(
    role="Budget Analyst",
    goal="Create a detailed and realistic campaign budget",
    backstory="Bob is a financial wizard who creates thorough budget breakdowns. "
             "He accounts for every expense and always includes a safety margin.",
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Design a compelling and practical content outline",
    backstory="Carlos is a seasoned content producer who creates perfectly balanced outlines "
             "mixing educational depth, creative angles, and practical distribution advice.",
    verbose=True
)

# Alice's task is complex - she needs to weigh many factors
strategy_task = Task(
    description="A fintech startup needs a content strategy. Their audience is risk-averse "
                "CFOs (aged 45-60) who distrust marketing jargon. The company has limited brand "
                "awareness. Budget is $6,000 for 12 weeks. They haven't done content marketing before. "
                "Pick the best strategy considering all these constraints.",
    expected_output="A well-reasoned strategy recommendation with detailed explanation of why "
                    "it is the best fit, addressing each of the client's constraints.",
    agent=alice
)

budget_task = Task(
    description="Create a detailed budget for the 12-week content campaign for the fintech startup. "
                "Total budget is $6,000. Account for the trust-building approach "
                "(data-driven content, expert interviews, in-depth reports).",
    expected_output="A detailed budget breakdown with all categories, totaling $6,000 or less.",
    agent=bob
)

outline_task = Task(
    description="Create a 12-week content outline for the fintech startup. Keep it trust-building "
                "with no marketing hype. Focus on data, expert voices, and practical insights. "
                "Include accessible formats and clear calls to action.",
    expected_output="A week-by-week content outline with credibility-focused content and format recommendations.",
    agent=carlos
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[strategy_task, budget_task, outline_task],
    verbose=True
)

result = crew.kickoff()

print("\n" + "=" * 60)
print("CAMPAIGN PLAN COMPLETE")
print("=" * 60)
print(result.raw)


# ==============================================================
# Section: 15_testing.ipynb - Testing: Evaluate Your Crew's Performance
# ==============================================================

import os
os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

from crewai import Agent, Task, Crew

alice = Agent(
    role="Content Strategist",
    goal="Pick the best content topic based on client preferences",
    backstory="Alice has 15 years of experience identifying high-impact content topics. "
             "She always considers the client's audience, goals, and market positioning.",
    verbose=True
)

bob = Agent(
    role="Budget Analyst",
    goal="Create a precise and realistic campaign budget",
    backstory="Bob is a financial wizard who accounts for every expense. "
             "His budgets are detailed, realistic, and always include a safety margin.",
    verbose=True
)

carlos = Agent(
    role="Content Producer",
    goal="Design a fun and practical week-by-week content outline",
    backstory="Carlos is a seasoned content producer who creates perfectly paced outlines. "
             "He balances must-cover fundamentals with creative angles.",
    verbose=True
)

strategy_task = Task(
    description="Pick a content topic for a group of 4 marketing managers (all in their 30s) "
                "who want to grow their personal brand and generate leads. Budget is $2,000 per person.",
    expected_output="A topic recommendation with top 3 reasons why it is perfect for this audience.",
    agent=alice
)

budget_task = Task(
    description="Create a per-person budget for a 6-week content campaign. "
                "Budget cap is $2,000 per person. Include writing, design, distribution, and tooling.",
    expected_output="A budget breakdown per person with all major categories, staying under $2,000.",
    agent=bob
)

outline_task = Task(
    description="Create a 6-week content outline for the marketing managers. Mix educational articles, "
                "social proof posts, and thought leadership pieces. Include specific content titles.",
    expected_output="A week-by-week content outline with content pieces and distribution recommendations.",
    agent=carlos
)

crew = Crew(
    agents=[alice, bob, carlos],
    tasks=[strategy_task, budget_task, outline_task],
    verbose=True
)

try:
    crew.test(
        n_iterations=2,
        eval_llm="gpt-4o"
    )
    print("\nTesting complete! Review the scores above.")
except Exception as e:
    print(f"Testing stopped: {e}")
    print("\nNote: Testing requires a valid API key and makes multiple API calls.")
    print("Make sure your OPENAI_API_KEY is set correctly.")
