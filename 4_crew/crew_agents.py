"""
4_crew/crew_agents.py

CrewAI multi-agent pipeline with three agents:
  • Travel Expert      — generates & answers traveler questions
  • Content Summarizer — condenses answers into a clean guide
  • Content Reviewer   — checks accuracy, tone, and readability

The process is sequential: each agent's output feeds the next.
"""

from crewai import Agent, Task, Crew, Process, LLM
from config import CITY, OLLAMA_MODEL, OLLAMA_BASE_URL, NUM_QUESTIONS


def build_crew_and_run(qa_results: list[dict]) -> str:
    """
    Run the CrewAI pipeline on the Q&A results produced by Llama 3.

    Args:
        qa_results: List of dicts with 'question' and 'answer' keys.

    Returns:
        Final polished travel guide as a Markdown string.
    """

    # ── Local Llama 3 via Ollama ─────────────────────────────────────────────
    llm = LLM(
        model=f"ollama/{OLLAMA_MODEL}",
        base_url=OLLAMA_BASE_URL,
    )

    # ── Format the Q&A as input context ─────────────────────────────────────
    qa_text = "\n\n".join(
        f"**Q{i}: {item['question']}**\n{item['answer']}"
        for i, item in enumerate(qa_results, 1)
    )

    # ── Define agents ────────────────────────────────────────────────────────

    travel_expert = Agent(
        role="Senior Travel Expert",
        goal=(
            f"Provide accurate, practical, and engaging travel advice "
            f"for first-time visitors to {CITY}."
        ),
        backstory=(
            f"You are a seasoned travel journalist who has lived in {CITY} "
            f"for 10 years and written guides for Lonely Planet and Condé Nast. "
            f"You know every neighbourhood, hidden gem, and common tourist pitfall."
        ),
        llm=llm,
        verbose=True,
    )

    content_summarizer = Agent(
        role="Travel Content Summarizer",
        goal=(
            "Condense lengthy Q&A answers into a concise, well-structured "
            "Markdown travel guide that is easy to skim."
        ),
        backstory=(
            "You are a professional editor who specialises in travel content. "
            "You transform raw information into clean, scannable documents "
            "with clear headings, bullet points, and practical tips."
        ),
        llm=llm,
        verbose=True,
    )

    content_reviewer = Agent(
        role="Travel Content Reviewer",
        goal=(
            "Ensure the travel guide is accurate, readable, culturally sensitive, "
            "and genuinely useful for first-time visitors."
        ),
        backstory=(
            "You are a meticulous fact-checker and copy editor with 15 years of "
            "experience in travel publishing. You catch errors, improve clarity, "
            "and make sure every tip is actionable."
        ),
        llm=llm,
        verbose=True,
    )

    # ── Define tasks ─────────────────────────────────────────────────────────

    task_expert = Task(
        description=(
            f"Review the following Q&A about {CITY} and enrich each answer "
            f"with any additional practical tips you know as a travel expert. "
            f"Keep each answer under 100 words.\n\n{qa_text}"
        ),
        expected_output=(
            f"An enriched Q&A list covering the top {NUM_QUESTIONS} questions "
            f"about visiting {CITY}, each answer under 100 words."
        ),
        agent=travel_expert,
    )

    task_summarize = Task(
        description=(
            f"Take the enriched Q&A and format it into a clean Markdown travel guide "
            f"titled '🗼 First-Timer's Guide to {CITY}'. "
            f"Use ## headings for each question, bullet points for key tips, "
            f"and a short introduction paragraph."
        ),
        expected_output=(
            "A complete Markdown travel guide with title, introduction, "
            f"and {NUM_QUESTIONS} sections — one per question."
        ),
        agent=content_summarizer,
    )

    task_review = Task(
        description=(
            "Review the Markdown travel guide produced by the summarizer. "
            "Fix any factual errors, improve awkward phrasing, ensure all tips "
            "are practical, and confirm the Markdown formatting is clean. "
            "Return the final, polished guide."
        ),
        expected_output=(
            "A final, publication-ready Markdown travel guide that is accurate, "
            "engaging, and easy to read."
        ),
        agent=content_reviewer,
    )

    # ── Assemble and run the crew ────────────────────────────────────────────
    crew = Crew(
        agents=[travel_expert, content_summarizer, content_reviewer],
        tasks=[task_expert, task_summarize, task_review],
        process=Process.sequential,
        verbose=True,
    )

    print(f"\n🚀 Launching CrewAI pipeline for {CITY} travel guide...")
    print("   (This may take 10–30 minutes with local Llama 3 — grab a coffee ☕)\n")

    result = crew.kickoff()
    return str(result)


if __name__ == "__main__":
    # Quick test with dummy data
    dummy_qa = [
        {"question": "What are the must-see attractions in Paris?",
         "answer": "The Eiffel Tower, Louvre, and Notre-Dame are essential visits."},
        {"question": "How do I get around Paris?",
         "answer": "The Metro is fast, affordable, and covers the whole city."},
    ]
    output = build_crew_and_run(dummy_qa)
    print(output)
