from crewai import Agent, Task, Crew, Process
from langchain_ollama import OllamaLLM
from config import CITY, OLLAMA_MODEL, OLLAMA_BASE_URL, NUM_QUESTIONS

def build_crew_and_run(qa_results: list[dict]) -> str:
    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
    )

    qa_text = "\n\n".join(
        f"**Q{i}: {item['question']}**\n{item['answer']}"
        for i, item in enumerate(qa_results, 1)
    )

    travel_expert = Agent(
        role="Senior Travel Expert",
        goal=f"Provide accurate, practical travel advice for first-time visitors to {CITY}.",
        backstory=f"You are a seasoned travel journalist who has lived in {CITY} for 10 years.",
        llm=llm,
        verbose=True,
    )

    content_summarizer = Agent(
        role="Travel Content Summarizer",
        goal="Condense Q&A answers into a concise well-structured Markdown travel guide.",
        backstory="You are a professional editor specialising in travel content.",
        llm=llm,
        verbose=True,
    )

    content_reviewer = Agent(
        role="Travel Content Reviewer",
        goal="Ensure the travel guide is accurate, readable, and useful for first-time visitors.",
        backstory="You are a meticulous fact-checker with 15 years in travel publishing.",
        llm=llm,
        verbose=True,
    )

    task_expert = Task(
        description=(
            f"Review this Q&A about {CITY} and enrich each answer with practical tips. "
            f"Keep each answer under 100 words.\n\n{qa_text}"
        ),
        expected_output=f"Enriched Q&A list covering the top {NUM_QUESTIONS} questions about {CITY}.",
        agent=travel_expert,
    )

    task_summarize = Task(
        description=(
            f"Format the enriched Q&A into a clean Markdown travel guide titled "
            f"'First-Timer's Guide to {CITY}'. Use ## headings and bullet points."
        ),
        expected_output=f"Complete Markdown travel guide with {NUM_QUESTIONS} sections.",
        agent=content_summarizer,
    )

    task_review = Task(
        description=(
            "Review the Markdown travel guide. Fix errors, improve phrasing, "
            "and return the final polished guide."
        ),
        expected_output="Final publication-ready Markdown travel guide.",
        agent=content_reviewer,
    )

    crew = Crew(
        agents=[travel_expert, content_summarizer, content_reviewer],
        tasks=[task_expert, task_summarize, task_review],
        process=Process.sequential,
        verbose=True,
    )

    print(f"\nLaunching CrewAI pipeline for {CITY} travel guide...\n")
    result = crew.kickoff()
    return str(result)
