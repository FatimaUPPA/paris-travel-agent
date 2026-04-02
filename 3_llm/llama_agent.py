"""
3_llm/llama_agent.py

Uses Ollama (local Llama 3) to:
  1. Generate top traveler questions about Paris.
  2. Answer each question using DPR-retrieved passages as context.
"""

import ollama
from config import CITY, OLLAMA_MODEL, NUM_QUESTIONS


# ─── Question generation ───────────────────────────────────────────────────────

def generate_traveler_questions() -> list[str]:
    """
    Ask Llama 3 to produce the top N questions a first-time visitor
    to CITY would ask. Returns a clean list of questions.
    """
    prompt = (
        f"You are a travel expert. Generate exactly {NUM_QUESTIONS} questions "
        f"that a first-time traveler visiting {CITY} would most want answered. "
        f"Output ONLY the numbered questions, one per line, with no extra commentary."
    )

    print(f"\n💬 Asking Llama 3 to generate {NUM_QUESTIONS} traveler questions...")
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response["message"]["content"]

    # Parse numbered list
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    questions = []
    for line in lines:
        # Strip leading "1.", "1)", etc.
        clean = line.lstrip("0123456789.)- ").strip()
        if clean and "?" in clean:
            questions.append(clean)
        elif clean:
            questions.append(clean)

    questions = questions[:NUM_QUESTIONS]
    print(f"✅ Generated {len(questions)} questions.")
    return questions


# ─── Answer generation ─────────────────────────────────────────────────────────

def answer_question(question: str, passages: list[dict]) -> str:
    """
    Answer a single question using the retrieved DPR passages as context.

    Args:
        question: The traveler question string.
        passages: List of dicts with keys 'title', 'passage', 'score'
                  (from DPRRetriever.retrieve()).

    Returns:
        A concise, helpful answer string.
    """
    context_blocks = []
    for i, p in enumerate(passages, 1):
        context_blocks.append(
            f"[Source {i}: {p['title']}]\n{p['passage'][:600]}"
        )
    context = "\n\n".join(context_blocks)

    prompt = (
        f"You are a knowledgeable and friendly travel guide for {CITY}.\n\n"
        f"Use ONLY the context below to answer the traveler's question. "
        f"If the context doesn't contain the answer, say so honestly.\n\n"
        f"### Context\n{context}\n\n"
        f"### Question\n{question}\n\n"
        f"### Answer (2–4 sentences, practical and specific):"
    )

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"].strip()


# ─── Batch Q&A ─────────────────────────────────────────────────────────────────

def answer_all_questions(
    questions: list[str],
    retriever,           # DPRRetriever instance
) -> list[dict]:
    """
    For each question, retrieve relevant passages then generate an answer.

    Returns:
        List of dicts with keys: question, answer, sources.
    """
    results = []
    print(f"\n🧠 Answering {len(questions)} questions with Llama 3...")
    for i, question in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {question}")
        passages = retriever.retrieve(question)
        answer   = answer_question(question, passages)
        results.append({
            "question": question,
            "answer":   answer,
            "sources":  [p["title"] for p in passages],
        })
    print("✅ All questions answered.")
    return results


if __name__ == "__main__":
    questions = generate_traveler_questions()
    for i, q in enumerate(questions, 1):
        print(f"{i}. {q}")
