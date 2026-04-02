"""
run.py — Main entry point for the Paris Travel AI Agent.

Full pipeline:
  Step 1 │ Fetch YouTube transcripts
  Step 2 │ Build DPR + FAISS index
  Step 3 │ Generate questions & answers with Llama 3
  Step 4 │ Polish with CrewAI multi-agent review
  Step 5 │ Convert to speech with ElevenLabs
"""

import sys
import json
from pathlib import Path

# ── Make sub-packages importable ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from config import CITY, OUTPUT_AUDIO_PATH

from data_collection.youtube_fetcher import fetch_videos_with_transcripts
from retrieval.dpr_retriever           import DPRRetriever
from llm.llama_agent                   import generate_traveler_questions, answer_all_questions
from crew.crew_agents                  import build_crew_and_run
from voice.elevenlabs_tts              import text_to_speech


CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)


def save_json(data, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ─── Pipeline steps ────────────────────────────────────────────────────────────

def step1_fetch_transcripts():
    cache = CACHE_DIR / "transcripts.json"
    if cache.exists():
        print("📂 Loading cached transcripts...")
        import pandas as pd
        return pd.read_json(cache)
    df = fetch_videos_with_transcripts()
    df.to_json(cache, orient="records", force_ascii=False, indent=2)
    return df


def step2_build_index(df):
    retriever = DPRRetriever()
    retriever.build_index(df)
    return retriever


def step3_qa(retriever):
    cache = CACHE_DIR / "qa_results.json"
    if cache.exists():
        print("📂 Loading cached Q&A results...")
        return load_json(cache)
    questions  = generate_traveler_questions()
    qa_results = answer_all_questions(questions, retriever)
    save_json(qa_results, cache)
    return qa_results


def step4_crew(qa_results):
    cache = CACHE_DIR / "final_guide.txt"
    if cache.exists():
        print("📂 Loading cached CrewAI guide...")
        return cache.read_text(encoding="utf-8")
    guide = build_crew_and_run(qa_results)
    cache.write_text(guide, encoding="utf-8")
    return guide


def step5_voice(guide_text):
    path = text_to_speech(guide_text, OUTPUT_AUDIO_PATH)
    return path


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(f"  🗼  Paris Travel AI Agent  —  City: {CITY}")
    print("=" * 60)

    # ── Step 1: YouTube ──────────────────────────────────────────────────────
    print("\n── Step 1/5 · Fetching YouTube transcripts ──")
    df = step1_fetch_transcripts()
    print(f"   → {len(df)} videos ready")

    # ── Step 2: DPR index ────────────────────────────────────────────────────
    print("\n── Step 2/5 · Building DPR + FAISS index ──")
    retriever = step2_build_index(df)

    # ── Step 3: Llama 3 Q&A ─────────────────────────────────────────────────
    print("\n── Step 3/5 · Generating & answering questions with Llama 3 ──")
    qa_results = step3_qa(retriever)
    print(f"   → {len(qa_results)} Q&A pairs ready")

    # ── Step 4: CrewAI review ────────────────────────────────────────────────
    print("\n── Step 4/5 · CrewAI multi-agent polish ──")
    guide = step4_crew(qa_results)
    print("\n📖 Final guide preview (first 500 chars):")
    print(guide[:500], "...\n")

    # ── Step 5: ElevenLabs TTS ───────────────────────────────────────────────
    print("\n── Step 5/5 · Text-to-speech with ElevenLabs ──")
    audio_path = step5_voice(guide)

    print("\n" + "=" * 60)
    print(f"✅  Pipeline complete!")
    print(f"   📄 Guide  → cache/final_guide.txt")
    print(f"   🎧 Audio  → {audio_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
