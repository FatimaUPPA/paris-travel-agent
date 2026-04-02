"""
config.py — Central configuration for the Paris Travel AI Agent.
Edit this file to customize the pipeline for any city.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── City ────────────────────────────────────────────────────────────────────
CITY = "Paris"
SEARCH_QUERY = f"travel guide {CITY} first time visitors"

# ─── YouTube collection ───────────────────────────────────────────────────────
MAX_VIDEOS        = 20       # How many videos to search
MIN_VIEWS         = 10_000   # Minimum views to keep a video
MAX_KEPT_VIDEOS   = 16       # Hard cap after filtering

# ─── DPR retrieval ────────────────────────────────────────────────────────────
TOP_K             = 3        # Number of top passages to retrieve per question

# DPR model names (Facebook DPR, via Hugging Face)
DPR_QUESTION_MODEL  = "facebook/dpr-question_encoder-single-nq-base"
DPR_CONTEXT_MODEL   = "facebook/dpr-ctx_encoder-single-nq-base"

# Max token length for passage encoding
PASSAGE_MAX_LENGTH  = 512

# ─── Ollama / Llama 3 ─────────────────────────────────────────────────────────
OLLAMA_MODEL      = "llama3"
OLLAMA_BASE_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ─── CrewAI ───────────────────────────────────────────────────────────────────
NUM_QUESTIONS     = 10       # How many traveler questions to generate

# ─── ElevenLabs TTS ───────────────────────────────────────────────────────────
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
# Default voice: "Rachel" — browse voices at https://elevenlabs.io/voice-library
ELEVENLABS_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"  # George — free tier API voice
OUTPUT_AUDIO_PATH   = "paris_travel_guide.mp3"
