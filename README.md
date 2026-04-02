# 🗼 Paris Travel AI Agent

A full talking multi-agent pipeline that answers first-time traveler questions about any city using YouTube transcripts as its knowledge base.

Built with **CrewAI · LangChain · Ollama / Llama 3 · Facebook DPR · FAISS · ElevenLabs**.

---

## 🎯 What it does

1. **Searches YouTube** for travel guide videos about your target city
2. **Extracts transcripts** and indexes them with Facebook DPR + FAISS
3. **Retrieves the most relevant passages** for each traveler question (Dense Passage Retrieval)
4. **Generates & answers questions** locally with Llama 3 via Ollama
5. **Polishes the guide** through a 3-agent CrewAI pipeline (Expert → Summarizer → Reviewer)
6. **Converts the final guide to speech** as an MP3 via ElevenLabs

Output: a written Markdown travel guide + a narrated MP3 audio file.

---

## 📁 Project Structure

```
paris_travel_agent/
├── config.py                        # All settings — change city here
├── run.py                           # Main entry point
├── requirements.txt
├── .env.example                     # API key template
│
├── data_collection/
│   └── youtube_fetcher.py           # YouTube search + transcript extraction
├── retrieval/
│   └── dpr_retriever.py             # DPR encoding + FAISS index
├── llm/
│   └── llama_agent.py               # Llama 3 question generation & answering
├── crew/
│   └── crew_agents.py               # CrewAI multi-agent pipeline
└── voice/
    └── elevenlabs_tts.py            # ElevenLabs text-to-speech
```

---

## ⚙️ Requirements

- Python 3.12+
- [Ollama](https://ollama.com) with `llama3` pulled locally
- [ElevenLabs](https://elevenlabs.io) free account (10,000 chars/month via API)
- ~5 GB disk space (Llama 3 model + DPR models)

---

## 🚀 Setup

### 1. Create a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install Ollama and pull Llama 3
```bash
# Download Ollama from https://ollama.com, then:
ollama pull llama3       # ~4.7 GB download
ollama serve             # keep running in a separate terminal
                         # (if you get "address already in use", Ollama is already running — that's fine)
```

### 4. Configure your API key
```bash
cp .env.example .env
nano .env
```

Add your ElevenLabs API key (get it at https://elevenlabs.io → profile → API Keys):
```
ELEVENLABS_API_KEY=sk_your_real_key_here
OLLAMA_BASE_URL=http://localhost:11434
```

> ⚠️ **ElevenLabs note:** Make sure your API key has TTS permissions enabled, and use a `premade` voice ID — library voices require a paid plan. To list voices available on your account:
> ```bash
> python3 -c "
> from elevenlabs.client import ElevenLabs; import os; from dotenv import load_dotenv
> load_dotenv()
> client = ElevenLabs(api_key=os.getenv('ELEVENLABS_API_KEY'))
> for v in client.voices.get_all().voices:
>     print(v.voice_id, '|', v.name, '|', v.category)
> "
> ```

### 5. Run the pipeline
```bash
python run.py
```

---

## 🎛️ Customize for any city

Edit `config.py`:
```python
CITY = "Rome"           # Change to any city
MAX_VIDEOS = 20         # How many YouTube videos to search
MIN_VIEWS = 10_000      # Minimum view count filter
TOP_K = 3               # Number of DPR passages retrieved per question
NUM_QUESTIONS = 10      # Number of traveler questions to generate
ELEVENLABS_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"  # Voice for TTS
```

Then clear the cache and re-run:
```bash
rm -rf cache/*
python run.py
```

---

## 📤 Output files

| File | Description |
|---|---|
| `cache/transcripts.json` | Fetched YouTube video metadata + transcripts |
| `cache/qa_results.json` | Generated questions + Llama 3 answers |
| `cache/final_guide.txt` | Polished Markdown guide from CrewAI |
| `paris_travel_guide.mp3` | Narrated audio guide |

Each step is cached — if the pipeline crashes, re-running resumes from where it left off.

---

## ⚠️ Known issues & fixes

| Issue | Fix |
|---|---|
| `youtubesearchpython` TypeError with httpx | Use `yt-dlp` instead (already in requirements) |
| `youtube-transcript-api` returns 0 transcripts | Run `pip install --upgrade youtube-transcript-api` |
| `ollama serve` → address already in use | Ollama is already running — ignore this |
| CrewAI telemetry timeout error | Non-critical, pipeline continues normally |
| ElevenLabs `paid_plan_required` | Switch to a `premade` voice ID in `config.py` |
| No audio player on Linux server | `sudo apt install mpg123` then `mpg123 file.mp3` |

---

## 🔑 API Keys

| Service | Required | Free tier | Where to get |
|---|---|---|---|
| ElevenLabs | ✅ Yes | 10,000 chars/month | https://elevenlabs.io → API Keys |
| Ollama / Llama 3 | ✅ Yes | 100% free, runs locally | https://ollama.com |
| Hugging Face | ❌ No | Models download automatically | — |

---

## 📦 Tech stack

| Component | Technology |
|---|---|
| YouTube data | `yt-dlp` + `youtube-transcript-api` |
| Semantic retrieval | Facebook DPR + FAISS (Hugging Face) |
| LLM | Llama 3 via Ollama (local, no API cost) |
| Multi-agent orchestration | CrewAI + LangChain Ollama |
| Text-to-speech | ElevenLabs |

---

## 📄 License

MIT