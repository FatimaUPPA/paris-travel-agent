# 🗼 Paris Travel AI Agent

A full talking multi-agent pipeline that answers first-time traveler questions about Paris using:
- **YouTube** transcripts as data source
- **DPR + FAISS** for smart passage retrieval
- **Ollama / Llama 3** for answer generation
- **CrewAI** for multi-agent review
- **ElevenLabs** for text-to-speech output

---

## 📁 Project Structure

```
paris_travel_agent/
├── README.md
├── requirements.txt
├── .env.example
├── config.py                  # All settings in one place
├── run.py                     # Main entry point
│
├── 1_data_collection/
│   └── youtube_fetcher.py     # Search + fetch transcripts
│
├── 2_retrieval/
│   └── dpr_retriever.py       # DPR encoder + FAISS index
│
├── 3_llm/
│   └── llama_agent.py         # Ollama / Llama 3 Q&A
│
├── 4_crew/
│   └── crew_agents.py         # CrewAI multi-agent pipeline
│
└── 5_voice/
    └── elevenlabs_tts.py      # ElevenLabs text-to-speech
```

---

## ⚙️ Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Install and start Ollama
```bash
# Download from https://ollama.com
ollama pull llama3
ollama serve   # keep this running in a terminal
```

### 3. Configure environment
```bash
cp .env.example .env
# Edit .env and add your ElevenLabs API key
```

### 4. Run the full pipeline
```bash
python run.py
```

---

## 🔑 API Keys Required

| Service | Where to get it | Free tier |
|---|---|---|
| ElevenLabs | https://elevenlabs.io → Profile → API Key | 10,000 chars/month |

Ollama + Llama 3 run **100% locally** — no OpenAI key needed.

---

## 🎛️ Customize

Edit `config.py` to change:
- City (replace `Paris` with any city)
- Number of YouTube videos to fetch
- Minimum view count filter
- Number of top passages to retrieve (top_k)
- Voice ID for ElevenLabs
