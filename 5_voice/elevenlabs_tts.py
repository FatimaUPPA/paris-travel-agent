"""
5_voice/elevenlabs_tts.py

Converts the final travel guide text to speech using ElevenLabs.
Saves an MP3 file locally.
"""

import os
import re
from elevenlabs.client import ElevenLabs
from elevenlabs import save

from config import (
    ELEVENLABS_API_KEY,
    ELEVENLABS_VOICE_ID,
    OUTPUT_AUDIO_PATH,
    CITY,
)


def markdown_to_speech_text(markdown: str) -> str:
    """
    Strip Markdown formatting so ElevenLabs reads clean prose.
    Keeps sentence structure intact for natural-sounding speech.
    """
    text = markdown
    # Remove headings markers but keep the text
    text = re.sub(r"#{1,6}\s*", "", text)
    # Remove bold/italic
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    text = re.sub(r"_{1,2}([^_]+)_{1,2}", r"\1", text)
    # Convert bullet points to natural speech pauses
    text = re.sub(r"^\s*[-*•]\s+", "  ", text, flags=re.MULTILINE)
    # Remove links
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_to_speech(text: str, output_path: str = OUTPUT_AUDIO_PATH) -> str:
    """
    Convert text to speech and save as an MP3.

    Args:
        text:        The text to convert (plain or Markdown).
        output_path: Where to save the MP3.

    Returns:
        Absolute path to the saved audio file.
    """
    if not ELEVENLABS_API_KEY:
        raise ValueError(
            "ELEVENLABS_API_KEY is not set. "
            "Add it to your .env file: ELEVENLABS_API_KEY=your_key_here"
        )

    # Clean up Markdown formatting
    clean_text = markdown_to_speech_text(text)

    # ElevenLabs has a 5,000-char limit per request on the free tier
    # Split into chunks if needed
    max_chars = 4_500
    if len(clean_text) <= max_chars:
        chunks = [clean_text]
    else:
        chunks = _split_text(clean_text, max_chars)

    print(f"\n🎙️  Converting guide to speech ({len(chunks)} chunk(s))...")

    client = ElevenLabs(api_key=ELEVENLABS_API_KEY)

    # Generate audio for each chunk and concatenate bytes
    all_audio = b""
    for i, chunk in enumerate(chunks, 1):
        print(f"   Chunk {i}/{len(chunks)} ({len(chunk)} chars)...")
        audio_gen = client.text_to_speech.convert(
            text=chunk,
            voice_id=ELEVENLABS_VOICE_ID,
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )
        # audio_gen is a generator of bytes
        for audio_bytes in audio_gen:
            all_audio += audio_bytes

    # Save to file
    abs_path = os.path.abspath(output_path)
    with open(abs_path, "wb") as f:
        f.write(all_audio)

    print(f"✅ Audio saved → {abs_path}")
    return abs_path


def _split_text(text: str, max_chars: int) -> list[str]:
    """Split text at sentence boundaries to stay under max_chars."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= max_chars:
            current += (" " if current else "") + sentence
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


if __name__ == "__main__":
    sample = f"""
# 🗼 First-Timer's Guide to {CITY}

## How do I get around Paris?
The Paris Métro is your best friend. It covers all major attractions,
runs until 1 AM on weekdays and 2 AM on weekends, and a single ticket
costs around €1.90. Buy a carnet (pack of 10) to save money.
"""
    path = text_to_speech(sample)
    print(f"Audio file: {path}")
