"""
1_data_collection/youtube_fetcher.py

Searches YouTube for travel guide videos about the target city,
filters by minimum views, and extracts transcripts.
"""

import re
import pandas as pd
from tqdm import tqdm
from youtubesearchpython import VideosSearch
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled

from config import CITY, SEARCH_QUERY, MAX_VIDEOS, MIN_VIEWS, MAX_KEPT_VIDEOS


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _parse_views(view_str: str) -> int:
    """Convert YouTube view strings like '1.2M views' → int."""
    if not view_str:
        return 0
    view_str = view_str.lower().replace("views", "").replace(",", "").strip()
    try:
        if "m" in view_str:
            return int(float(view_str.replace("m", "")) * 1_000_000)
        if "k" in view_str:
            return int(float(view_str.replace("k", "")) * 1_000)
        return int(float(view_str))
    except ValueError:
        return 0


def _extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from a URL."""
    match = re.search(r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})", url)
    return match.group(1) if match else None


def _get_transcript(video_id: str) -> str:
    """Fetch and join transcript text for a video ID."""
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        return " ".join(entry["text"] for entry in transcript)
    except NoTranscriptFound:
        return ""
    except TranscriptsDisabled:
        return ""
    except Exception:
        return ""


# ─── Main function ─────────────────────────────────────────────────────────────

def fetch_videos_with_transcripts() -> pd.DataFrame:
    """
    Search YouTube for travel videos, filter by views, and retrieve transcripts.

    Returns:
        DataFrame with columns: title, duration, views, channel, url, video_id, transcript
    """
    print(f"\n🔍 Searching YouTube for: '{SEARCH_QUERY}' (up to {MAX_VIDEOS} results)...")

    search = VideosSearch(SEARCH_QUERY, limit=MAX_VIDEOS)
    results = search.result().get("result", [])

    rows = []
    for item in results:
        title    = item.get("title", "")
        duration = item.get("duration", "")
        views    = _parse_views(item.get("viewCount", {}).get("text", "0"))
        channel  = item.get("channel", {}).get("name", "")
        url      = item.get("link", "")
        rows.append({
            "title":    title,
            "duration": duration,
            "views":    views,
            "channel":  channel,
            "url":      url,
        })

    df = pd.DataFrame(rows)

    # Filter by minimum views
    before = len(df)
    df = df[df["views"] >= MIN_VIEWS].head(MAX_KEPT_VIDEOS).reset_index(drop=True)
    print(f"✅ Kept {len(df)}/{before} videos (≥ {MIN_VIEWS:,} views)")

    # Extract video IDs
    df["video_id"] = df["url"].apply(_extract_video_id)

    # Fetch transcripts
    print(f"\n📄 Fetching transcripts for {len(df)} videos...")
    transcripts = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Transcripts"):
        vid_id = row["video_id"]
        text   = _get_transcript(vid_id) if vid_id else ""
        transcripts.append(text)

    df["transcript"] = transcripts

    # Keep only videos that have a transcript
    df = df[df["transcript"].str.len() > 100].reset_index(drop=True)
    print(f"✅ {len(df)} videos with usable transcripts")

    return df


if __name__ == "__main__":
    df = fetch_videos_with_transcripts()
    print(df[["title", "views", "channel"]].to_string(index=False))
