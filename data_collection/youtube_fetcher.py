import pandas as pd
from tqdm import tqdm
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from config import SEARCH_QUERY, MAX_VIDEOS, MIN_VIEWS, MAX_KEPT_VIDEOS

def _get_transcript(video_id: str) -> str:
    try:
        ytt = YouTubeTranscriptApi()
        fetched = ytt.fetch(video_id)
        # v1.x returns a FetchedTranscript object — iterate its snippets
        return " ".join(snippet.text for snippet in fetched)
    except Exception:
        try:
            # fallback: try old-style static method
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
            return " ".join(entry["text"] for entry in transcript)
        except Exception:
            return ""

def fetch_videos_with_transcripts() -> pd.DataFrame:
    print(f"\n🔍 Searching YouTube for: '{SEARCH_QUERY}' (up to {MAX_VIDEOS} results)...")
    ydl_opts = {"quiet": True, "no_warnings": True, "extract_flat": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"ytsearch{MAX_VIDEOS}:{SEARCH_QUERY}", download=False)
    rows = []
    for item in (info.get("entries") or []):
        if not item:
            continue
        video_id = item.get("id", "")
        rows.append({
            "title":    item.get("title", ""),
            "duration": item.get("duration_string", str(item.get("duration", ""))),
            "views":    int(item.get("view_count") or 0),
            "channel":  item.get("uploader", item.get("channel", "")),
            "url":      f"https://www.youtube.com/watch?v={video_id}",
            "video_id": video_id,
        })
    df = pd.DataFrame(rows)
    before = len(df)
    df = df[df["views"] >= MIN_VIEWS].head(MAX_KEPT_VIDEOS).reset_index(drop=True)
    print(f"✅ Kept {len(df)}/{before} videos (≥ {MIN_VIEWS:,} views)")
    print(f"\n📄 Fetching transcripts for {len(df)} videos...")
    transcripts = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Transcripts"):
        text = _get_transcript(row["video_id"]) if row["video_id"] else ""
        transcripts.append(text)
        if text:
            tqdm.write(f"   ✓ {row['title'][:60]}")
        else:
            tqdm.write(f"   ✗ No transcript: {row['title'][:60]}")
    df["transcript"] = transcripts
    df = df[df["transcript"].str.len() > 100].reset_index(drop=True)
    print(f"✅ {len(df)} videos with usable transcripts")
    return df
