"""
2_retrieval/dpr_retriever.py

Dense Passage Retrieval (DPR) using Facebook DPR models from Hugging Face.
Encodes all video transcripts into a FAISS index, then retrieves
the most relevant passages for any given question.
"""

import numpy as np
import faiss
import torch
import pandas as pd
from transformers import (
    DPRQuestionEncoder, DPRQuestionEncoderTokenizer,
    DPRContextEncoder,  DPRContextEncoderTokenizer,
)

from config import (
    DPR_QUESTION_MODEL, DPR_CONTEXT_MODEL,
    PASSAGE_MAX_LENGTH, TOP_K,
)


class DPRRetriever:
    """
    Encodes video transcripts with Facebook DPR and builds a FAISS index
    for fast similarity search.
    """

    def __init__(self):
        print("\n🤖 Loading DPR models (first run downloads ~800 MB from Hugging Face)...")

        # Question encoder
        self.q_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(DPR_QUESTION_MODEL)
        self.q_encoder   = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL)
        self.q_encoder.eval()

        # Passage (context) encoder
        self.p_tokenizer = DPRContextEncoderTokenizer.from_pretrained(DPR_CONTEXT_MODEL)
        self.p_encoder   = DPRContextEncoder.from_pretrained(DPR_CONTEXT_MODEL)
        self.p_encoder.eval()

        self.index      = None   # FAISS index
        self.passages   = []     # List of (title, text) tuples
        print("✅ DPR models loaded.")

    # ── Encode all passages ──────────────────────────────────────────────────

    def build_index(self, df: pd.DataFrame) -> None:
        """
        Encode all transcripts and build a FAISS flat index.

        Args:
            df: DataFrame with at least 'title' and 'transcript' columns.
        """
        print(f"\n📦 Encoding {len(df)} transcripts into FAISS index...")
        self.passages = list(zip(df["title"].tolist(), df["transcript"].tolist()))

        embeddings = []
        for title, transcript in self.passages:
            # Chunk long transcripts — DPR works better with ≤512 tokens
            chunks = self._chunk_text(transcript, max_chars=1800)
            for chunk in chunks:
                emb = self._encode_passage(chunk)
                embeddings.append((title, chunk, emb))

        # Store chunk metadata separately for retrieval
        self._chunks = [(t, c) for t, c, _ in embeddings]
        vectors = np.vstack([e for _, _, e in embeddings]).astype("float32")

        # Build FAISS flat L2 index
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product = cosine on normalized vecs
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        print(f"✅ FAISS index built — {self.index.ntotal} passage chunks indexed.")

    # ── Query ────────────────────────────────────────────────────────────────

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[dict]:
        """
        Retrieve the most relevant passage chunks for a question.

        Args:
            question: Natural-language question string.
            top_k:    Number of results to return.

        Returns:
            List of dicts with keys: title, passage, score.
        """
        if self.index is None:
            raise RuntimeError("Call build_index() before retrieve().")

        q_emb = self._encode_question(question).astype("float32")
        faiss.normalize_L2(q_emb)

        distances, indices = self.index.search(q_emb, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            title, passage = self._chunks[idx]
            results.append({
                "title":   title,
                "passage": passage,
                "score":   float(dist),
            })
        return results

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _encode_question(self, text: str) -> np.ndarray:
        with torch.no_grad():
            inputs = self.q_tokenizer(
                text, return_tensors="pt",
                max_length=64, truncation=True, padding=True,
            )
            return self.q_encoder(**inputs).pooler_output.numpy()

    def _encode_passage(self, text: str) -> np.ndarray:
        with torch.no_grad():
            inputs = self.p_tokenizer(
                text, return_tensors="pt",
                max_length=PASSAGE_MAX_LENGTH, truncation=True, padding=True,
            )
            return self.p_encoder(**inputs).pooler_output.numpy()

    @staticmethod
    def _chunk_text(text: str, max_chars: int = 1800) -> list[str]:
        """Split text into overlapping chunks of ~max_chars characters."""
        words  = text.split()
        chunks = []
        current = []
        current_len = 0
        for word in words:
            current.append(word)
            current_len += len(word) + 1
            if current_len >= max_chars:
                chunks.append(" ".join(current))
                # 20 % overlap
                overlap = int(len(current) * 0.2)
                current = current[-overlap:]
                current_len = sum(len(w) + 1 for w in current)
        if current:
            chunks.append(" ".join(current))
        return chunks or [text]


if __name__ == "__main__":
    # Quick smoke test with dummy data
    import pandas as pd
    dummy = pd.DataFrame({
        "title":      ["Test Video"],
        "transcript": ["Paris is beautiful. The Eiffel Tower is a must-see. " * 50],
    })
    retriever = DPRRetriever()
    retriever.build_index(dummy)
    results = retriever.retrieve("What should I visit in Paris?")
    for r in results:
        print(f"\n[{r['score']:.3f}] {r['title']}\n{r['passage'][:200]}...")
