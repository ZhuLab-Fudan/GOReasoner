"""Literature chunking and local BM25 ranking utilities for GOReasoner.

Segments documents into overlapping 150-token chunks (20-token overlap) and
optionally ranks chunks with local within-document BM25 as described in the
GOReasoner manuscript.
"""

import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional
from tqdm import tqdm


class ProteinDataProcessor:
    """Process protein literature text into contextual chunks."""

    def __init__(
        self,
        chunk_size: int = 150,
        overlap: int = 20,
        min_chunk_length: int = 20,
    ):
        if overlap >= chunk_size:
            raise ValueError("overlap must be strictly smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_length = min_chunk_length

    def get_chunks(self, text: str, protein_id: str) -> List[Dict]:
        """Split text into overlapping word-level chunks."""
        chunks: List[Dict] = []
        words = text.split()
        if not words:
            return chunks

        step = self.chunk_size - self.overlap
        start = 0
        chunk_id = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            if len(chunk_text) >= self.min_chunk_length or chunk_id == 0:
                chunks.append(
                    {
                        "protein_id": protein_id,
                        "chunk_id": chunk_id,
                        "text": chunk_text,
                        "start_pos": start,
                        "end_pos": end,
                    }
                )
                chunk_id += 1
            if end >= len(words):
                break
            start += step

        return chunks

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[A-Za-z0-9_+-]+", text.lower())

    def rank_chunks_bm25(
        self,
        chunks: List[Dict],
        query: str,
        top_k: int = 20,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> List[Dict]:
        """Rank chunks for a document using local BM25 against ``query``."""
        if not chunks:
            return []
        query_terms = self._tokenize(query)
        if not query_terms:
            return chunks[:top_k]

        tokenized_docs = [self._tokenize(c["text"]) for c in chunks]
        n_docs = len(tokenized_docs)
        avgdl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)

        df: Counter = Counter()
        for doc in tokenized_docs:
            for term in set(doc):
                df[term] += 1

        scored = []
        for idx, (chunk, doc) in enumerate(zip(chunks, tokenized_docs)):
            tf = Counter(doc)
            dl = len(doc)
            score = 0.0
            for q in query_terms:
                if q not in tf:
                    continue
                idf = math.log((n_docs - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
                num = tf[q] * (k1 + 1.0)
                denom = tf[q] + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
                score += idf * (num / denom)
            scored.append((score, idx, chunk))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return [item[2] for item in scored[:top_k]]

    def process_literature_file(
        self,
        file_path: str,
        output_path: Optional[str] = None,
    ) -> List[Dict]:
        """Process a JSON literature file and extract chunks for all proteins."""
        processed_data: List[Dict] = []
        with open(file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        for item in tqdm(raw_data, desc="Processing literature"):
            protein_id = item.get("proid")
            literature = item.get("desc", "")
            if len(literature) < self.min_chunk_length:
                continue
            chunks = self.get_chunks(literature, protein_id)
            processed_data.append(
                {
                    "proid": protein_id,
                    "chunks": chunks,
                    "metadata": {
                        "total_chunks": len(chunks),
                        "original_length": len(literature),
                    },
                }
            )

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(processed_data, f, indent=2, ensure_ascii=False)

        return processed_data
