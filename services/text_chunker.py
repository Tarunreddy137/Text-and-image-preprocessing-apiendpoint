import re
from typing import List, Tuple


class TextChunker:
    """Split text into manageable chunks"""

    def __init__(self, max_chunk_size: int = 5000, overlap_size: int = 200):
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size

    def should_chunk_text(self, text: str) -> bool:
        """Determine if text needs chunking"""
        return len(text) > self.max_chunk_size

    def chunk_text(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Split text into chunks with overlap
        Returns: List of (chunk_text, start_position, end_position)
        """
        if not self.should_chunk_text(text):
            return [(text, 0, len(text))]

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            # Calculate end position
            end = min(start + self.max_chunk_size, text_length)

            # Try to break at sentence boundary if not at the end
            if end < text_length:
                # Look for sentence endings near the end of chunk
                sentence_break = self._find_sentence_break(text, start, end)
                if sentence_break > start:
                    end = sentence_break

            # Extract chunk
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append((chunk_text, start, end))

            # Move start position with overlap
            if end >= text_length:
                break
            start = max(start + 1, end - self.overlap_size)

        return chunks

    def _find_sentence_break(self, text: str, start: int, preferred_end: int) -> int:
        """Find a good sentence break point"""
        # Look for sentence endings in the last portion of the chunk
        search_start = max(start, preferred_end - 500)

        # Common sentence endings
        sentence_patterns = [r"\. ", r"\! ", r"\? ", r"\.\n", r"\!\n", r"\?\n"]

        best_break = -1
        for pattern in sentence_patterns:
            matches = list(re.finditer(pattern, text[search_start:preferred_end]))
            if matches:
                # Get the last match (closest to preferred end)
                last_match = matches[-1]
                break_point = search_start + last_match.end()
                if break_point > best_break:
                    best_break = break_point

        return best_break if best_break > start else preferred_end
