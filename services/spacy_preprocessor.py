import re
import string
from typing import Any, Dict, List

import spacy
from spacy.lang.en.stop_words import STOP_WORDS

from models.schemas import Entity, ProcessedChunk, Token


class SpacyPreprocessor:
    """Comprehensive text preprocessing using spaCy"""

    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(STOP_WORDS)
        self.punctuation = set(string.punctuation)

    def preprocess_chunk(
        self, chunk_text: str, chunk_id: int, char_start: int, char_end: int
    ) -> ProcessedChunk:
        """Apply all preprocessing steps to a text chunk"""
        doc = self.nlp(chunk_text)

        # Step 1: Tokenization with details
        tokens = [
            Token(
                text=token.text,
                lemma=token.lemma_,
                pos=token.pos_,
                tag=token.tag_,
                is_stop=token.is_stop,
                is_alpha=token.is_alpha,
                is_punct=token.is_punct,
            )
            for token in doc
            if not token.is_space
        ]

        # Step 2: Named Entity Recognition
        entities = [
            Entity(
                text=ent.text,
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
                description=spacy.explain(ent.label_) or "Unknown",
            )
            for ent in doc.ents
        ]

        # Step 3: Sentence Segmentation
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

        # Step 4: Cleaned & normalized text
        cleaned_text = self._clean_text(doc)

        return ProcessedChunk(
            chunk_id=chunk_id,
            original_text=chunk_text,
            cleaned_text=cleaned_text,
            tokens=tokens,
            entities=entities,
            sentences=sentences,
            token_count=len(tokens),
            sentence_count=len(sentences),
            char_start=char_start,
            char_end=char_end,
        )

    def _clean_text(self, doc) -> str:
        """Clean and normalize text, keeping words, numbers, and percentages"""
        cleaned_tokens = []

        for token in doc:
            if token.is_space or token.is_punct or token.is_stop:
                continue

            lemma = token.lemma_.lower().strip()

            # Allow: words, numbers, decimals, percentages
            if (
                lemma.isalpha()
                or lemma.isdigit()
                or re.match(r"^\d+(\.\d+)?%?$", lemma)
            ):
                cleaned_tokens.append(lemma)

        return " ".join(cleaned_tokens)

    def calculate_overall_stats(self, chunks: List[ProcessedChunk]) -> Dict[str, Any]:
        """Calculate statistics across all chunks"""
        total_chars = sum(len(chunk.original_text) for chunk in chunks)
        total_tokens = sum(chunk.token_count for chunk in chunks)
        total_sentences = sum(chunk.sentence_count for chunk in chunks)
        total_entities = sum(len(chunk.entities) for chunk in chunks)

        # Fixed: Added proper type annotations
        entity_types: Dict[str, int] = {}
        pos_distribution: Dict[str, int] = {}
        unique_lemmas = set()

        for chunk in chunks:
            for entity in chunk.entities:
                entity_types[entity.label] = entity_types.get(entity.label, 0) + 1
            for token in chunk.tokens:
                pos_distribution[token.pos] = pos_distribution.get(token.pos, 0) + 1
            unique_lemmas.update(chunk.cleaned_text.split())

        avg_sentence_length = total_tokens / total_sentences if total_sentences else 0
        avg_chunk_size = total_chars / len(chunks) if chunks else 0

        return {
            "total_characters": total_chars,
            "total_tokens": total_tokens,
            "total_sentences": total_sentences,
            "total_entities": total_entities,
            "unique_entities": len(entity_types),
            "vocabulary_size": len(unique_lemmas),
            "average_sentence_length": round(avg_sentence_length, 2),
            "average_chunk_size": round(avg_chunk_size, 2),
            "entity_type_distribution": entity_types,
            "pos_tag_distribution": pos_distribution,
            "most_common_entities": sorted(
                entity_types.items(), key=lambda x: x[1], reverse=True
            )[:10],
            "most_common_pos_tags": sorted(
                pos_distribution.items(), key=lambda x: x[1], reverse=True
            )[:10],
        }
