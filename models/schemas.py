from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class Token(BaseModel):
    text: str
    lemma: str
    pos: str
    tag: str
    is_stop: bool
    is_alpha: bool
    is_punct: bool


class Entity(BaseModel):
    text: str
    label: str
    start: int
    end: int
    description: str


class MathExpression(BaseModel):
    original: str
    normalized: str


class ProcessedChunk(BaseModel):
    chunk_id: int
    original_text: str
    cleaned_text: str
    tokens: List[Token]
    entities: List[Entity]
    sentences: List[str]
    token_count: int
    sentence_count: int
    char_start: int
    char_end: int
    math_expressions: Optional[List[MathExpression]] = []  # ✅ added this field


class PreprocessingResult(BaseModel):
    filename: str
    file_type: str
    file_size_mb: float
    total_chunks: int
    processing_time_seconds: float
    chunks: List[ProcessedChunk]
    overall_stats: Dict[str, Any]
    preprocessing_steps: List[str]
    timestamp: datetime
