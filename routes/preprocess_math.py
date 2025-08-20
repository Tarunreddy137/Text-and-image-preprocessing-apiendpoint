# routes/preprocess_math.py
import os
import time
from datetime import datetime

from fastapi import APIRouter, File, HTTPException, UploadFile

from models.schemas import PreprocessingResult
from services.file_processor import FileProcessor
from services.math_preprocessor import MathPreprocessor
from services.text_chunker import TextChunker

router = APIRouter()

file_processor = FileProcessor()
text_chunker = TextChunker()
math_preprocessor = MathPreprocessor()


@router.post("/math/preprocess", response_model=PreprocessingResult)
async def preprocess_mathematical_content(file: UploadFile = File(...)):
    """
    Extract and preprocess mathematical expressions from PDF, DOCX, or XML files

    This endpoint focuses specifically on:
    - LaTeX mathematical expressions
    - Mathematical symbols and notations
    - Calculus expressions (integrals, derivatives, limits)
    - Algebraic equations
    - Geometric formulas
    - Statistical expressions
    """
    start_time = time.time()

    # Validate file type
    file_ext = os.path.splitext(file.filename)[1].lower()
    allowed_extensions = [".pdf", ".docx", ".xml"]

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type: {file_ext}. "
                f"Supported types: {allowed_extensions}"
            ),
        )

    try:
        # Read file content
        file_content = await file.read()
        file_size_mb = len(file_content) / (1024 * 1024)

        # Extract text from file (including both main text and OCR from images)
        pages_data, file_type = await file_processor.extract_text_with_page_info(
            file_content, file.filename
        )

        # Combine all text content (main text + OCR text)
        complete_text = ""
        for page in pages_data:
            # Add OCR text from mathematical images/diagrams
            if page["ocr_text"]:
                complete_text += (
                    f"[MATHEMATICAL IMAGE CONTENT]\n{page['ocr_text']}\n"
                    f"[/MATHEMATICAL IMAGE CONTENT]\n"
                )

            # Add main text content
            complete_text += page["text"] + "\n\n"

        complete_text = complete_text.strip()

        if not complete_text:
            raise HTTPException(
                status_code=400, detail="No text content found in the file"
            )

        # Chunk the text
        text_chunks = text_chunker.chunk_text(complete_text)

        # Process each chunk with mathematical expression extraction
        processed_chunks = []
        for idx, (text, start, end) in enumerate(text_chunks):
            processed_chunk = math_preprocessor.preprocess_chunk_with_math(
                chunk_text=text, chunk_id=idx + 1, char_start=start, char_end=end
            )
            processed_chunks.append(processed_chunk)

        # Calculate mathematical statistics
        math_stats = math_preprocessor.calculate_math_stats(processed_chunks)

        # Combine with basic text statistics
        total_chars = sum(len(chunk.original_text) for chunk in processed_chunks)
        total_tokens = sum(chunk.token_count for chunk in processed_chunks)
        total_sentences = sum(chunk.sentence_count for chunk in processed_chunks)

        overall_stats = {
            "total_characters": total_chars,
            "total_tokens": total_tokens,
            "total_sentences": total_sentences,
            "total_chunks": len(processed_chunks),
            "average_chunk_size": (
                round(total_chars / len(processed_chunks), 2) if processed_chunks else 0
            ),
            **math_stats,  # Add mathematical statistics
        }

        # Prepare preprocessing steps
        preprocessing_steps = [
            f"Text extraction from {file_type}",
            "OCR extraction from mathematical images/diagrams",
            f"Text chunking into {len(processed_chunks)} chunks",
            "Mathematical expression extraction using SymPy",
            "LaTeX and mathematical notation parsing",
            "Expression categorization (algebra, calculus, geometry, etc.)",
            "Mathematical complexity analysis",
        ]

        return PreprocessingResult(
            filename=file.filename,
            file_type=file_type,
            file_size_mb=round(file_size_mb, 2),
            total_chunks=len(processed_chunks),
            processing_time_seconds=round(time.time() - start_time, 2),
            chunks=processed_chunks,
            overall_stats=overall_stats,
            preprocessing_steps=preprocessing_steps,
            timestamp=datetime.now(),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Mathematical preprocessing error: {str(e)}"
        )
