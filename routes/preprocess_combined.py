# routes/combined_routes.py
import os
import time
from datetime import datetime

from fastapi import APIRouter, File, HTTPException, UploadFile

from models.schemas import PreprocessingResult
from services.file_processor import FileProcessor
from services.spacy_preprocessor import SpacyPreprocessor
from services.text_chunker import TextChunker

router = APIRouter()
file_processor = FileProcessor()
text_chunker = TextChunker()
spacy_preprocessor = SpacyPreprocessor()


@router.post("/preprocess", response_model=PreprocessingResult)
async def preprocess_text_and_image(file: UploadFile = File(...)):
    start_time = time.time()
    file_ext = os.path.splitext(file.filename)[1].lower()

    if file_ext not in [".pdf", ".docx", ".xml"]:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    try:
        file_content = await file.read()
        file_size_mb = len(file_content) / (1024 * 1024)

        pages_data, file_type = await file_processor.extract_text_with_page_info(
            file_content, file.filename
        )

        complete_text = ""
        for page in pages_data:
            if page["ocr_text"]:
                # Fixed: Break the long line
                complete_text += (
                    f"[OCR IMAGE TEXT START]\n{page['ocr_text']}\n"
                    f"[OCR IMAGE TEXT END]\n"
                )
            complete_text += page["text"] + "\n\n"

        complete_text = complete_text.strip()
        text_chunks = text_chunker.chunk_text(complete_text)

        processed_chunks = [
            spacy_preprocessor.preprocess_chunk(text, idx + 1, start, end)
            for idx, (text, start, end) in enumerate(text_chunks)
        ]

        return PreprocessingResult(
            filename=file.filename,
            file_type=file_type,
            file_size_mb=round(file_size_mb, 2),
            total_chunks=len(processed_chunks),
            processing_time_seconds=round(time.time() - start_time, 2),
            chunks=processed_chunks,
            overall_stats=spacy_preprocessor.calculate_overall_stats(processed_chunks),
            preprocessing_steps=[
                f"OCR & text extraction from {file_type}",
                f"Chunked into {len(processed_chunks)} chunks",
                "spaCy NLP pipeline",
            ],
            timestamp=datetime.now(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
