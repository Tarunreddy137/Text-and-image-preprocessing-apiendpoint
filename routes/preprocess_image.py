import os
import time
from datetime import datetime

from fastapi import APIRouter, File, HTTPException, UploadFile

from models.schemas import PreprocessingResult
from services.file_processor import FileProcessor
from services.spacy_preprocessor import SpacyPreprocessor

router = APIRouter()
spacy_preprocessor = SpacyPreprocessor()
file_processor = FileProcessor()


@router.post("/preprocess", response_model=PreprocessingResult)
async def image_only_ocr(file: UploadFile = File(...)):
    start_time = time.time()

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    allowed_extensions = [".pdf", ".docx", ".xml"]
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400, detail=f"Unsupported file type: {file_ext}"
        )

    try:
        file_content = await file.read()
        file_size_mb = len(file_content) / (1024 * 1024)

        # Get OCR text only
        ocr_text, _, file_type = await file_processor.extract_text_from_file(
            file_content, file.filename
        )
        ocr_wrapped = f"[OCR IMAGE TEXT START]\n{ocr_text}\n[OCR IMAGE TEXT END]"

        # Run spaCy preprocessing on OCR text only
        processed_chunk = spacy_preprocessor.preprocess_chunk(
            chunk_text=ocr_wrapped, chunk_id=1, char_start=0, char_end=len(ocr_wrapped)
        )

        overall_stats = spacy_preprocessor.calculate_overall_stats([processed_chunk])

        return PreprocessingResult(
            filename=file.filename,
            file_type=file_type,
            file_size_mb=round(file_size_mb, 2),
            total_chunks=1,
            processing_time_seconds=round(time.time() - start_time, 2),
            chunks=[processed_chunk],
            overall_stats=overall_stats,
            preprocessing_steps=[
                "OCR extraction from images only",
                "Tokenization, Lemmatization, POS tagging, NER, Cleaning",
            ],
            timestamp=datetime.now(),
        )

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"OCR image preprocessing error: {str(e)}"
        )
