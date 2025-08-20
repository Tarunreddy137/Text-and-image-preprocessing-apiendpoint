import os

from fastapi import APIRouter, File, HTTPException, UploadFile

from services.spacy_preprocessor import SpacyPreprocessor
from services.table_extractor import TableExtractor

router = APIRouter()


@router.post("/preprocess-tables")
async def preprocess_tables(file: UploadFile = File(...)):
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    content = await file.read()

    try:
        extractor = TableExtractor()
        raw_tables = await extractor.extract_tables_from_file(content, filename)

        preprocessor = SpacyPreprocessor()
        processed_tables = []

        for table_id, table in enumerate(raw_tables):
            cleaned_rows = []
            for row in table:
                cleaned_row = []
                for cell_text in row.values():
                    # Skip empty cells
                    if not cell_text.strip():
                        continue
                    # Preprocess the cell text
                    cleaned = preprocessor._clean_text(preprocessor.nlp(cell_text))
                    cleaned_row.append(
                        {"original_text": cell_text, "cleaned_text": cleaned}
                    )
                if cleaned_row:
                    cleaned_rows.append(cleaned_row)

            processed_tables.append({"table_id": table_id + 1, "rows": cleaned_rows})

        return {
            "filename": filename,
            "file_type": ext.upper(),
            "total_tables": len(processed_tables),
            "processed_tables": processed_tables,
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Table preprocessing error: {str(e)}"
        )
