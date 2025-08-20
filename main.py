# main.py
from fastapi import FastAPI

from routes import (
    preprocess_combined,
    preprocess_image,
    preprocess_math,
    preprocess_text,
)

app = FastAPI(
    title="Text & Image & Math Preprocessing API",
    description="Upload PDF/DOCX/XML files for text/image/mathematical preprocessing",
    version="4.0.0",
)

# Include route groups
app.include_router(preprocess_text.router, prefix="/text", tags=["Text Preprocessing"])
app.include_router(
    preprocess_image.router, prefix="/image", tags=["Image Preprocessing"]
)
app.include_router(
    preprocess_combined.router, prefix="/combined", tags=["Text + Image Preprocessing"]
)
app.include_router(preprocess_math.router, tags=["Mathematical Preprocessing"])

# If you have other routes
try:
    from routes import preprocess_table

    app.include_router(
        preprocess_table.router, prefix="/text", tags=["Table Extraction"]
    )
except ImportError:
    pass


@app.get("/")
async def root():
    return {
        "message": "Multi-endpoint Preprocessing API",
        "endpoints": {
            "text_preprocess": "/text/preprocess",
            "image_preprocess": "/image/preprocess",
            "combined_preprocess": "/combined/preprocess",
            "math_preprocess": "/math/preprocess",  # New endpoint
        },
    }
