import asyncio
import os
import tempfile
from typing import Dict, List, Tuple

import aiofiles
import fitz  # PyMuPDF
from bs4 import BeautifulSoup
from docx import Document

from services.ocr_helper import OCRHelper


class FileProcessor:
    @staticmethod
    async def extract_text_from_file(
        file_content: bytes, filename: str
    ) -> Tuple[str, str, str]:
        file_ext = os.path.splitext(filename)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(file_content)
            tmp_path = tmp_file.name

        try:
            if file_ext == ".pdf":
                main_text = await FileProcessor._extract_from_pdf(tmp_path)
                ocr_text = await asyncio.to_thread(
                    OCRHelper.extract_text_from_pdf_images, tmp_path
                )
                file_type = "PDF"
            elif file_ext == ".docx":
                main_text = await FileProcessor._extract_from_docx(tmp_path)
                ocr_text = await asyncio.to_thread(
                    OCRHelper.extract_text_from_docx_images, tmp_path
                )
                file_type = "DOCX"
            elif file_ext == ".xml":
                main_text = await FileProcessor._extract_from_xml(tmp_path)
                ocr_text = await asyncio.to_thread(
                    OCRHelper.extract_text_from_xml_images, tmp_path
                )
                file_type = "XML"
            else:
                raise ValueError(f"Unsupported file type: {file_ext}")

            return ocr_text.strip(), main_text.strip(), file_type
        finally:
            os.unlink(tmp_path)

    @staticmethod
    async def extract_text_with_page_info(
        file_content: bytes, filename: str
    ) -> Tuple[List[Dict], str]:
        """Extract text with page-wise information including OCR data"""
        file_ext = os.path.splitext(filename)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(file_content)
            tmp_path = tmp_file.name

        try:
            if file_ext == ".pdf":
                page_data = await FileProcessor._extract_pdf_with_page_info(tmp_path)
                file_type = "PDF"
            elif file_ext == ".docx":
                page_data = await FileProcessor._extract_docx_with_page_info(tmp_path)
                file_type = "DOCX"
            elif file_ext == ".xml":
                page_data = await FileProcessor._extract_xml_with_page_info(tmp_path)
                file_type = "XML"
            else:
                raise ValueError(f"Unsupported file type: {file_ext}")

            return page_data, file_type
        finally:
            os.unlink(tmp_path)

    @staticmethod
    async def _extract_pdf_with_page_info(path: str) -> List[Dict]:
        """Extract PDF text with page-wise OCR information"""

        def extract():
            doc = fitz.open(path)
            pages_data = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = page.get_text("text")

                # Extract OCR text for images on this page
                page_ocr_text = ""
                images = page.get_images(full=True)
                for img in images:
                    try:
                        xref = img[0]
                        base_img = doc.extract_image(xref)
                        img_data = base_img["image"]
                        import io

                        import pytesseract
                        from PIL import Image

                        image = Image.open(io.BytesIO(img_data)).convert("RGB")
                        ocr_result = pytesseract.image_to_string(image)
                        if ocr_result.strip():
                            page_ocr_text += ocr_result.strip() + "\n"
                    except Exception as e:
                        print(f"Error processing image on page {page_num}: {e}")
                        continue

                pages_data.append(
                    {
                        "page_number": page_num + 1,
                        "text": page_text,
                        "ocr_text": page_ocr_text.strip(),
                        "char_start": sum(
                            len(p["text"]) + len(p["ocr_text"]) for p in pages_data
                        ),
                        "has_images": len(images) > 0,
                    }
                )

            doc.close()
            return pages_data

        return await asyncio.to_thread(extract)

    @staticmethod
    async def _extract_docx_with_page_info(path: str) -> List[Dict]:
        """Extract DOCX text with OCR information (treating as single page)"""

        def extract():
            doc = Document(path)
            text_content = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

            # Extract OCR text for images
            ocr_text = ""
            try:
                rels = doc.part._rels
                for rel in rels:
                    try:
                        target = rels[rel].target_ref
                        if "image" in target:
                            image_data = rels[rel].target_part.blob
                            import io

                            import pytesseract
                            from PIL import Image

                            image = Image.open(io.BytesIO(image_data)).convert("RGB")
                            ocr_result = pytesseract.image_to_string(image)
                            if ocr_result.strip():
                                ocr_text += ocr_result.strip() + "\n"
                    except Exception as e:
                        print(f"Error processing DOCX image: {e}")
                        continue
            except Exception as e:
                print(f"Error extracting DOCX images: {e}")

            return [
                {
                    "page_number": 1,
                    "text": text_content,
                    "ocr_text": ocr_text.strip(),
                    "char_start": 0,
                    "has_images": bool(ocr_text.strip()),
                }
            ]

        return await asyncio.to_thread(extract)

    @staticmethod
    async def _extract_xml_with_page_info(path: str) -> List[Dict]:
        """Extract XML text with OCR information (treating as single page)"""
        async with aiofiles.open(path, "r", encoding="utf-8") as f:
            content = await f.read()

        soup = BeautifulSoup(content, "xml")
        for tag in soup(["script", "style"]):
            tag.decompose()

        text_content = soup.get_text(" ", strip=True)

        # Extract OCR text for embedded images
        ocr_text = ""
        try:
            for tag in soup.find_all("img"):
                try:
                    src = tag.get("src", "")
                    if src.startswith("data:image"):
                        import base64
                        import io
                        import re

                        import pytesseract
                        from PIL import Image

                        match = re.match(r"data:image/[^;]+;base64,(.*)", src)
                        if match:
                            image_data = base64.b64decode(match.group(1))
                            image = Image.open(io.BytesIO(image_data)).convert("RGB")
                            ocr_result = pytesseract.image_to_string(image)
                            if ocr_result.strip():
                                ocr_text += ocr_result.strip() + "\n"
                except Exception as e:
                    print(f"Error processing XML image: {e}")
                    continue
        except Exception as e:
            print(f"Error extracting XML images: {e}")

        return [
            {
                "page_number": 1,
                "text": text_content,
                "ocr_text": ocr_text.strip(),
                "char_start": 0,
                "has_images": bool(ocr_text.strip()),
            }
        ]

    @staticmethod
    async def _extract_from_pdf(path):
        def extract():
            doc = fitz.open(path)
            text = "\n\n".join([page.get_text("text") for page in doc])
            doc.close()
            return text

        return await asyncio.to_thread(extract)

    @staticmethod
    async def _extract_from_docx(path):
        def extract():
            doc = Document(path)
            return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

        return await asyncio.to_thread(extract)

    @staticmethod
    async def _extract_from_xml(path):
        async with aiofiles.open(path, "r", encoding="utf-8") as f:
            content = await f.read()
        soup = BeautifulSoup(content, "xml")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(" ", strip=True)
