import base64
import io
import re

import docx
import fitz  # PyMuPDF
import pytesseract
from bs4 import BeautifulSoup
from PIL import Image


class OCRHelper:
    @staticmethod
    def extract_text_from_pdf_images(file_path: str) -> str:
        try:
            doc = fitz.open(file_path)
            ocr_text = []

            for page in doc:
                images = page.get_images(full=True)
                for img in images:
                    try:
                        xref = img[0]
                        base_img = doc.extract_image(xref)
                        img_data = base_img["image"]
                        image = Image.open(io.BytesIO(img_data)).convert("RGB")
                        text = pytesseract.image_to_string(image)
                        if text.strip():
                            ocr_text.append(text.strip())
                    except Exception as e:
                        print(f"Error processing image: {e}")
                        continue

            doc.close()
            return "\n".join(ocr_text)
        except Exception as e:
            print(f"Error in PDF OCR: {e}")
            return ""

    @staticmethod
    def extract_text_from_docx_images(file_path: str) -> str:
        try:
            doc = docx.Document(file_path)
            ocr_text = []

            rels = doc.part._rels
            for rel in rels:
                try:
                    target = rels[rel].target_ref
                    if "image" in target:
                        image_data = rels[rel].target_part.blob
                        image = Image.open(io.BytesIO(image_data)).convert("RGB")
                        text = pytesseract.image_to_string(image)
                        if text.strip():
                            ocr_text.append(text.strip())
                except Exception as e:
                    print(f"Error processing DOCX image: {e}")
                    continue

            return "\n".join(ocr_text)
        except Exception as e:
            print(f"Error in DOCX OCR: {e}")
            return ""

    @staticmethod
    def extract_text_from_xml_images(file_path: str) -> str:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            soup = BeautifulSoup(content, "xml")
            ocr_text = []

            for tag in soup.find_all("img"):
                try:
                    src = tag.get("src", "")
                    if src.startswith("data:image"):
                        match = re.match(r"data:image/[^;]+;base64,(.*)", src)
                        if match:
                            image_data = base64.b64decode(match.group(1))
                            image = Image.open(io.BytesIO(image_data)).convert("RGB")
                            text = pytesseract.image_to_string(image)
                            if text.strip():
                                ocr_text.append(text.strip())
                except Exception as e:
                    print(f"Error processing XML image: {e}")
                    continue

            return "\n".join(ocr_text)
        except Exception as e:
            print(f"Error in XML OCR: {e}")
            return ""
