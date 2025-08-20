import os
import tempfile
from typing import Any, Dict, List

import camelot
import docx
import pandas as pd
import pdfplumber
from bs4 import BeautifulSoup


class TableExtractor:
    async def extract_tables_from_file(
        self, file_content: bytes, filename: str
    ) -> List[List[Dict[str, Any]]]:
        ext = os.path.splitext(filename)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(file_content)
            tmp_path = tmp.name

        try:
            if ext == ".pdf":
                return await self._extract_pdf_tables(tmp_path)
            elif ext == ".docx":
                return await self._extract_docx_tables(tmp_path)
            elif ext == ".xml":
                return await self._extract_xml_tables(tmp_path)
            else:
                raise ValueError("Unsupported file format for table extraction.")
        finally:
            os.unlink(tmp_path)

    async def _extract_pdf_tables(self, path: str) -> List[List[Dict[str, Any]]]:
        # Try Camelot first
        try:
            tables = camelot.read_pdf(path, pages="all", flavor="lattice")
            return [t.df.to_dict(orient="records") for t in tables if not t.df.empty]
        except Exception:
            # Fallback to pdfplumber
            with pdfplumber.open(path) as pdf:
                extracted_tables = []
                for page in pdf.pages:
                    tables = page.extract_tables()
                    for table in tables:
                        df = pd.DataFrame(table)
                        extracted_tables.append(df.fillna("").to_dict(orient="records"))
                return extracted_tables

    async def _extract_docx_tables(self, path: str) -> List[List[Dict[str, Any]]]:
        doc = docx.Document(path)
        all_tables = []
        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(cells)
            df = pd.DataFrame(rows)
            all_tables.append(df.to_dict(orient="records"))
        return all_tables

    async def _extract_xml_tables(self, path: str) -> List[List[Dict[str, Any]]]:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        soup = BeautifulSoup(content, "xml")
        tables = []
        for table in soup.find_all("table"):
            rows = []
            for row in table.find_all("tr"):
                cells = [
                    cell.get_text(strip=True) for cell in row.find_all(["td", "th"])
                ]
                rows.append(cells)
            df = pd.DataFrame(rows)
            tables.append(df.to_dict(orient="records"))
        return tables
