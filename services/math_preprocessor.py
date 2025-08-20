import re
import string
from typing import Any, Dict, List, Optional

from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr

from models.schemas import MathExpression, ProcessedChunk, Token


class MathPreprocessor:
    """Mathematical expression preprocessing using SymPy"""

    def __init__(self):
        self.latex_patterns = [
            r"\$\$([^$]*)\$\$",  # Display math $$...$$
            r"\$([^$]*)\$",  # Inline math $...$
            r"\\begin\{equation\}(.*?)\\end\{equation\}",  # equation environment
            r"\\begin\{align\}(.*?)\\end\{align\}",  # align environment
            r"\\begin\{gather\}(.*?)\\end\{gather\}",  # gather environment
            r"\\begin\{multline\}(.*?)\\end\{multline\}",  # multline environment
        ]

        self.math_symbols = [
            r"∫.*?d[xyz]",  # Integration symbols
            r"∂.*?/∂[xyz]",  # Partial derivatives
            r"∑.*?=.*?",  # Summation
            r"∏.*?=.*?",  # Product
            r"lim.*?→.*?",  # Limits
            r"\d+/\d+",  # Fractions
            r"√\d+",  # Square roots
            r"[a-zA-Z]+\^\d+",  # Exponents
            r"log_\d+",  # Logarithms
            r"sin|cos|tan|cot|sec|csc",  # Trig functions
        ]

    def extract_math_expressions(self, text: str) -> List[MathExpression]:
        """Extract mathematical expressions from text"""
        math_expressions: List[MathExpression] = []

        # Extract LaTeX expressions
        for pattern in self.latex_patterns:
            matches = re.finditer(pattern, text, re.DOTALL)
            for match in matches:
                original = match.group(0)
                math_content = match.group(1) if match.groups() else match.group(0)
                normalized = self._normalize_expression(math_content.strip())

                if normalized:
                    math_expressions.append(
                        MathExpression(original=original, normalized=normalized)
                    )

        # Extract mathematical symbols and expressions
        for pattern in self.math_symbols:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                original = match.group(0)
                normalized = self._normalize_expression(original)

                if normalized:
                    math_expressions.append(
                        MathExpression(original=original, normalized=normalized)
                    )

        return math_expressions

    def _normalize_expression(self, expr: str) -> Optional[str]:
        """Normalize mathematical expression using SymPy"""
        if not expr or not expr.strip():
            return None

        try:
            # Clean the expression
            cleaned = self._clean_math_expression(expr)

            # Try parsing as LaTeX first
            try:
                if "\\" in cleaned or any(
                    cmd in cleaned for cmd in ["frac", "sqrt", "int", "sum"]
                ):
                    parsed = parse_latex(cleaned)
                    return str(parsed)
            except Exception:
                pass

            # Try parsing as regular math expression
            try:
                # Replace common mathematical notations
                cleaned = self._replace_math_notations(cleaned)
                parsed = parse_expr(cleaned)
                return str(parsed)
            except Exception:
                pass

            # If parsing fails, return cleaned version
            return cleaned

        except Exception as e:
            print(f"Error normalizing expression '{expr}': {e}")
            return expr.strip()

    def _clean_math_expression(self, expr: str) -> str:
        """Clean mathematical expression for parsing"""
        # Remove extra whitespace
        expr = " ".join(expr.split())

        # Remove common LaTeX commands that might interfere
        expr = re.sub(r"\\text\{([^}]*)\}", r"\1", expr)
        expr = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", expr)

        return expr.strip()

    def _replace_math_notations(self, expr: str) -> str:
        """Replace mathematical notations with SymPy-compatible format"""
        replacements = {
            "×": "*",
            "÷": "/",
            "∞": "oo",
            "∑": "Sum",
            "∏": "Product",
            "∫": "Integral",
            "√": "sqrt",
            "∂": "diff",
            "π": "pi",
            "e": "E",
            "≤": "<=",
            "≥": ">=",
            "≠": "!=",
            "→": "->",
        }

        for old, new in replacements.items():
            expr = expr.replace(old, new)

        return expr

    def categorize_expressions(
        self, expressions: List[MathExpression]
    ) -> Dict[str, List[MathExpression]]:
        """Categorize mathematical expressions by type"""
        categories: Dict[str, List[MathExpression]] = {
            "algebra": [],
            "calculus": [],
            "geometry": [],
            "trigonometry": [],
            "statistics": [],
            "logic": [],
            "other": [],
        }

        for expr in expressions:
            category = self._categorize_single_expression(expr.normalized)
            categories[category].append(expr)

        return categories

    def _categorize_single_expression(self, expr: str) -> str:
        """Categorize a single mathematical expression"""
        expr_lower = expr.lower()

        # Calculus keywords
        if any(
            keyword in expr_lower
            for keyword in ["integral", "derivative", "diff", "limit", "sum", "lim"]
        ):
            return "calculus"

        # Trigonometry keywords
        if any(
            keyword in expr_lower
            for keyword in ["sin", "cos", "tan", "cot", "sec", "csc"]
        ):
            return "trigonometry"

        # Geometry keywords
        if any(
            keyword in expr_lower
            for keyword in ["area", "volume", "perimeter", "radius", "diameter"]
        ):
            return "geometry"

        # Statistics keywords
        if any(
            keyword in expr_lower
            for keyword in ["mean", "median", "variance", "std", "probability"]
        ):
            return "statistics"

        # Logic keywords
        if any(
            keyword in expr_lower for keyword in ["and", "or", "not", "implies", "iff"]
        ):
            return "logic"

        # Default to algebra
        if any(char in expr for char in ["x", "y", "z", "+", "-", "*", "/", "^", "="]):
            return "algebra"

        return "other"

    def preprocess_chunk_with_math(
        self, chunk_text: str, chunk_id: int, char_start: int, char_end: int
    ) -> ProcessedChunk:
        """Preprocess text chunk with mathematical expression extraction"""

        # Extract mathematical expressions
        math_expressions = self.extract_math_expressions(chunk_text)

        # Basic tokenization for math-focused processing
        tokens = self._create_math_tokens(chunk_text)

        # Create basic entities (can be enhanced)
        entities: List[Dict[str, Any]] = []

        # Simple sentence segmentation
        sentences: List[str] = [
            s.strip() for s in re.split(r"[.!?]+", chunk_text) if s.strip()
        ]

        # Clean text by removing/replacing math expressions
        cleaned_text = self._clean_text_for_math(chunk_text)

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
            math_expressions=math_expressions,
        )

    def _create_math_tokens(self, text: str) -> List[Token]:
        """Create tokens with focus on mathematical content"""
        words = re.findall(r"\S+", text)
        tokens: List[Token] = []

        for word in words:
            is_math = bool(re.search(r"[∫∑∏√∂π∞≤≥≠→×÷]|\\[a-zA-Z]+|\$", word))
            is_alpha = word.isalpha()
            is_punct = word in string.punctuation

            tokens.append(
                Token(
                    text=word,
                    lemma=word.lower(),
                    pos="MATH" if is_math else "WORD",
                    tag="MATH" if is_math else "NN",
                    is_stop=False,
                    is_alpha=is_alpha,
                    is_punct=is_punct,
                )
            )

        return tokens

    def _clean_text_for_math(self, text: str) -> str:
        """Clean text while preserving mathematical context"""
        for i, pattern in enumerate(self.latex_patterns):
            text = re.sub(pattern, f" [MATH_EXPR_{i}] ", text, flags=re.DOTALL)

        text = " ".join(text.split())
        return text

    def calculate_math_stats(self, chunks: List[ProcessedChunk]) -> Dict[str, Any]:
        """Calculate statistics for mathematical expressions"""
        all_expressions: List[MathExpression] = []
        for chunk in chunks:
            if chunk.math_expressions:
                all_expressions.extend(chunk.math_expressions)

        if not all_expressions:
            return {
                "total_math_expressions": 0,
                "expression_categories": {},
                "most_common_expressions": [],
                "math_complexity_score": 0,
            }

        # Categorize expressions
        categories = self.categorize_expressions(all_expressions)
        category_counts = {k: len(v) for k, v in categories.items() if v}

        # Count expression frequency
        expr_counts: Dict[str, int] = {}
        for expr in all_expressions:
            normalized = expr.normalized
            expr_counts[normalized] = expr_counts.get(normalized, 0) + 1

        complexity_score = sum(len(expr.normalized) for expr in all_expressions) / len(
            all_expressions
        )

        return {
            "total_math_expressions": len(all_expressions),
            "expression_categories": category_counts,
            "most_common_expressions": sorted(
                expr_counts.items(), key=lambda x: x[1], reverse=True
            )[:10],
            "math_complexity_score": round(complexity_score, 2),
            "unique_expressions": len(set(expr.normalized for expr in all_expressions)),
        }
