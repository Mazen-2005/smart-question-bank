"""Exam export utilities for generating Student Copy and Answer Key files in DOCX and PDF."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from fpdf import FPDF

_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2026": "...",
        "\u2022": "*",
        "\u00a0": " ",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
        "\u00d7": "x",
        "\u00f7": "/",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2248": "~=",
    }
)


def sanitize_pdf_text(text: Any) -> str:
    """Normalize Unicode punctuation and symbols safely to Latin-1 for standard PDF fonts."""
    if text is None:
        return ""
    cleaned = str(text).translate(_UNICODE_REPLACEMENTS)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _extract_question_dict(item: Any) -> Dict[str, Any]:
    """Normalize an ORM Question object or dictionary into a consistent dict."""
    if isinstance(item, dict):
        return {
            "question_text": str(item.get("question_text") or "").strip(),
            "question_type": str(item.get("question_type") or "").strip(),
            "answer_key": str(item.get("answer_key") or "").strip(),
            "topic": str(item.get("topic") or "").strip(),
            "difficulty": str(item.get("difficulty") or "").strip(),
            "bloom_level": str(item.get("bloom_level") or "").strip(),
        }
    return {
        "question_text": str(getattr(item, "question_text", "") or "").strip(),
        "question_type": str(getattr(item, "question_type", "") or "").strip(),
        "answer_key": str(getattr(item, "answer_key", "") or "").strip(),
        "topic": str(getattr(item, "topic", "") or "").strip(),
        "difficulty": str(getattr(item, "difficulty", "") or "").strip(),
        "bloom_level": str(getattr(item, "bloom_level", "") or "").strip(),
    }


def export_to_docx(
    exam_title: str,
    questions: Sequence[Any],
    *,
    include_answers: bool = False,
    output_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """Export an exam (Student Copy or Answer Key) to DOCX and return raw bytes."""
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    title_str = (exam_title or "Untitled Exam").strip()
    subtitle_str = "Instructor Answer Key" if include_answers else "Student Copy"
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    heading = doc.add_heading(title_str, level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

    meta_p = doc.add_paragraph()
    meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_run = meta_p.add_run(
        f"{subtitle_str}  |  Total Questions: {len(questions)}  |  Date: {date_str}"
    )
    meta_run.font.size = Pt(10)
    meta_run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    if not include_answers:
        student_p = doc.add_paragraph()
        student_p.paragraph_format.space_before = Pt(6)
        student_p.paragraph_format.space_after = Pt(12)
        student_run = student_p.add_run(
            "Student Name: ______________________________    ID: ____________________"
        )
        student_run.font.size = Pt(10.5)

    doc.add_paragraph("_" * 78)

    for idx, raw_q in enumerate(questions, start=1):
        q = _extract_question_dict(raw_q)

        q_para = doc.add_paragraph()
        q_para.paragraph_format.space_before = Pt(8)
        q_para.paragraph_format.space_after = Pt(4)

        num_run = q_para.add_run(f"{idx}. ")
        num_run.bold = True
        num_run.font.size = Pt(11)

        text_run = q_para.add_run(q["question_text"])
        text_run.font.size = Pt(11)

        if q["question_type"]:
            type_run = q_para.add_run(f"  [{q['question_type']}]")
            type_run.italic = True
            type_run.font.size = Pt(9.5)
            type_run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

        if include_answers:
            meta_parts = [
                f"Topic: {q['topic'] or 'N/A'}",
                f"Difficulty: {q['difficulty'] or 'N/A'}",
                f"Bloom Level: {q['bloom_level'] or 'N/A'}",
            ]
            info_p = doc.add_paragraph()
            info_p.paragraph_format.left_indent = Inches(0.25)
            info_p.paragraph_format.space_after = Pt(2)
            info_run = info_p.add_run(" | ".join(meta_parts))
            info_run.italic = True
            info_run.font.size = Pt(9.5)
            info_run.font.color.rgb = RGBColor(0x44, 0x44, 0x66)

            ans_p = doc.add_paragraph()
            ans_p.paragraph_format.left_indent = Inches(0.25)
            ans_p.paragraph_format.space_after = Pt(8)
            ans_lbl = ans_p.add_run("Answer Key: ")
            ans_lbl.bold = True
            ans_lbl.font.size = Pt(10)
            ans_lbl.font.color.rgb = RGBColor(0x1B, 0x5E, 0x20)

            ans_val = ans_p.add_run(q["answer_key"] or "(No answer key provided)")
            ans_val.font.size = Pt(10)
        else:
            # Provide clean writing space for student responses
            q_type_lower = q["question_type"].lower()
            blank_lines = 4 if q_type_lower == "essay" else (1 if q_type_lower in {"mcq", "true/false"} else 2)
            for _ in range(blank_lines):
                spacer = doc.add_paragraph("_" * 72)
                spacer.paragraph_format.left_indent = Inches(0.25)
                spacer.paragraph_format.space_after = Pt(3)
                for run in spacer.runs:
                    run.font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)

    buffer = io.BytesIO()
    doc.save(buffer)
    docx_bytes = buffer.getvalue()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(docx_bytes)

    return docx_bytes


class _ExamPDF(FPDF):
    """Custom FPDF subclass with clean page header and footer numbering."""

    def __init__(self, header_title: str, subtitle: str) -> None:
        super().__init__()
        self.header_title = sanitize_pdf_text(header_title)
        self.subtitle = sanitize_pdf_text(subtitle)

    def header(self) -> None:
        if self.page_no() == 1:
            self.set_font("Helvetica", "B", 15)
            self.cell(0, 9, self.header_title, align="C", new_x="LMARGIN", new_y="NEXT")
            self.set_font("Helvetica", "", 10)
            self.set_text_color(90, 90, 90)
            self.cell(0, 6, self.subtitle, align="C", new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0, 0, 0)
            self.ln(2)
            self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
            self.ln(5)
        else:
            self.set_font("Helvetica", "I", 8.5)
            self.set_text_color(110, 110, 110)
            self.cell(
                0,
                6,
                f"{self.header_title} - {self.subtitle}",
                align="R",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            self.set_text_color(0, 0, 0)
            self.ln(2)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")
        self.set_text_color(0, 0, 0)


def export_to_pdf(
    exam_title: str,
    questions: Sequence[Any],
    *,
    include_answers: bool = False,
    output_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """Export an exam (Student Copy or Answer Key) to PDF via fpdf2 and return raw bytes."""
    title_str = (exam_title or "Untitled Exam").strip()
    mode_label = "Instructor Answer Key" if include_answers else "Student Copy"
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    subtitle = f"{mode_label} | Total Questions: {len(questions)} | Date: {date_str}"

    pdf = _ExamPDF(title_str, subtitle)
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(left=18, top=18, right=18)
    pdf.add_page()

    if not include_answers:
        pdf.set_font("Helvetica", "", 10.5)
        pdf.set_x(pdf.l_margin)
        pdf.cell(
            0,
            7,
            "Student Name: __________________________________    ID: ___________________",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(4)

    for idx, raw_q in enumerate(questions, start=1):
        q = _extract_question_dict(raw_q)
        type_suffix = f" [{q['question_type']}]" if q["question_type"] else ""
        q_line = sanitize_pdf_text(f"{idx}. {q['question_text']}{type_suffix}")

        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, q_line, new_x="LMARGIN", new_y="NEXT")

        if include_answers:
            meta_line = sanitize_pdf_text(
                f"Topic: {q['topic'] or 'N/A'} | "
                f"Difficulty: {q['difficulty'] or 'N/A'} | "
                f"Bloom Level: {q['bloom_level'] or 'N/A'}"
            )
            pdf.set_font("Helvetica", "I", 9)
            pdf.set_text_color(70, 70, 105)
            pdf.set_x(pdf.l_margin + 5)
            pdf.multi_cell(0, 5, meta_line, new_x="LMARGIN", new_y="NEXT")

            ans_line = sanitize_pdf_text(
                f"Answer Key: {q['answer_key'] or '(No answer key provided)'}"
            )
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(27, 94, 32)
            pdf.set_x(pdf.l_margin + 5)
            pdf.multi_cell(0, 5.5, ans_line, new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(0, 0, 0)
            pdf.ln(3)
        else:
            q_type_lower = q["question_type"].lower()
            spacing = 18 if q_type_lower == "essay" else (6 if q_type_lower in {"mcq", "true/false"} else 11)
            pdf.ln(spacing)

    pdf_bytes = bytes(pdf.output())

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)

    return pdf_bytes
