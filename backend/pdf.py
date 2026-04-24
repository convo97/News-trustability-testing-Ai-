# pdf.py

import os
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import ListFlowable, ListItem
from reportlab.lib.styles import getSampleStyleSheet


def generate_pdf_report(data, filename="claim_report.pdf"):

    os.makedirs("reports", exist_ok=True)
    file_path = os.path.join("reports", filename)

    doc = SimpleDocTemplate(file_path)
    elements = []

    styles = getSampleStyleSheet()

    elements.append(Paragraph("<b>RAG Claim Verification Report</b>", styles["Title"]))
    elements.append(Spacer(1, 0.5 * inch))

    elements.append(Paragraph(f"<b>Similarity:</b> {data.get('similarity_percent')}%", styles["Normal"]))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph(f"<b>Source:</b> {data.get('source')}", styles["Normal"]))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Matched Content Preview:</b>", styles["Heading2"]))
    elements.append(Paragraph(data.get("matched_preview", ""), styles["Normal"]))
    elements.append(Spacer(1, 0.5 * inch))

    elements.append(Paragraph("<b>LLM Evaluation:</b>", styles["Heading2"]))
    elements.append(Paragraph(data.get("llm_evaluation", ""), styles["Normal"]))

    doc.build(elements)

    return file_path