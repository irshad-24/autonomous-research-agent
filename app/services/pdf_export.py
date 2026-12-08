"""Generate a readable, searchable PDF from the stored report, without fetching URLs."""
import io
import os
import re
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer


def report_pdf(markdown):
    font = 'Helvetica'
    candidates = [os.getenv('RESEARCH_PDF_FONT',''), '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                  str(Path(os.getenv('WINDIR', 'C:/Windows')) / 'Fonts' / 'arial.ttf')]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pdfmetrics.registerFont(TTFont('ResearchUnicode', candidate))
            font = 'ResearchUnicode'
            break
    if font == 'Helvetica':
        # Avoid rendering currency symbols as missing glyphs in the fallback font.
        markdown = markdown.replace('₹', 'INR ')
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=42, rightMargin=42, topMargin=46, bottomMargin=44,
                            title='Research report', author='Autonomous Research Platform')
    body = ParagraphStyle('body', fontName=font, fontSize=10, leading=15, spaceAfter=6,
                          textColor=colors.HexColor('#1e293b'), splitLongWords=1)
    heading = ParagraphStyle('heading', parent=body, fontSize=15, leading=20, spaceBefore=10, spaceAfter=8,
                             textColor=colors.HexColor('#164e63'), keepWithNext=True)
    title = ParagraphStyle('title', parent=heading, fontSize=21, leading=26, spaceAfter=16)
    story = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line:
            story.append(Spacer(1, 3)); continue
        style = title if line.startswith('# ') else heading if line.startswith('##') else body
        line = re.sub(r'^#{1,6}\s+', '', line).replace('**', '')
        line = re.sub(r'(?<!\\)`', '', line)
        line = re.sub(r'\\([\\`*_{}\[\]<>#|!])', r'\1', line)
        if line.startswith('- '): line = '• ' + line[2:]
        story.append(Paragraph(escape(line), style))
    if not story: raise ValueError('Report is empty.')
    def footer(canvas, doc):
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor('#64748b'))
        canvas.drawString(42, 25, 'Autonomous Research Platform | Evidence-based report')
        canvas.drawRightString(A4[0]-42, 25, str(doc.page))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
