"""Export ``docs/report.md`` to a PDF (deliverable: report PDF).

The Markdown is converted to HTML (with the tables and the fenced code blocks)
and rendered with WeasyPrint. The figures are copied into a temporary
directory **downscaled** first: the original PNGs are 2-9 MB each and the PDF
has to stay a reasonable size for the submission archive.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/export_report_pdf.py
"""

from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "report.md"
HTML_PATH = ROOT / "docs" / "report.html"
PDF = ROOT / "docs" / "report.pdf"
FIGURES = ROOT / "outputs" / "figures"

MAX_WIDTH = 1500  # px, keeps the text readable and the file small
JPEG_QUALITY = 82

CSS = """
@page {
  size: A4;
  margin: 18mm 16mm 20mm 16mm;
  @bottom-center {
    content: counter(page) " / " counter(pages);
    font-size: 8pt;
    color: #666;
  }
}
body {
  font-family: "DejaVu Sans", "Helvetica Neue", Arial, sans-serif;
  font-size: 9.5pt;
  line-height: 1.45;
  color: #1b1b1b;
}
h1 { font-size: 19pt; border-bottom: 2px solid #333; padding-bottom: 4pt; }
h2 { font-size: 14pt; margin-top: 18pt; border-bottom: 1px solid #bbb; }
h3 { font-size: 11.5pt; margin-top: 14pt; }
h4 { font-size: 10pt; }
code, pre { font-family: "DejaVu Sans Mono", monospace; font-size: 8.3pt; }
pre {
  background: #f5f5f5;
  border-left: 3px solid #bbb;
  padding: 6pt 8pt;
  white-space: pre-wrap;
}
table {
  border-collapse: collapse;
  width: 100%;
  margin: 8pt 0 12pt 0;
  font-size: 8.6pt;
}
th, td { border: 1px solid #ccc; padding: 3pt 5pt; text-align: left; }
th { background: #f0f0f0; }
img { max-width: 100%; height: auto; display: block; margin: 8pt auto 2pt auto; }
blockquote {
  border-left: 3px solid #999;
  margin-left: 0;
  padding-left: 10pt;
  color: #444;
}
hr { border: none; border-top: 1px solid #ddd; }
"""


def _shrink(path: Path, target_dir: Path) -> Path:
    """Copy a figure into ``target_dir``, downscaled and as JPEG."""
    from PIL import Image

    target = target_dir / (path.stem + ".jpg")
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > MAX_WIDTH:
            height = round(image.height * MAX_WIDTH / image.width)
            image = image.resize((MAX_WIDTH, height), Image.LANCZOS)
        image.save(target, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return target


def main() -> int:
    if not REPORT.exists():
        print(f"report not found: {REPORT}")
        return 1

    text = REPORT.read_text()
    image_pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
    referenced = image_pattern.findall(text)
    print(f"{len(referenced)} figure(s) referenced")

    with tempfile.TemporaryDirectory(prefix="report-figures-") as tmp:
        tmp_dir = Path(tmp)
        mapping: dict[str, str] = {}
        for _, source in referenced:
            source_path = (REPORT.parent / source).resolve()
            if not source_path.exists():
                print(f"  missing figure: {source}")
                continue
            shrunk = _shrink(source_path, tmp_dir)
            mapping[source] = shrunk.name
        print(f"  {len(mapping)} figure(s) prepared")

        html_text = markdown.markdown(
            text,
            extensions=["tables", "fenced_code", "toc", "sane_lists"],
        )

        document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CUB-200 colorization and captioning — project report</title>
<style>{CSS}</style>
</head>
<body>
{html_text}
</body>
</html>
"""
        # The HTML in the repository keeps the original (relative) figure
        # paths; the rendered copy points at the shrunk figures.
        HTML_PATH.write_text(document)
        pdf_html = document
        for source, name in mapping.items():
            pdf_html = pdf_html.replace(f'src="{source}"', f'src="{name}"')
            pdf_html = pdf_html.replace(f'src="{Path(source).name}"', f'src="{name}"')

        html_path = tmp_dir / "report.html"
        html_path.write_text(pdf_html)

        # WeasyPrint is not a project dependency (it is a documentation tool),
        # so the CLI is used when the module is not importable.
        try:
            from weasyprint import HTML as WeasyPrintHTML

            WeasyPrintHTML(filename=str(html_path), base_url=str(tmp_dir)).write_pdf(
                str(PDF)
            )
        except ImportError:
            import subprocess

            subprocess.run(
                ["weasyprint", "-u", str(tmp_dir), str(html_path), str(PDF)],
                check=True,
            )

    size_mb = PDF.stat().st_size / 1e6
    print(f"PDF: {PDF} ({size_mb:.1f} MB)")
    print(f"HTML: {HTML_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
