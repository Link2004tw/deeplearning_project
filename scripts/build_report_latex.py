from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_TEX = ROOT / "docs" / "report.tex"
REPORT_PDF = ROOT / "docs" / "report.pdf"


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=False)
    if result.returncode != 0:
        print(f"Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)


def main() -> int:
    if not REPORT_TEX.exists():
        print(f"Report source not found: {REPORT_TEX}")
        return 1

    print("=== Step 1: Generate LaTeX table snippets ===")
    run([sys.executable, "scripts/build_report_tables.py", "--latex"])
    src_dir = ROOT / "outputs" / "tables"
    dst_dir = ROOT / "docs" / "outputs" / "tables"
    dst_dir.mkdir(parents=True, exist_ok=True)
    tables = sorted(src_dir.glob("*.tex"))
    for table in tables:
        shutil.copy2(table, dst_dir / table.name)
    print(f"mirrored {len(tables)} table snippets -> {dst_dir.relative_to(ROOT)}")

    print("=== Step 2: First pdflatex pass ===")
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=ROOT / "docs")

    print("=== Step 3: BibTeX (bibliography) ===")
    run(["bibtex", "report"], cwd=ROOT / "docs")

    print("=== Step 4: Second pdflatex pass ===")
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=ROOT / "docs")

    print("=== Step 5: Third pdflatex pass ===")
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=ROOT / "docs")

    if REPORT_PDF.exists():
        size_mb = REPORT_PDF.stat().st_size / 1e6
        print(f"\nPDF: {REPORT_PDF} ({size_mb:.1f} MB)")
        return 0
    else:
        print("PDF not produced!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
