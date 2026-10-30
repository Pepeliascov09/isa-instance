"""Render a Markdown report (tables and images relative to it) to PDF.

Markdown -> HTML with the `markdown` package, then printed to A4 PDF by
Playwright's headless Chromium (both in the .venv-isa).

    .venv-isa/bin/python scripts/build_report_pdf.py reports/regression/resumo.md [--out X.pdf]
"""

import argparse
import sys
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 9.4pt;
       line-height: 1.32; color: #0b0b0b; }
h1 { font-size: 16pt; margin: 0 0 4pt 0; }
h2 { font-size: 12pt; margin: 12pt 0 4pt 0; border-bottom: 1px solid #c3c2b7; padding-bottom: 2pt; }
h3 { font-size: 10.5pt; margin: 8pt 0 3pt 0; }
p, li { margin: 3pt 0; }
ul { padding-left: 16pt; margin: 3pt 0; }
table { border-collapse: collapse; margin: 5pt 0 6pt 0; font-size: 8.6pt; }
th, td { border: 1px solid #d6d5cf; padding: 2pt 5pt; text-align: left; vertical-align: top; }
th { background: #f2f1ed; }
td.num, th.num { text-align: right; }
img { max-width: 100%; display: block; margin: 6pt auto; }
code { font-family: Menlo, monospace; font-size: 8.6pt; background: #f2f1ed; padding: 0 2pt; }
.small { font-size: 8.6pt; color: #52514e; }
.pagebreak { break-before: page; }
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    src = args.source.resolve()
    out = (args.out or src.with_suffix(".pdf")).resolve()
    body = markdown.markdown(src.read_text(), extensions=["tables", "md_in_html"])
    html = (f"<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    page_file = src.with_suffix(".html")
    page_file.write_text(html)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(page_file.as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(path=str(out), format="A4", print_background=True,
                 margin={"top": "16mm", "bottom": "16mm", "left": "15mm", "right": "15mm"})
        browser.close()
    page_file.unlink()
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
