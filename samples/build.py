"""Print the sample documents to PDF with an installed Edge or Chrome.

python samples/build.py [folder for the PDFs]
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
STYLE = """<meta charset="utf-8"><style>
@page { size: A4; margin: 24mm 22mm } body { font: 12.5pt/1.75 Kalpurush, Georgia, serif }
h1 { font-size: 24pt; margin: 0 } h2 { font-size: 15pt; margin: 20pt 0 6pt; color: #14532d }
.s { color: #666; border-bottom: 2px solid #14532d; padding-bottom: 8pt } p { margin: 0 0 10pt }
section { break-after: page }</style>"""
BROWSERS = [
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
]


def build(source: Path, folder: Path) -> Path:
    browser = next(b for b in BROWSERS if b and Path(b).exists())
    target = (folder / source.stem).with_suffix(".pdf").resolve()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        page = Path(work) / "page.html"
        page.write_text(STYLE + source.read_text(encoding="utf-8"), encoding="utf-8")
        subprocess.run(
            [browser, "--headless", "--disable-gpu", f"--user-data-dir={work}/profile",
             "--no-pdf-header-footer", f"--print-to-pdf={target}", page.as_uri()],
            check=True, capture_output=True, timeout=60,
        )  # fmt: skip
    return target


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for source in sorted((HERE / "src").glob("*.html")):
        print(build(source, folder))
