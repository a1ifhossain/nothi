"""End-to-end check on the two sample documents: python -m eval.samples

These questions were written by the author, so this is a smoke test and not a benchmark.
"""

import json
import tempfile
from pathlib import Path

from nothi.library import Library
from nothi.models import Embedder, Reranker
from nothi.text import normalize

ROOT = Path(__file__).parents[1]

if __name__ == "__main__":
    questions = json.loads((ROOT / "eval/samples.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        library = Library(Path(folder) / "n.db", Embedder(), Reranker())
        for path in sorted((ROOT / "samples").glob("*.pdf")):
            library.add(path.name, path.read_bytes())
        right_page = right_text = refused = 0
        times = []
        for question, document, page, expected in questions:
            result, hits, timing = library.ask(question)
            times.append(sum(timing.values()))
            if document is None:
                refused += not result.found
                ok = not result.found
            else:
                first = hits[0].passage
                page_ok = result.found and (first.document, first.page) == (document, page)
                text_ok = page_ok and expected in normalize(result.text)
                right_page += page_ok
                right_text += text_ok
                ok = text_ok
            if not ok:
                print(
                    f"MISS {question}\n     score {hits[0].score:.2f}, {hits[0].passage.document}"
                    f" page {hits[0].passage.page}: {result.text[:150]!r}"
                )
        known = sum(q[1] is not None for q in questions)
        median = sorted(times)[len(times) // 2]
        print(
            f"right page {right_page}/{known}, quote contains the answer {right_text}/{known}, "
            f"refused {refused}/{len(questions) - known}, median {median} ms"
        )
