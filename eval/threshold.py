"""When should Nothi say "not found"? python -m eval.threshold

Every benchmark question has an answer, so a question without one is imitated by hiding
its relevant passages and looking at the best score that is left. Those leftovers are about the
same topic, so this shows what a score cannot do: tell "on topic" from "answers it".
"""

import json

import numpy as np

from .miracl import CACHE, load

if __name__ == "__main__":
    _, questions = load()
    saved = {}
    for part in CACHE.glob("rerank-*.json"):
        saved |= {int(k): v for k, v in json.loads(part.read_text()).items()}

    answerable, hidden = {}, {}
    for i, (_, relevant) in enumerate(questions):
        rows = saved[i][:10]
        if any(r in relevant for r, _ in rows):
            answerable[i] = max(s for _, s in rows)
        hidden[i] = max(s for r, s in rows if r not in relevant)

    def rates(threshold: float, half: int) -> tuple[float, float]:
        """(answered when an answer exists, answered when it does not)"""
        yes = [s >= threshold for i, s in answerable.items() if i % 2 == half]
        no = [s >= threshold for i, s in hidden.items() if i % 2 == half]
        return float(np.mean(yes)), float(np.mean(no))

    print("threshold | answerable kept | unanswerable wrongly answered   (even questions)")
    for threshold in np.arange(-3, 2.1, 0.5):
        print(f"{threshold:9.1f} | {rates(threshold, 0)[0]:15.2f} | {rates(threshold, 0)[1]:.2f}")
