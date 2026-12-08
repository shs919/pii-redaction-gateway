"""Experiment 1: use an LLM as the PII detector, scored exactly like the other detectors.

Usage:  python -m llm.llm_detector --provider openai        (or anthropic / ollama / mock)
        python -m llm.llm_detector --provider openai --limit 20   # quick trial run

The LLM returns the personal information it finds as verbatim strings; we locate
those strings in the prompt to get character positions, then save predictions to
results/predictions/<llm-tag>__<dataset>.jsonl. Afterwards run:  python -m eval.score

Note: this sends the SYNTHETIC prompts to the provider. That is fine here because
no real personal data exists in the dataset - and it is exactly what the gateway
would prevent for real data.
"""
import argparse
import json
import re
import time
from pathlib import Path

from llm.client import LLM, extract_json

ROOT = Path(__file__).resolve().parent.parent
DATASETS = {"standard": ROOT / "data/prompts.jsonl", "adversarial": ROOT / "data/adversarial.jsonl",
            "heldout": ROOT / "data/adversarial_heldout.jsonl"}

SYSTEM = """You are a privacy filter. Find every piece of personal information in the user's text that
could identify or contact a specific individual: people's names, email addresses, phone numbers,
Social Insurance Numbers, health card numbers, postal codes, credit card numbers and street addresses.
Include values that are disguised (spelled out in words, oddly spaced, written as "name at domain dot com").
Do NOT include cities, provinces, company or clinic names, order or ticket numbers, dates or money amounts.
Reply with JSON only: a list of objects {"value": <exact text as it appears>, "type": <one of PERSON,
EMAIL_ADDRESS, PHONE_NUMBER, CA_SIN, CA_OHIP, CA_POSTAL_CODE, CREDIT_CARD, STREET_ADDRESS>}.
Copy each value exactly, character for character. Reply [] if there is none."""


def locate(text, value):
    """All character spans where `value` occurs (exact, then case- and space-insensitive)."""
    value = value.strip()
    if not value:
        return []
    spans = [(m.start(), m.end()) for m in re.finditer(re.escape(value), text)]
    if not spans:
        loose = r"\s*".join(re.escape(c) for c in value if not c.isspace())
        spans = [(m.start(), m.end()) for m in re.finditer(loose, text, flags=re.IGNORECASE)]
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["openai", "anthropic", "ollama", "mock"])
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, help="only the first N prompts of each dataset (trial run)")
    a = ap.parse_args()
    llm = LLM(a.provider, a.model)
    out_dir = ROOT / "results/predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    unparsed = 0
    for name, path in DATASETS.items():
        rows = [json.loads(line) for line in open(path, encoding="utf-8")][: a.limit]
        out_path = out_dir / f"{llm.tag}__{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for i, row in enumerate(rows, 1):
                t0 = time.perf_counter()
                reply = llm.chat(SYSTEM, row["text"])
                ms = (time.perf_counter() - t0) * 1000
                items = extract_json(reply)
                if not isinstance(items, list):
                    unparsed += 1
                    items = []
                pred = []
                for it in items:
                    if isinstance(it, dict) and isinstance(it.get("value"), str):
                        for s, e in locate(row["text"], it["value"]):
                            pred.append({"start": s, "end": e, "label": str(it.get("type", "PII")), "score": 1.0})
                f.write(json.dumps({"id": row["id"], "ms": round(ms, 1), "pred": pred,
                                    "raw": reply[:2000]}, ensure_ascii=False) + "\n")
                if i % 25 == 0:
                    print(f"  {name}: {i}/{len(rows)}")
        print(f"saved {out_path.relative_to(ROOT)}")
    print(f"done: {llm.calls} LLM calls, {unparsed} replies could not be parsed as JSON")
    print("next: python -m eval.score")


if __name__ == "__main__":
    main()
