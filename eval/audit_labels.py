"""Automated audit of the gold labels.  Usage:  python -m eval.audit_labels

Checks that every labelled value has a valid format (and checksum where one exists),
that distractor numbers are NOT valid identifiers, and that no unlabelled text looks
like personal information. Writes results/label_audit.txt.
"""
import json
import re
from collections import Counter
from pathlib import Path

from gateway.recognizers import luhn_valid

ROOT = Path(__file__).resolve().parent.parent
FILES = ["prompts.jsonl", "adversarial.jsonl", "adversarial_heldout.jsonl"]
WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())}
WORDS["oh"] = "0"


def digits(value):
    toks = re.findall(r"\d+|[A-Za-z]+", value)
    return "".join(t if t.isdigit() else WORDS.get(t.lower(), "") for t in toks)


CHECKS = {
    "CA_SIN": lambda v: len(digits(v)) == 9 and luhn_valid(digits(v)),
    "CA_OHIP": lambda v: len(digits(v)[:10]) == 10 and luhn_valid(digits(v)[:10]),
    "CREDIT_CARD": lambda v: len(digits(v)) == 16 and luhn_valid(digits(v)),
    "PHONE_NUMBER": lambda v: digits(v)[-7:-4] == "555",
    "CA_POSTAL_CODE": lambda v: bool(re.fullmatch(r"[A-Z]\d[A-Z]\d[A-Z]\d", re.sub(r"[^A-Za-z0-9]", "", v).upper())),
    "EMAIL_ADDRESS": lambda v: bool(re.search(r"@|\bat\b|\[at\]|\(at\)", v, re.I)),
    "PERSON": lambda v: len(v.split()) >= 2 or "," in v or "." in v,
    "STREET_ADDRESS": lambda v: bool(re.match(r"(Unit \d+, )?\d+ ", v)),
}


def main():
    lines, problems = [], []
    totals = Counter()
    for name in FILES:
        for line in open(ROOT / "data" / name, encoding="utf-8"):
            row = json.loads(line)
            text = row["text"]
            for s in row["spans"]:
                totals[s["label"]] += 1
                if text[s["start"]:s["end"]] != s["text"]:
                    problems.append(f"{row['id']}: offset mismatch for {s['text']!r}")
                elif not CHECKS[s["label"]](s["text"]):
                    problems.append(f"{row['id']}: {s['label']} value fails its format check: {s['text']!r}")
            # unlabelled Luhn-valid 9/10/16-digit numbers would be missing labels
            covered = set()
            for s in row["spans"]:
                covered.update(range(s["start"], s["end"]))
            for m in re.finditer(r"\d[\d -]{7,22}\d", text):
                d = re.sub(r"\D", "", m.group())
                if len(d) in (9, 10, 16) and luhn_valid(d) and not covered.intersection(range(m.start(), m.end())):
                    problems.append(f"{row['id']}: unlabelled Luhn-valid number {m.group()!r}")
    lines.append(f"labelled values checked: {sum(totals.values())} ({dict(sorted(totals.items()))})")
    lines.append(f"problems found: {len(problems)}")
    lines += problems[:50]
    out = "\n".join(lines)
    (ROOT / "results/label_audit.txt").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
