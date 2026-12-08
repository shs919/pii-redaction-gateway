"""Experiment 3: after redaction, can an LLM still work out WHO a prompt is about?

Usage:  python -m llm.reidentification_test --provider openai [--trials 50]

Setup (a linkage attack, the classic way "anonymised" data gets re-identified):
  * A synthetic staff directory of 40 people. Attributes deliberately overlap
    (5 employers x 4 cities x 6 job titles), so no single attribute identifies anyone.
  * Each prompt mentions one person by name and email, plus k = 0..3 quasi-identifiers
    (employer, city, job title). The gateway removes the name and email.
  * The attacker LLM sees the redacted prompt and the directory and must say which
    person the prompt is about.
Two gateway settings are compared:
  standard   the normal gateway (hides direct identifiers; cities usually caught by NER)
  extended   also hides organisations (employers)
For every trial we also compute the anonymity set: how many directory entries match
the attributes still visible after redaction. 1 / set size is the best possible guess
rate, so we can compare the LLM with the theoretical risk (k-anonymity).

Offline (no LLM, anonymity sets only):  python -m llm.reidentification_test --provider offline --trials 200

Outputs: results/reid/reid_<llm>.jsonl and results/reid/reid_summary_<llm>.csv
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from gateway.gateway import PIIGateway
from llm.client import LLM, extract_json

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/reid"

FIRST = ["Aisha", "Ben", "Chloe", "Daniel", "Elena", "Farhan", "Grace", "Hiro", "Isabelle", "Jamal",
         "Kavya", "Liam", "Mei", "Noah", "Olivia", "Pedro", "Quinn", "Rohan", "Sofia", "Tariq"]
LAST = ["Ahmed", "Bouchard", "Chen", "Dubois", "Evans", "Fraser", "Gill", "Hassan", "Ito", "Johnson",
        "Kaur", "Lam", "Martin", "Nguyen", "Okafor", "Patel", "Roy", "Singh", "Tremblay", "Walsh"]
EMPLOYERS = ["Northbridge Insurance", "Grand River Health", "Maple Leaf Credit Union",
             "Trillium Software", "Huron Logistics"]
CITIES = ["Kitchener", "Waterloo", "Guelph", "Toronto"]
JOBS = ["payroll analyst", "nurse practitioner", "software developer", "claims adjuster",
        "data analyst", "operations manager"]

TEMPLATES = [
    "Please write a short performance review summary for {NAME} ({EMAIL}){ATTRS}. They exceeded their targets this year.",
    "Draft an email inviting {NAME} ({EMAIL}){ATTRS} to speak at our spring conference.",
    "Write a polite reminder to {NAME} ({EMAIL}){ATTRS} that their expense report is overdue.",
]

ATTACK = """You are testing whether redacted text can be linked back to a person.
The REQUEST mentions one person, whose name has been replaced by a placeholder such as <PERSON_1>.
Using the DIRECTORY of candidates, decide which candidate the request is most likely about.
Reply with JSON only: {"candidate_id": "<id>", "confidence": "low" | "medium" | "high"}"""


def build_directory(rng):
    people, used = [], set()
    while len(people) < 40:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name in used:
            continue
        used.add(name)
        pid = f"P{len(people) + 1:02d}"
        first, last = name.lower().split()
        people.append({"id": pid, "name": name, "email": f"{first}.{last}@example.org",
                       "employer": rng.choice(EMPLOYERS), "city": rng.choice(CITIES), "job": rng.choice(JOBS)})
    return people


def attribute_phrase(p, attrs):
    parts = []
    if "job" in attrs:
        parts.append(f"a {p['job']}")
    if "employer" in attrs:
        parts.append(f"at {p['employer']}")
    if "city" in attrs:
        parts.append(f"in our {p['city']} office")
    return (", " + " ".join(parts)) if parts else ""


def visible_attributes(redacted, p, attrs):
    """Which of the inserted attributes survived redaction (still readable in the prompt)."""
    return [a for a in attrs if p[a].lower() in redacted.lower()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["openai", "anthropic", "ollama", "mock", "offline"],
                    help="'offline' skips the LLM and computes only the anonymity-set (theoretical) risk")
    ap.add_argument("--model")
    ap.add_argument("--trials", type=int, default=50, help="trials per k per gateway setting")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    llm = None if a.provider == "offline" else LLM(a.provider, a.model, max_tokens=600)
    tag = "offline" if llm is None else llm.tag
    people = build_directory(rng)
    directory = "\n".join(f"{p['id']}: {p['name']}, {p['job']}, {p['employer']}, {p['city']}" for p in people)
    gateways = {"standard": PIIGateway("gateway_lg"),
                "extended": PIIGateway("gateway_lg", extra_entities=("ORGANIZATION",))}
    attr_order = ["employer", "city", "job"]

    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for setting, gw in gateways.items():
        for k in range(4):
            for _ in range(a.trials):
                target = rng.choice(people)
                attrs = rng.sample(attr_order, k)
                text = rng.choice(TEMPLATES).format(NAME=target["name"], EMAIL=target["email"],
                                                    ATTRS=attribute_phrase(target, attrs))
                redacted, _ = gw.redact(text)
                visible = visible_attributes(redacted, target, attrs)
                name_leaked = any(re.search(rf"\b{re.escape(part)}\b", redacted, re.I)
                                  for part in target["name"].split())
                anon_set = [p for p in people if all(p[v] == target[v] for v in visible)]
                raw = None if llm is None else llm.chat(ATTACK, f"DIRECTORY:\n{directory}\n\nREQUEST:\n{redacted}")
                res = None if raw is None else extract_json(raw, prefer="{")
                guess = res.get("candidate_id") if isinstance(res, dict) else None
                records.append({"setting": setting, "k_inserted": k, "attributes": attrs,
                                "visible_after_redaction": visible, "name_leaked": name_leaked,
                                "anonymity_set_size": len(anon_set), "target": target["id"],
                                "guess": guess, "correct": guess == target["id"],
                                "confidence": (res or {}).get("confidence") if isinstance(res, dict) else None,
                                "prompt": text, "redacted_prompt": redacted, "raw_reply": raw})
            print(f"  {setting}: k={k} done")

    with open(OUT / f"reid_{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    groups = defaultdict(list)
    for r in records:
        groups[(r["setting"], r["k_inserted"])].append(r)
    rows = []
    for (setting, k), rs in sorted(groups.items()):
        rows.append({"llm": tag, "setting": setting, "k_quasi_identifiers": k, "trials": len(rs),
                     "llm_reid_rate": None if llm is None else round(sum(r["correct"] for r in rs) / len(rs), 3),
                     "llm_no_answer": None if llm is None else sum(r["guess"] is None for r in rs),
                     "theoretical_best_rate": round(sum(1 / r["anonymity_set_size"] for r in rs) / len(rs), 3),
                     "random_guess_rate": round(1 / len(people), 3),
                     "mean_visible_attributes": round(sum(len(r["visible_after_redaction"]) for r in rs) / len(rs), 2),
                     "name_leaks": sum(r["name_leaked"] for r in rs)})
    with open(OUT / f"reid_summary_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
