"""Re-read the stored judge replies with the more tolerant parser (no new LLM calls).

Some judge replies were valid in content but not valid JSON (for example, unescaped quotes
inside the reason). This script re-parses the raw replies kept in utility_<llm>.jsonl. The
order of the two answers shown to the pairwise judge is rebuilt from the same random seed
that rejudge_utility.py used (one draw per prompt, in order).

Usage:  python -m llm.reparse_utility [--tag llm-anthropic-claude-haiku-5-5] [--seed 7]
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path
from statistics import mean

from llm.client import extract_json

OUT = Path(__file__).resolve().parents[1] / "results" / "utility"


def parse_score(raw):
    res = extract_json(raw or "", prefer="{")
    try:
        return int(res["score"])
    except (TypeError, KeyError, ValueError):
        m = re.search(r'"score"\s*:\s*([1-5])\b', raw or "")
        return int(m.group(1)) if m else None


def parse_winner(raw, a_is_redacted):
    res = extract_json(raw or "", prefer="{")
    w = res.get("winner") if isinstance(res, dict) else None
    if w is None:
        m = re.search(r'"winner"\s*:\s*"(A|B|tie)"', raw or "")
        w = m.group(1) if m else None
    if w not in ("A", "B", "tie"):
        return None
    return "tie" if w == "tie" else ("redacted" if (w == "A") == a_is_redacted else "original")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llm-anthropic-claude-haiku-5-5")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    src = OUT / f"utility_{a.tag}.jsonl"
    records = [json.loads(l) for l in open(src, encoding="utf-8")]
    rng = random.Random(a.seed)
    for r in records:
        flip = rng.random() < 0.5
        jr = r["judge_raw"]
        jr.setdefault("pair_A_is_redacted", flip)
        r["score_original"] = parse_score(jr["original"])
        r["score_redacted"] = parse_score(jr["redacted"])
        r["pairwise_winner"] = parse_winner(jr["pair"], jr["pair_A_is_redacted"])
    with open(src, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    so = [r["score_original"] for r in records if r["score_original"] is not None]
    sr = [r["score_redacted"] for r in records if r["score_redacted"] is not None]
    wins = {k: sum(r["pairwise_winner"] == k for r in records) for k in ("original", "redacted", "tie")}
    summary = {"llm": a.tag, "gateway": "gateway_lg", "n": len(records),
               "mean_score_original": round(mean(so), 3), "mean_score_redacted": round(mean(sr), 3),
               "pairwise_original_better": wins["original"], "pairwise_redacted_better": wins["redacted"],
               "pairwise_tie": wins["tie"],
               "scores_unreadable": 2 * len(records) - len(so) - len(sr),
               "pairwise_unreadable": sum(r["pairwise_winner"] is None for r in records),
               "answers_with_unrestored_placeholders": sum(bool(r["unrestored_placeholders"]) for r in records),
               "empty_redacted_answers": sum(not (r["answer_redacted_restored"] or "").strip() for r in records),
               "empty_original_answers": sum(not (r["answer_original"] or "").strip() for r in records)}
    with open(OUT / f"utility_summary_{a.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
