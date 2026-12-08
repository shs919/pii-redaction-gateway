"""Re-run only the LLM judge on the answers already stored by utility_test.py.

The answers (and therefore the blinded human rating sheet) stay exactly as they were; only the
judge's scores and pairwise verdicts are recomputed. Raw judge replies are kept for checking.

Usage:  python -m llm.rejudge_utility --provider anthropic
"""
import argparse
import csv
import glob
import json
import random
from pathlib import Path
from statistics import mean

from llm.client import LLM
from llm.utility_test import judge_single, judge_pair

OUT = Path(__file__).resolve().parents[1] / "results" / "utility"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["openai", "anthropic", "ollama", "mock"])
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    judge = LLM(a.provider, a.model, max_tokens=600)
    src = OUT / f"utility_{judge.tag}.jsonl"
    records = [json.loads(l) for l in open(src, encoding="utf-8")]
    rng = random.Random(a.seed)
    for i, r in enumerate(records, 1):
        r["score_original"], raw_o = judge_single(judge, r["prompt"], r["answer_original"])
        r["score_redacted"], raw_r = judge_single(judge, r["prompt"], r["answer_redacted_restored"])
        r["pairwise_winner"], raw_p, flip = judge_pair(judge, r["prompt"], r["answer_original"],
                                                       r["answer_redacted_restored"], rng)
        r["judge_raw"] = {"original": raw_o, "redacted": raw_r, "pair": raw_p, "pair_A_is_redacted": flip}
        if i % 10 == 0:
            print(f"  {i}/{len(records)}")
    with open(src, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    so = [r["score_original"] for r in records if r["score_original"] is not None]
    sr = [r["score_redacted"] for r in records if r["score_redacted"] is not None]
    wins = {k: sum(r["pairwise_winner"] == k for r in records) for k in ("original", "redacted", "tie")}
    summary = {"llm": judge.tag, "gateway": "gateway_lg", "n": len(records),
               "mean_score_original": round(mean(so), 3) if so else None,
               "mean_score_redacted": round(mean(sr), 3) if sr else None,
               "pairwise_original_better": wins["original"], "pairwise_redacted_better": wins["redacted"],
               "pairwise_tie": wins["tie"],
               "scores_unreadable": 2 * len(records) - len(so) - len(sr),
               "pairwise_unreadable": sum(r["pairwise_winner"] is None for r in records),
               "answers_with_unrestored_placeholders": sum(bool(r["unrestored_placeholders"]) for r in records),
               "llm_calls": judge.calls}
    with open(OUT / f"utility_summary_{judge.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)
    print(json.dumps(summary, indent=2))
    bad = summary["scores_unreadable"] + summary["pairwise_unreadable"]
    if bad:
        sample = next(r["judge_raw"] for r in records
                      if r["score_original"] is None or r["score_redacted"] is None or r["pairwise_winner"] is None)
        print("WARNING: some judge replies could not be read. Example:", json.dumps(sample)[:600])


if __name__ == "__main__":
    main()
