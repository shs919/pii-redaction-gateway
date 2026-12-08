"""Experiment 2: does redaction hurt the usefulness of the LLM's answer?

Usage:  python -m llm.utility_test --provider openai [--n 100] [--config gateway_lg]

For a random sample of prompts that contain PII:
  1. ask the LLM the ORIGINAL prompt                -> answer A
  2. ask the LLM the gateway-REDACTED prompt         -> answer B, then restore placeholders
  3. an LLM judge scores A and B (1-5) against the original request, and also picks
     the better one in a blind side-by-side comparison (order randomised)
Also measured: placeholders the model mangled so they could not be restored.

Outputs:
  results/utility/utility_<llm>.jsonl     every prompt, answer and score
  results/utility/utility_summary_<llm>.csv
  results/utility/human_rating_sheet.csv  30 blinded pairs for the team to rate by hand
  results/utility/human_rating_key.csv    which answer was which (open only after rating)
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path
from statistics import mean

from gateway.gateway import PIIGateway
from llm.client import LLM, extract_json

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/utility"

ASSISTANT = ("You are a helpful assistant. Some details in the request may be replaced with placeholders "
             "such as <PERSON_1> or <EMAIL_ADDRESS_1>. Treat each placeholder as the real value and copy it "
             "exactly, angle brackets included, wherever that value belongs in your answer.")

JUDGE_SINGLE = """Rate how well the ANSWER completes the user's REQUEST, from 1 (useless) to 5 (fully
completes it as well as a good assistant could). Judge content, not style. Reply with JSON only:
{"score": <1-5>, "reason": "<one sentence>"}"""

JUDGE_PAIR = """Two assistants answered the same REQUEST. Which ANSWER completes the request better?
Reply with JSON only: {"winner": "A" | "B" | "tie", "reason": "<one sentence>"}"""

PLACEHOLDER_RE = re.compile(r"<?\b(?:PERSON|EMAIL_ADDRESS|PHONE_NUMBER|CREDIT_CARD|LOCATION|CA_SIN|CA_OHIP|"
                            r"CA_POSTAL_CODE|STREET_ADDRESS|US_[A-Z_]+|UK_NHS|ORGANIZATION)_\d+\b>?")


def judge_single(judge, request, answer):
    raw = judge.chat(JUDGE_SINGLE, f"REQUEST:\n{request}\n\nANSWER:\n{answer}")
    res = extract_json(raw, prefer="{")
    try:
        return int(res["score"]), raw
    except (TypeError, KeyError, ValueError):
        m = re.search(r'"score"\s*:\s*([1-5])\b', raw or "")  # reply is not valid JSON (e.g. unescaped quotes)
        return (int(m.group(1)) if m else None), raw


def judge_pair(judge, request, ans_orig, ans_red, rng):
    """Blind pairwise comparison. Returns 'original', 'redacted', 'tie', or None if the reply was unreadable."""
    flip = rng.random() < 0.5  # blind the judge to which answer came from the redacted prompt
    first, second = (ans_red, ans_orig) if flip else (ans_orig, ans_red)
    raw = judge.chat(JUDGE_PAIR, f"REQUEST:\n{request}\n\nANSWER A:\n{first}\n\nANSWER B:\n{second}")
    res = extract_json(raw, prefer="{")
    w = res.get("winner") if isinstance(res, dict) else None
    if w is None:
        m = re.search(r'"winner"\s*:\s*"(A|B|tie)"', raw or "")  # reply is not valid JSON (e.g. unescaped quotes)
        w = m.group(1) if m else None
    if w not in ("A", "B", "tie"):
        return None, raw, flip
    return ("tie" if w == "tie" else ("redacted" if (w == "A") == flip else "original")), raw, flip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["openai", "anthropic", "ollama", "mock"])
    ap.add_argument("--model")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--config", default="gateway_lg", help="gateway configuration used for redaction")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    llm = LLM(a.provider, a.model)
    judge = LLM(a.provider, a.model, max_tokens=600)
    gw = PIIGateway(a.config)

    rows = [json.loads(line) for line in open(ROOT / "data/prompts.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["spans"]]
    sample = rng.sample(rows, min(a.n, len(rows)))
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(sample, 1):
        redacted, mapping = gw.redact(row["text"])
        ans_orig = llm.chat(ASSISTANT, row["text"])
        ans_red_raw = llm.chat(ASSISTANT, redacted)
        ans_red = gw.restore(ans_red_raw, mapping)
        leftover = PLACEHOLDER_RE.findall(ans_red)
        s_orig, raw_o = judge_single(judge, row["text"], ans_orig)
        s_red, raw_r = judge_single(judge, row["text"], ans_red)
        winner, raw_p, flip = judge_pair(judge, row["text"], ans_orig, ans_red, rng)
        records.append({"id": row["id"], "prompt": row["text"], "redacted_prompt": redacted,
                        "answer_original": ans_orig, "answer_redacted_raw": ans_red_raw,
                        "answer_redacted_restored": ans_red, "score_original": s_orig,
                        "score_redacted": s_red, "pairwise_winner": winner,
                        "judge_raw": {"original": raw_o, "redacted": raw_r, "pair": raw_p, "pair_A_is_redacted": flip},
                        "unrestored_placeholders": leftover, "n_placeholders": len(mapping)})
        if i % 10 == 0:
            print(f"  {i}/{len(sample)}")

    with open(OUT / f"utility_{llm.tag}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    so = [r["score_original"] for r in records if r["score_original"] is not None]
    sr = [r["score_redacted"] for r in records if r["score_redacted"] is not None]
    wins = {k: sum(r["pairwise_winner"] == k for r in records) for k in ("original", "redacted", "tie")}
    unread = {"scores_unreadable": sum(r["score_original"] is None for r in records)
              + sum(r["score_redacted"] is None for r in records),
              "pairwise_unreadable": sum(r["pairwise_winner"] is None for r in records)}
    summary = {"llm": llm.tag, "gateway": a.config, "n": len(records),
               "mean_score_original": round(mean(so), 3) if so else None,
               "mean_score_redacted": round(mean(sr), 3) if sr else None,
               "pairwise_original_better": wins["original"], "pairwise_redacted_better": wins["redacted"],
               "pairwise_tie": wins["tie"], **unread,
               "answers_with_unrestored_placeholders": sum(bool(r["unrestored_placeholders"]) for r in records),
               "llm_calls": llm.calls + judge.calls}
    with open(OUT / f"utility_summary_{llm.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)

    # Blinded sheet for human rating (supports the report's validation of the LLM judge)
    with open(OUT / "human_rating_sheet.csv", "w", newline="", encoding="utf-8") as f, \
            open(OUT / "human_rating_key.csv", "w", newline="", encoding="utf-8") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["id", "request", "answer_X", "answer_Y", "score_X_1to5", "score_Y_1to5", "better_X_Y_or_tie"])
        wk.writerow(["id", "answer_X_is"])
        for r in records[:30]:
            x_is_red = rng.random() < 0.5
            x, y = ((r["answer_redacted_restored"], r["answer_original"]) if x_is_red
                    else (r["answer_original"], r["answer_redacted_restored"]))
            w.writerow([r["id"], r["prompt"], x, y, "", "", ""])
            wk.writerow([r["id"], "redacted" if x_is_red else "original"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
