"""Score detector predictions against the gold labels.

Usage:  python -m eval.score            # scores every file in results/predictions/

Metrics (all span-level, label-agnostic, because for privacy what matters is
whether the value was hidden, not what it was called):
  strict recall   a gold value counts as protected only if every letter/digit in it
                  is covered by predictions (a partly redacted SIN still leaks)
  lenient recall  a gold value counts as found if any prediction overlaps it
  precision       share of predicted spans that overlap a gold value; predictions
                  that only overlap an "ignore" span (city, organisation) are not counted
  F1              harmonic mean of precision and strict recall
  leak rate       share of prompts containing PII where at least one value is not
                  fully protected
  ms/prompt       mean detection time

Writes results/summary.csv, results/per_label.csv, results/per_format.csv
(recall by value format, name origin or evasion style), results/label_confusion.csv
and results/errors/<config>__<dataset>.jsonl (missed values and false alarms).
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = {"standard": ROOT / "data/prompts.jsonl", "adversarial": ROOT / "data/adversarial.jsonl",
        "heldout": ROOT / "data/adversarial_heldout.jsonl"}
PRED_DIR = ROOT / "results/predictions"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def fully_covered(text, gold, preds):
    covered = set()
    for p in preds:
        covered.update(range(max(p["start"], gold["start"]), min(p["end"], gold["end"])))
    return all(i in covered for i in range(gold["start"], gold["end"]) if text[i].isalnum())


def safe_div(a, b):
    return a / b if b else 0.0


def score(gold_rows, pred_rows):
    preds = {r["id"]: r for r in pred_rows}
    tot = Counter()
    per_label = defaultdict(Counter)
    per_format = defaultdict(Counter)
    confusion = defaultdict(Counter)
    errors = []
    ms = []
    for row in gold_rows:
        p = preds.get(row["id"], {"pred": [], "ms": 0})
        ms.append(p.get("ms", 0))
        pred, text = p["pred"], row["text"]
        leaked = False
        for g in row["spans"]:
            hits = [x for x in pred if overlaps(x, g)]
            strict = fully_covered(text, g, pred)
            per_label[g["label"]]["gold"] += 1
            per_label[g["label"]]["lenient"] += bool(hits)
            per_label[g["label"]]["strict"] += strict
            fk = (g["label"], g.get("format") or "-")
            per_format[fk]["gold"] += 1
            per_format[fk]["strict"] += strict
            tot["gold"] += 1
            tot["lenient"] += bool(hits)
            tot["strict"] += strict
            confusion[g["label"]][hits[0]["label"] if hits else "(missed)"] += 1
            if not strict:
                leaked = True
                errors.append({"id": row["id"], "type": "missed" if not hits else "partial",
                               "label": g["label"], "value": g["text"], "format": g.get("format"),
                               "predicted": [text[x["start"]:x["end"]] for x in hits], "text": text})
        for x in pred:
            if any(overlaps(x, g) for g in row["spans"]):
                tot["tp_pred"] += 1
            elif any(overlaps(x, i) for i in row.get("ignore", [])):
                tot["ignored_pred"] += 1
            else:
                tot["fp"] += 1
                errors.append({"id": row["id"], "type": "false_alarm", "label": x["label"],
                               "value": text[x["start"]:x["end"]], "text": text})
        if row["spans"]:
            tot["prompts_with_pii"] += 1
            tot["leaky_prompts"] += leaked
    precision = safe_div(tot["tp_pred"], tot["tp_pred"] + tot["fp"])
    strict_r = safe_div(tot["strict"], tot["gold"])
    summary = {
        "precision": precision,
        "recall_strict": strict_r,
        "recall_lenient": safe_div(tot["lenient"], tot["gold"]),
        "f1": safe_div(2 * precision * strict_r, precision + strict_r),
        "leak_rate": safe_div(tot["leaky_prompts"], tot["prompts_with_pii"]),
        "false_alarms": tot["fp"],
        "gold_values": tot["gold"],
        "ms_per_prompt": safe_div(sum(ms), len(ms)),
    }
    return summary, per_label, per_format, confusion, errors


def main():
    gold = {k: load(v) for k, v in DATA.items()}
    (ROOT / "results/errors").mkdir(parents=True, exist_ok=True)
    summary_rows, label_rows, format_rows, confusion_rows = [], [], [], []
    for f in sorted(PRED_DIR.glob("*.jsonl")):
        config, dataset = f.stem.split("__")
        s, per_label, per_format, confusion, errors = score(gold[dataset], load(f))
        summary_rows.append({"detector": config, "dataset": dataset, **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}})
        for label, c in sorted(per_label.items()):
            label_rows.append({"detector": config, "dataset": dataset, "label": label, "gold": c["gold"],
                               "recall_strict": round(safe_div(c["strict"], c["gold"]), 4),
                               "recall_lenient": round(safe_div(c["lenient"], c["gold"]), 4)})
        for (label, fmt), c in sorted(per_format.items()):
            format_rows.append({"detector": config, "dataset": dataset, "label": label, "format": fmt,
                                "gold": c["gold"], "recall_strict": round(safe_div(c["strict"], c["gold"]), 4)})
        for label, c in sorted(confusion.items()):
            for pred_label, n in c.most_common():
                confusion_rows.append({"detector": config, "dataset": dataset, "gold_label": label,
                                       "predicted_as": pred_label, "count": n})
        with open(ROOT / f"results/errors/{config}__{dataset}.jsonl", "w", encoding="utf-8") as out:
            for e in errors:
                out.write(json.dumps(e, ensure_ascii=False) + "\n")
    for name, rows in [("summary", summary_rows), ("per_label", label_rows), ("per_format", format_rows), ("label_confusion", confusion_rows)]:
        with open(ROOT / f"results/{name}.csv", "w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in summary_rows:
        print(f"{r['detector']:17s} {r['dataset']:12s} P={r['precision']:.3f} R(strict)={r['recall_strict']:.3f} "
              f"R(lenient)={r['recall_lenient']:.3f} F1={r['f1']:.3f} leak={r['leak_rate']:.3f} "
              f"FP={r['false_alarms']} {r['ms_per_prompt']:.1f}ms")


if __name__ == "__main__":
    main()
