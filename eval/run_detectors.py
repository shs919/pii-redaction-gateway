"""Run each offline detector configuration over the datasets and save its predictions.

Usage:  python -m eval.run_detectors [--configs presidio_default rules_only gateway_lg gateway_trf]

Writes results/predictions/<config>__<dataset>.jsonl with one line per prompt:
  {"id": ..., "pred": [{"start", "end", "label", "score"}], "ms": <milliseconds>}
The LLM detector (llm/llm_detector.py) writes the same format, so all detectors
are scored by the same code (eval/score.py).
"""
import argparse
import json
import time
from pathlib import Path

from gateway.gateway import CONFIGS, PIIGateway

ROOT = Path(__file__).resolve().parent.parent
DATASETS = {"standard": ROOT / "data/prompts.jsonl", "adversarial": ROOT / "data/adversarial.jsonl",
            "heldout": ROOT / "data/adversarial_heldout.jsonl"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    a = ap.parse_args()
    out_dir = ROOT / "results/predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for config in a.configs:
        gw = PIIGateway(config)
        gw.detect("Warm-up sentence for John Smith in Toronto.")  # exclude model loading from timing
        for name, path in DATASETS.items():
            rows = load(path)
            with open(out_dir / f"{config}__{name}.jsonl", "w", encoding="utf-8") as f:
                for row in rows:
                    t0 = time.perf_counter()
                    dets = gw.detect(row["text"])
                    ms = (time.perf_counter() - t0) * 1000
                    f.write(json.dumps({"id": row["id"], "ms": round(ms, 2), "pred": [
                        {"start": d.start, "end": d.end, "label": d.label, "score": round(d.score, 3)}
                        for d in dets]}) + "\n")
            print(f"{config:17s} {name:12s} {len(rows)} prompts done")


if __name__ == "__main__":
    main()
