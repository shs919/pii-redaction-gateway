# Privacy-Preserving PII Redaction for LLM Prompts

A gateway that sits between a user and a large language model (LLM). It finds personal
information in a prompt, replaces it with placeholders such as `<PERSON_1>` before the
prompt leaves the organisation, and puts the real values back into the LLM's answer.

```
"Email Priya Sharma, SIN 130 692 544"  ->  "Email <PERSON_1>, SIN <CA_SIN_1>"  ->  LLM
                                                       mapping stays local  ->  restore answer
```

All data in this project is **synthetic**. No real personal information is used.

---

## Folder layout

| Folder | What is in it |
|---|---|
| `data/` | `generate_dataset.py` and the generated datasets: `prompts.jsonl` (400 prompts, 878 labelled values), `adversarial.jsonl` (300 prompts with disguised PII, used while building the defences) and `adversarial_heldout.jsonl` (200 prompts with new disguises, kept unseen to test generalisation) |
| `gateway/` | The gateway (`gateway.py`), Canadian recognizers (`recognizers.py`: SIN, Ontario health number, postal code, street address) and obfuscation-aware recognizers (`obfuscation.py`) |
| `eval/` | Runs the offline detectors (`run_detectors.py`), scores them (`score.py`), audits the labels (`audit_labels.py`) and draws figures (`make_charts.py`) |
| `llm/` | The three LLM experiments, run by a team member with an API key or Ollama |
| `results/` | Scores (`summary.csv`, `per_label.csv`, `per_format.csv`, `label_confusion.csv`), error lists (`errors/`), label audit, offline re-identification results (`reid/`) and report figures (`figures/`) |
| `tests/` | Unit tests (17) |

---

## Setup (once, about 15 minutes)

1. Install **Python 3.11 or newer** from python.org. On Windows, tick "Add Python to PATH".
2. Open a terminal (Windows: *Command Prompt*; Mac: *Terminal*) in this folder and run:

```
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

Optional, only needed to re-run the transformer detector (about 450 MB):
`python -m spacy download en_core_web_trf`

3. Check everything works: `python -m pytest -q` should report all tests passed.

## Reproduce the offline results (no API key needed)

```
python data/generate_dataset.py      # same seed -> same dataset
python -m eval.run_detectors         # 6 detectors x 3 datasets (add --configs gateway_lg to run one)
python -m eval.score                 # writes results/*.csv
python -m eval.audit_labels          # checks every gold label (0 problems expected)
python -m llm.reidentification_test --provider offline --trials 200   # anonymity sets, no LLM
python -m eval.make_charts           # writes results/figures/*.png
```

---

## LLM experiments

The results in this repository were produced with **Claude Haiku 5.5** (`claude-haiku-5-5`,
Anthropic Messages API) on December 8, 2026. This model does not accept a temperature setting,
so `llm/client.py` falls back to the model's default sampling; a repeat run may differ slightly.

**One-click run on Windows:** put your key in a file named `.env` in this folder
(`ANTHROPIC_API_KEY=sk-ant-...`; never commit this file), then double-click `run_all.bat`.
It installs Python packages into `.venv`, runs the tests, a 5-prompt trial and all three
experiments, then re-scores and redraws the figures. Everything it prints goes to `run_log.txt`
(the log of the run behind these results is included). `check_key.bat` tests the key on its own.

Manual commands (replace `anthropic` with `openai` or `ollama` to use another provider):

| Step | Command | What it measures | Calls |
|---|---|---|---|
| 1 | `python -m llm.llm_detector --provider anthropic` | LLM as a PII detector, scored like the others | ~900 |
| 2 | `python -m llm.utility_test --provider anthropic` | Does redaction make answers less useful? (LLM judge + blind side-by-side) | ~500 |
| 3 | `python -m llm.reidentification_test --provider anthropic` | After redaction, can an LLM still tell who the prompt is about? | ~400 |

Then run `python -m eval.score` and `python -m eval.make_charts`.
A dry run that needs no key: `python -m llm.llm_detector --provider mock --limit 5`.

Human check: one person filled in `results/utility/human_rating_sheet.xlsx` without opening
`human_rating_key.csv`; `human_rating_results.csv` lines the human and judge verdicts up.

Note on the judge: the first utility run mis-read many judge replies (a JSON parsing bug counted
unreadable replies as ties). `python -m llm.rejudge_utility --provider anthropic` re-judged the same
stored answers with the fixed parser, and `python -m llm.reparse_utility` re-reads the stored raw
replies (no API calls) with a fallback for replies that are not valid JSON. `fix_run.bat` runs the
re-judge and the re-identification attack again; its log is `fix_log.txt`.

### LLM results

| Experiment | Result |
|---|---|
| LLM detector | Strict recall 100% (standard), 99.3% (adversarial dev), 100% (held-out); precision 100%; about 1.1 s per prompt (median) |
| Utility | LLM judge: mean score 4.25 (original) vs 4.02 (redacted); blind comparison: 54 original better, 17 ties, 28 redacted better (1 unreadable); 0 unrestored placeholders, 1 empty answer. Human rater (28 pairs, blind): 3.68 (original) vs 3.79 (redacted); agreed with the judge on 15 of 28 |
| Re-identification | LLM attacker with the standard gateway: 30% at k = 2 and 60% at k = 3, matching the best possible attacker; 4-12% with employers hidden |

---

## Offline results

Strict recall = share of personal values whose every letter and digit was hidden.
Leak rate = share of prompts in which at least one value was not fully hidden.
"Gateway+" adds the obfuscation-aware recognizers and the phone-shape filter.

| Detector | Standard: strict recall | Standard: precision | Standard: leak rate | Adversarial (dev) | Adversarial (held-out) | ms / prompt |
|---|---|---|---|---|---|---|
| Presidio default (spaCy CNN NER) | 78.4% | 96.3% | 43.0% | 24.7% | 41.0% | 7.1 |
| Rules only (regex + checksums) | 58.7% | 94.8% | 85.2% | 16.0% | 30.0% | 6.2 |
| Gateway, CNN NER | 98.1% | 96.9% | 4.7% | 30.7% | 49.0% | 6.3 |
| Gateway, transformer NER | 99.2% | 96.9% | 1.9% | 33.7% | 49.0% | 65.3 |
| Gateway+, CNN NER | 98.1% | 99.9% | 4.7% | 95.3% | 92.5% | 7.1 |
| **Gateway+, transformer NER** | **99.2%** | **99.9%** | **1.9%** | **99.0%** | **92.5%** | 66.2 |

Key findings:

1. **Canadian identifiers are the main gap in the off-the-shelf tool.** Presidio's default
   setup fully hid only 2% of SINs, 16% of postal codes and 2% of street addresses, and 51% of
   Ontario health numbers only because it mistook them for phone numbers. Checksum-validated
   recognizers raised every Canadian type to 100% and cut the leak rate from 43% to 4.7%.
2. **Checksums and shape rules prevent over-redaction.** Look-alike order and ticket numbers
   fail the Luhn check; the phone-shape filter removed 27 of 28 false alarms (precision 96.9% -> 99.9%).
3. **Disguised PII defeats pattern-based detection; targeted recognizers fix most of it.**
   Before: 31-34% hidden. After: 95-99% on the development set and 92.5% on the unseen held-out
   set. The gap between the two is the honest measure of generalisation; the remaining misses are
   surnames written "LAST, First" and postal codes written with a dot (`M5Y.6X6`).
4. **Name detection is uneven across name origins.** The CNN model hid 86% of Indian names vs
   98% of English-Canadian ones; the transformer narrows this (96%) at about 10x the time.
5. **Hiding direct identifiers is not enough.** With employer, city and job title left in, the
   best possible attacker identifies the person 52% of the time (random: 2.5%). Also hiding
   employers cuts this to 14% (`fig5_reidentification.png`).
