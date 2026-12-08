"""Draw the report figures from results/.  Usage:  python -m eval.make_charts

Writes PNGs (200 dpi, print-ready) to results/figures/. Figures for the LLM experiments
are drawn automatically once their result files exist (results/utility, results/reid,
results/predictions/llm-*).
"""
import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results/figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#5a5a55", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical order: blue, orange, aqua
NAMES = {"presidio_default": "Presidio default", "rules_only": "Rules only",
         "gateway_lg": "Gateway (CNN NER)", "gateway_trf": "Gateway (transformer NER)",
         "gateway_lg_plus": "Gateway+ (CNN NER)", "gateway_trf_plus": "Gateway+ (transformer NER)"}
ORDER = ["presidio_default", "rules_only", "gateway_lg", "gateway_trf", "gateway_lg_plus", "gateway_trf_plus"]
DATASET_NAMES = {"standard": "Standard", "adversarial": "Adversarial (development)",
                 "heldout": "Adversarial (held-out)"}
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9ec5f4", "#3987e5", "#184f95", "#0d366b"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def rows(name):
    return list(csv.DictReader(open(ROOT / f"results/{name}.csv")))


def name_of(det):
    if det in NAMES:
        return NAMES[det]
    pretty = {"llm-anthropic-claude-haiku-5-5": "LLM detector (Claude Haiku 5.5)",
              "llm-openai-gpt-4o-mini": "LLM detector (GPT-4o mini)"}
    return pretty.get(det, "LLM detector (" + det.replace("llm-", "", 1) + ")")


def detectors_present(r):
    found = {x["detector"] for x in r}
    return [d for d in ORDER if d in found] + sorted(d for d in found if d not in ORDER)


def style(ax, title, xlabel, xmax=1.0):
    leg = ax.get_legend()
    rows_ = 0 if not leg else -(-len(leg.get_texts()) // leg._ncols)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5, fontweight="bold",
                 pad={0: 10, 1: 26}.get(rows_, 40))
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, xmax * 1.1)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def grouped_bars(ax, labels, series, fmt="{:.0%}", fontsize=8):
    """series: list of (name, values). Horizontal grouped bars with direct value labels."""
    n = len(series)
    h = 0.8 / n
    for k, (name, vals) in enumerate(series):
        off = (k - (n - 1) / 2) * h
        bars = ax.barh([i + off for i in range(len(labels))], vals, height=h * 0.9,
                       color=SERIES[k], label=name)
        for bar, v in zip(bars, vals):
            if v is not None:
                ax.text(v + 0.01 * ax.get_xlim()[1], bar.get_y() + bar.get_height() / 2, fmt.format(v),
                        va="center", fontsize=fontsize - 0.5, color=INK2)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n if n <= 2 else 2, fontsize=8,
              handlelength=1.2, borderaxespad=0.2)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def fig_overall():
    s = {(r["detector"], r["dataset"]): r for r in rows("summary")}
    dets = detectors_present(rows("summary"))
    fig, ax = plt.subplots(figsize=(6.5, 0.62 * len(dets) + 1.3))
    series = [(DATASET_NAMES[ds], [float(s[(d, ds)]["recall_strict"]) if (d, ds) in s else None for d in dets])
              for ds in ("standard", "adversarial", "heldout")]
    grouped_bars(ax, [name_of(d) for d in dets], series, fontsize=7.5)
    style(ax, "Share of personal values fully hidden, by detector", "Strict recall")
    save(fig, "fig1_recall_by_detector.png")


def fig_per_label():
    r = [x for x in rows("per_label") if x["dataset"] == "standard"]
    dets = detectors_present(r)
    labels = sorted({x["label"] for x in r})
    grid = [[float(next(x["recall_strict"] for x in r if x["label"] == l and x["detector"] == d))
             for d in dets] for l in labels]
    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    ax.imshow(grid, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if v > 0.55 else INK)
    ax.set_xticks(range(len(dets)), [name_of(d).replace(" (", "\n(") for d in dets], fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Strict recall by PII type (standard prompts)", loc="left", color=INK,
                 fontsize=10.5, fontweight="bold", pad=10)
    save(fig, "fig2_recall_by_type.png")


def fig_styles(dataset, filename, title, before="gateway_trf", after="gateway_trf_plus"):
    r = [x for x in rows("per_format") if x["dataset"] == dataset]
    keys = sorted({(x["label"], x["format"]) for x in r if x["detector"] == after},
                  key=lambda k: (k[0], k[1]))
    get = lambda d, k: next((float(x["recall_strict"]) for x in r
                             if x["detector"] == d and (x["label"], x["format"]) == k), None)
    n = {k: next(x["gold"] for x in r if (x["label"], x["format"]) == k) for k in keys}
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(keys) + 1.3))
    grouped_bars(ax, [f"{k[0]}: {k[1]} (n={n[k]})" for k in keys],
                 [("Before (Gateway)", [get(before, k) for k in keys]),
                  ("After (Gateway+)", [get(after, k) for k in keys])], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    style(ax, title, "Strict recall")
    save(fig, filename)


def fig_names():
    r = [x for x in rows("per_format") if x["dataset"] == "standard" and x["label"] == "PERSON"]
    origins = {"en_CA": "English-Canadian", "en_US": "American", "fr_CA": "French-Canadian",
               "en_IN": "Indian", "zh_CN": "Chinese (romanised)"}
    keys = [k for k in origins if any(x["format"] == k for x in r)]
    get = lambda d, k: float(next(x["recall_strict"] for x in r if x["detector"] == d and x["format"] == k))
    n = {k: next(x["gold"] for x in r if x["format"] == k) for k in keys}
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    grouped_bars(ax, [f"{origins[k]} (n={n[k]})" for k in keys],
                 [(NAMES["gateway_lg"], [get("gateway_lg", k) for k in keys]),
                  (NAMES["gateway_trf"], [get("gateway_trf", k) for k in keys])])
    style(ax, "Names fully hidden, by name origin", "Strict recall")
    save(fig, "fig4_names_by_origin.png")


def fig_reid():
    files = sorted(glob.glob(str(ROOT / "results/reid/reid_summary_*.csv")))
    if not files:
        return
    data = [r for f in files for r in csv.DictReader(open(f))]
    ks = sorted({int(r["k_quasi_identifiers"]) for r in data})
    llm_rows = [r for r in data if r["llm_reid_rate"] not in ("", "None")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
    for ax, setting, title in ((axes[0], "standard", "Standard gateway"),
                               (axes[1], "extended", "Gateway also hiding employers")):
        theo = [r for r in data if r["setting"] == setting and r["llm"] == "offline"] or \
               [r for r in data if r["setting"] == setting]
        tv = [float(next(r["theoretical_best_rate"] for r in theo if int(r["k_quasi_identifiers"]) == k)) for k in ks]
        series = [("Best possible guess (anonymity set)", tv)]
        lv = [next((float(r["llm_reid_rate"]) for r in llm_rows
                    if r["setting"] == setting and int(r["k_quasi_identifiers"]) == k), None) for k in ks]
        if any(v is not None for v in lv):
            series.append(("LLM attacker", lv))
        w = 0.8 / len(series)
        for j, (name, vals) in enumerate(series):
            xs = [k + (j - (len(series) - 1) / 2) * w for k in ks]
            bars = ax.bar(xs, [v or 0 for v in vals], width=w * 0.9, color=SERIES[j], label=name)
            for b, v in zip(bars, vals):
                if v is not None:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.0%}", ha="center",
                            fontsize=7, color=INK2)
        ax.axhline(1 / 40, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(ks[-1] + 0.45, 1 / 40 + 0.012, "random guess", fontsize=7, color=INK2, ha="right")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Quasi-identifiers in the prompt")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Re-identification rate")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.9),
               ncol=2, fontsize=7.5)
    fig.suptitle("After redaction, how often can the person be identified?", x=0.02, ha="left",
                 fontsize=10.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(FIG / "fig5_reidentification.png", dpi=200)
    plt.close(fig)


def fig_utility():
    files = sorted(glob.glob(str(ROOT / "results/utility/utility_summary_*.csv")))
    if not files:
        return
    r = list(csv.DictReader(open(files[-1])))[0]
    n = int(r["n"])
    vals = [int(r["pairwise_original_better"]) / n, int(r["pairwise_tie"]) / n,
            int(r["pairwise_redacted_better"]) / n]
    fig, ax = plt.subplots(figsize=(6.5, 2.0))
    left = 0
    for v, color, label in zip(vals, ["#eb6834", "#c3c2b7", "#2a78d6"],
                               ["Original prompt's answer better", "Tie", "Redacted prompt's answer better"]):
        ax.barh([0], [v], left=left, color=color, height=0.5, edgecolor=SURFACE, linewidth=2, label=label)
        if v >= 0.06:
            ax.text(left + v / 2, 0, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if color != "#c3c2b7" else INK)
        elif v > 0:
            ax.text(left + v / 2, -0.36, f"{v:.0%}", ha="center", va="top", fontsize=8, color=INK)
        left += v
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.axis("off")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5)
    ax.set_ylim(-0.6, 0.4)
    ax.set_title(f"Blind comparison of {n} answer pairs\nMean judge score: {float(r['mean_score_original']):.2f} "
                 f"(original prompt) vs {float(r['mean_score_redacted']):.2f} (redacted prompt)",
                 loc="left", fontsize=10, fontweight="bold", color=INK, pad=24)
    save(fig, "fig6_utility.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for old in FIG.glob("*.png"):
        old.unlink()
    fig_overall()
    fig_per_label()
    fig_styles("adversarial", "fig3a_adversarial_by_style.png",
               "Disguised PII, development set (transformer NER)")
    fig_styles("heldout", "fig3b_heldout_by_style.png",
               "Disguised PII, held-out set (transformer NER)")
    fig_names()
    fig_reid()
    fig_utility()
    print("figures written:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))
