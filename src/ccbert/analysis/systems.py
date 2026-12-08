"""Comparison of all systems on PubMed test (split 22) and SemMed test: encoders, LoRA, open LLMs and the API.

    uv run python scripts/16_compare_systems.py [--no_lora_figures]

Reads the outputs of scripts 04 (encoders), 05 (zero-shot LLMs), 06 (gemma-4-31B LoRA) and 07 (OpenAI API).
Writes outputs/analysis/systems/ (PubMed test) and outputs/analysis/systems/semmed/ (SemMed test).

The zero-shot LLMs and the API were run on all 800 PubMed sentences; the 300 test sentences are cut out by id.

  1. Metrics: accuracy, MCC, F1 (positive class), TPR, TNR for the encoders (2 training data x 12 configurations,
     10 seeds), the open LLMs (no thinking: 1 run; thinking: 10 generation seeds), the API (10 runs) and the LoRA
     (2 training data, 10 seeds). An unreadable answer counts as wrong.
  2. Bootstrap 95% CIs: test items are resampled (paired across systems) and, for multi-run systems, runs too.
  3. Paired bootstrap comparisons (difference, 95% CI, two-sided p, Holm within family and metric).
  4. Figures (point = mean over runs, error bar = SD over runs) and tables.
  --no_lora_figures: draw the figures without LoRA in <out>/no_lora/ (numbers are unchanged).

The best encoder configuration is selected on the test set itself (mean accuracy), which slightly favours it.

@Author: Mei Yoshikawa
"""
import os
import sys
import argparse
import contextlib
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbert.analysis import common
from ccbert.analysis import encoders
from ccbert.analysis import inputs

EXP_OUTPUT_DIR = str(inputs.ANALYSIS_DIR / "systems")

N_BOOT = 10000
BOOT_SEED = 0
# tpr = accuracy on positives (label 1, recall), tnr = accuracy on negatives (label 0, specificity)
METRICS = ["accuracy", "mcc", "f1", "tpr", "tnr"]
METRIC_LABEL = {"accuracy": "Accuracy", "mcc": "MCC", "f1": "F1 (positive)",
                "tpr": "TPR (recall on label 1)", "tnr": "TNR (recall on label 0)"}
BAR_METRICS = ["accuracy", "mcc", "f1"]   # one bar chart per metric; tpr/tnr are drawn side by side (plot_class_recall)
SEEDS = encoders.SEEDS_ALL
TRAIN_DATA = encoders.TRAIN_DATA
TRAIN_LABEL = encoders.TRAIN_LABEL
MODELS = encoders.MODELS
BEST_SELECT_METRIC = "accuracy"
N_TOP_DECODERS = 3
COLOR_TRAIN = encoders.COLOR_TRAIN
COLOR_INK = common.COLOR_INK
# Color scheme shared by the paper figures (see COLOR_TRAIN in encoders.py): encoder blue, LoRA green (lightness
# by training data), open LLMs orange (greedy light, thinking dark), API gray
COLOR_LORA = common.COLOR_LORA
COLOR_GREEDY = "#f5d48a"
COLOR_THINKING = "#E69F00"
COLOR_API = "#8c8c8c"
# TPR/TNR distinguish labels, not systems, so they use hues that do not clash with the system hues
# (blue, green, yellow-orange, gray): a muted purple and rose, separated in both hue and lightness
COLOR_TPR, COLOR_TNR = "#7B6AA8", "#E3A1A1"
# Open LLMs (scripts/05 output directory name, thinking mode). Thinking models use 10 generation seeds
DECODER_MODELS = [
    ("meta-llama_Llama-3.1-8B-Instruct", False),
    ("BioMistral_BioMistral-7B-DARE", False),
    ("Qwen_Qwen3-4B-Instruct-2507", False),
    ("google_medgemma-4b-it", False),
    ("google_gemma-4-E4B-it", False),
    ("google_gemma-4-12B-it", False),
    ("google_gemma-4-26B-A4B-it", False),
    ("google_gemma-4-31B-it", False),
    ("google_medgemma-27b-text-it", False),
    ("Qwen_Qwen3.8-27B-thinking", True),
    ("openai_gpt-oss-20b-thinking", True),
    ("Qwen_Qwen3.8-27B", False),
    ("google_gemma-4-31B-it-thinking", True),
]
# LoRA (scripts/06, gemma-4-31B, lr 5e-5, max length 2048, 10 seeds). base is the zero-shot model it is compared with
LORAS = {
    "31b": dict(base="google_gemma-4-31B-it", label="gemma-4-31B LoRA",
                seeds=SEEDS),
}
TESTS = encoders.TESTS
TEST_NAME = {"pubmed": "PubMed", "semmed": "SemMed"}
# PubMed outputs go directly into the output directory, SemMed outputs into semmed/
OUT_DIRS = {"pubmed": EXP_OUTPUT_DIR, "semmed": os.path.join(EXP_OUTPUT_DIR, "semmed")}
# Generation seeds of the thinking models
THINK_GEN_SEEDS = SEEDS
# Number of runs per API condition (scripts/07 --rep 0-9)
API_N_REPS = 10
API_CONDITIONS = ["gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5", "gpt-5-mini"]


# ============================================================================
#  1. Loading predictions
# ============================================================================
def load_encoder_preds(labels, test, split=22):
    """{(train_data, model): predictions (runs x 300)}. Rows are the test items (same order for the R and B formats)."""
    preds = {}
    for td in TRAIN_DATA:
        for model in MODELS:
            strategy = model.split("-")[0]
            y = labels[strategy][test]["label"].to_numpy().astype(int)
            runs = [inputs.read_pred(inputs.encoder_run_dir(split, td, model, seed), test, y) for seed in SEEDS]
            preds[(td, model)] = np.vstack(runs)
    return preds


def test_positions(test_df):
    """Positions of the 300 PubMed test items among the 800 PubMed items (corpus order); checks text/labels."""
    full = inputs.full_pubmed()
    pos = pd.Series(np.arange(len(full)), index=full["id"])
    missing = set(test_df["id"]) - set(full["id"])
    if missing:
        raise ValueError(f"{len(missing)} test ids are not in PubMed 800")
    idx = pos.loc[test_df["id"]].to_numpy()
    if not (np.array_equal(full["label"].to_numpy()[idx], test_df["label"].to_numpy())
            and np.array_equal(full["sentence"].to_numpy()[idx], test_df["sentence"].to_numpy())):
        raise ValueError("Sentences or labels of the test rows differ from PubMed 800")
    return full, idx


def load_decoder_preds(test_df):
    """{model: predictions (runs x 300)} and a parse summary. Input is the R format.
    The scripts/05 output (800 PubMed items) is put in corpus order, then the test positions are extracted."""
    full, idx = test_positions(test_df)
    y_full = full["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for model, thinking in DECODER_MODELS:
        files = ([(g, f"results_genseed{g}.csv") for g in THINK_GEN_SEEDS] if thinking else [(0, "results.csv")])
        runs = []
        for gen_seed, fname in files:
            path = inputs.zeroshot_path(model, "pubmed", fname)
            res = inputs.read_llm(path)
            if len(res) != len(full) or set(res["id"]) != set(full["id"]):
                raise ValueError(f"Rows do not match PubMed 800: {path}")
            res = res.set_index("id").loc[full["id"]]
            if (not np.array_equal(res["label"].to_numpy().astype(int), y_full)
                    or not np.array_equal(res["sentence"].to_numpy(), full["sentence"].to_numpy())):
                raise ValueError(f"Sentences or labels do not match PubMed 800: {path}")
            pred = inputs.parse_outputs(res)[idx]
            y = y_full[idx]
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # unparseable answers count as wrong
            parse_rows.append(dict(model=model, thinking=thinking, gen_seed=gen_seed, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[model] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


def load_decoder_preds_semmed(test_df):
    """SemMed test: scripts/05 generates SemMed test directly, so only check that the row order matches test_df."""
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for model, thinking in DECODER_MODELS:
        files = ([(g, f"results_genseed{g}.csv") for g in THINK_GEN_SEEDS] if thinking else [(0, "results.csv")])
        runs = []
        for gen_seed, fname in files:
            path = inputs.zeroshot_path(model, "semmed", fname)
            res = inputs.read_llm(path)
            if (not np.array_equal(res["id"].to_numpy(), test_df["id"].to_numpy())
                    or not np.array_equal(res["label"].to_numpy().astype(int), y)
                    or not np.array_equal(res["sentence"].to_numpy(), test_df["sentence"].to_numpy())):
                raise ValueError(f"Rows do not match SemMed test: {path}")
            pred = inputs.parse_outputs(res)
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # unparseable answers count as wrong
            parse_rows.append(dict(model=model, thinking=thinking, gen_seed=gen_seed, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[model] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


def load_lora_preds(test_df, test):
    """{"lora<size>:<train_data>": predictions (seeds x 300)} and a parse summary; checks the id/text/label order."""
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for size, td in itertools.product(LORAS, TRAIN_DATA):
        runs = []
        for seed in LORAS[size]["seeds"]:
            path = inputs.lora_path(td, seed, test)
            res = inputs.read_llm(path)
            if (not np.array_equal(res["id"].to_numpy(), test_df["id"].to_numpy())
                    or not np.array_equal(res["label"].to_numpy().astype(int), y)
                    or not np.array_equal(res["sentence"].to_numpy(), test_df["sentence"].to_numpy())):
                raise ValueError(f"Rows do not match {test} test: {path}")
            pred = inputs.parse_outputs(res)
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # unparseable answers count as wrong
            parse_rows.append(dict(model=f"lora{size}:{td}", thinking=False, gen_seed=seed, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[f"lora{size}:{td}"] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


def read_api(cond, test, rep, test_df):
    """One API run in test_df row (id) order. For PubMed, the test ids are taken from the 800-item results."""
    path = inputs.api_path(cond, test, rep)
    res = inputs.read_llm(path)
    if not res["id"].is_unique or not set(test_df["id"]) <= set(res["id"]):
        raise ValueError(f"Test ids are missing in {path}")
    res = res.set_index("id").loc[test_df["id"]].reset_index()
    if (not np.array_equal(res["label"].to_numpy().astype(int), test_df["label"].to_numpy().astype(int))
            or not np.array_equal(res["sentence"].to_numpy(), test_df["sentence"].to_numpy())):
        raise ValueError(f"Rows do not match {test} test (sentence or label): {path}")
    return res


def load_api_preds(test_df, test):
    """{condition: predictions (runs x 300)} and a parse summary.
    Every condition has API_N_REPS runs (fails if a file is missing)."""
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for cond in API_CONDITIONS:
        runs = []
        for r in range(API_N_REPS):
            res = read_api(cond, test, r, test_df)
            pred = inputs.parse_outputs(res)
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # unparseable answers count as wrong
            parse_rows.append(dict(model=f"api:{cond}", thinking=None, gen_seed=r, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[cond] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


# ============================================================================
#  2. Metrics and bootstrap
# ============================================================================
def metrics_from_counts(tp, fp, fn, tn):
    """Accuracy, MCC and F1 from confusion counts (arrays OK); 0 if a denominator is 0 (like sklearn zero_division)."""
    n = tp + fp + fn + tn
    acc = (tp + tn) / n
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den, dtype=float), where=den > 0)
    f1_den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, f1_den, out=np.zeros_like(f1_den, dtype=float), where=f1_den > 0)
    tpr = np.divide(tp, tp + fn, out=np.zeros_like(n, dtype=float), where=(tp + fn) > 0)
    tnr = np.divide(tn, tn + fp, out=np.zeros_like(n, dtype=float), where=(tn + fp) > 0)
    return {"accuracy": acc, "mcc": mcc, "f1": f1, "tpr": tpr, "tnr": tnr}


def run_metrics(pred, y, weights):
    """weights: (B x 300) per-item weights (resampling counts). Returns (B x runs) per metric."""
    pos, neg = (y == 1).astype(float), (y == 0).astype(float)
    p1 = (pred == 1).astype(float).T   # (300 x runs)
    p0 = 1.0 - p1
    tp = weights @ (p1 * pos[:, None])
    fp = weights @ (p1 * neg[:, None])
    fn = weights @ (p0 * pos[:, None])
    tn = weights @ (p0 * neg[:, None])
    return metrics_from_counts(tp, fp, fn, tn)


def point_estimate(pred, y):
    """Metrics averaged over runs (same definition as the encoder 10-seed and thinking 10-generation-seed means)."""
    m = run_metrics(pred, y, np.ones((1, len(y))))
    return {k: float(v.mean()) for k, v in m.items()}


def bootstrap(pred, y, item_weights, rng):
    """(B,) bootstrap distribution per metric. Items are resampled jointly for all systems, runs per system."""
    m = run_metrics(pred, y, item_weights)
    n_runs = pred.shape[0]
    if n_runs == 1:
        return {k: v[:, 0] for k, v in m.items()}
    run_w = rng.multinomial(n_runs, np.full(n_runs, 1 / n_runs), size=item_weights.shape[0]) / n_runs
    return {k: (v * run_w).sum(axis=1) for k, v in m.items()}


def boot_p(diff):
    """Two-sided paired-bootstrap p (2 x fraction of samples on the zero side of the difference, +1 correction)."""
    b = len(diff)
    lo = (np.sum(diff <= 0) + 1) / (b + 1)
    hi = (np.sum(diff >= 0) + 1) / (b + 1)
    return min(1.0, 2 * min(lo, hi))


def compare(family, a_name, b_name, point, boot):
    rows = []
    for metric in METRICS:
        diff = boot[a_name][metric] - boot[b_name][metric]
        rows.append(dict(family=family, a=a_name, b=b_name, metric=metric,
                         diff=point[a_name][metric] - point[b_name][metric],
                         ci_lo=float(np.percentile(diff, 2.5)), ci_hi=float(np.percentile(diff, 97.5)),
                         p=boot_p(diff)))
    return rows


# ============================================================================
#  Figures
# ============================================================================
# ============================================================================
#  Tables (same numbers as the figures, as "mean ± SD"; written as CSV, LaTeX (booktabs) and Markdown)
# ============================================================================
TABLE_METRICS = ["accuracy", "mcc", "f1", "tpr", "tnr"]
TABLE_METRICS_MAIN = ["accuracy", "mcc"]
TABLE_METRIC_HEAD = {"accuracy": "Accuracy", "mcc": "MCC", "f1": "F1", "tpr": "TPR", "tnr": "TNR"}


def fmt_mean_sd(mean, sd, n_runs):
    """Single-run systems have no SD, so only the mean is written."""
    if n_runs > 1:
        if not np.isfinite(sd):
            raise ValueError(f"SD is missing for a system with {n_runs} runs")
        return f"{mean:.3f} ± {sd:.3f}"
    return f"{mean:.3f}"


def system_label(name):
    """Map a system name (e.g. enc:pubmed:R-ENT-CPT) to the table's (group, name)."""
    kind, rest = name.split(":", 1)
    if kind == "enc":
        td, model = rest.split(":")
        return f"Encoder ({TRAIN_LABEL[td]})", model
    if kind.startswith("lora"):
        return "LoRA", f"{LORAS[kind[4:]]['label']} ({TRAIN_LABEL[rest]})"
    if kind == "dec":
        return "Open LLM (QA4RE)", rest.split("_", 1)[1]   # drop the organization prefix, as in the figures
    if kind == "api":
        return "OpenAI API (QA4RE)", rest
    raise ValueError(f"Unknown system kind: {name}")


def write_table(rows, cols, path_base, caption):
    """rows: list of dict(group, name, n_runs, <col>=str). cols: (column key, header). Writes CSV, .tex and .md."""
    df = pd.DataFrame(rows).drop(columns="_td", errors="ignore")   # internal column for the main-text table
    df.to_csv(path_base + ".csv", index=False)
    heads = ["System", "Runs"] + [h for _, h in cols]
    md = [f"<!-- {caption} -->", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
           "\\begin{tabular}{l r " + "c " * len(cols) + "}", "\\toprule",
           " & ".join(heads) + " \\\\", "\\midrule"]
    prev = None
    for r in rows:
        if r["group"] != prev:
            md.append(f"| **{r['group']}** |" + " |" * (len(heads) - 1))
            if prev is not None:
                tex.append("\\midrule")
            tex.append(f"\\multicolumn{{{len(heads)}}}{{l}}{{\\textit{{{r['group']}}}}} \\\\")
            prev = r["group"]
        cells = [str(r["name"]), str(r["n_runs"])] + [r[k] for k, _ in cols]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("±", "$\\pm$").replace("_", "\\_") for c in cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(path_base + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(path_base + ".tex", "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print(f"[Info] Saved {path_base}.csv/.md/.tex")


def write_system_table(summary, order, test, out_dir, best):
    """All systems x 5 metrics (mean ± SD over runs). order is the order of system names in the table."""
    s = summary.set_index(["system", "metric"])
    rows = []
    for name in order:
        group, label = system_label(name)
        n = int(s.loc[(name, "accuracy"), "n_runs"])
        rows.append(dict(group=group, name=label, n_runs=n, _td=group[len("Encoder ("):-1] if name.startswith("enc:") else None,
                         **{k: fmt_mean_sd(s.loc[(name, k), "point"], s.loc[(name, k), "sd_runs"], n)
                            for k in TABLE_METRICS}))
    write_table(rows, [(k, TABLE_METRIC_HEAD[k]) for k in TABLE_METRICS],
                os.path.join(out_dir, "table_all_systems"),
                f"Performance on {TEST_NAME[test]} test (n=300). Mean $\\pm$ SD over runs; "
                f"single-run systems show the value only.")
    # The main-text table has only Accuracy and MCC; the 5-metric version is for the SI.
    # All 12 encoder configurations are in the encoder analysis tables (scripts/15), so the main-text table
    # keeps only the best configuration per training data
    keep = {f"enc:{td}:{m}" for td, m in best.items()}
    rows = [r for name, r in zip(order, rows) if not name.startswith("enc:") or name in keep]
    for r in rows:
        if r["group"].startswith("Encoder"):
            r["group"] = "Encoder (best configuration)"
            r["name"] = f"{r['name']} ({r.pop('_td')})"
    write_table(rows, [(k, TABLE_METRIC_HEAD[k]) for k in TABLE_METRICS_MAIN],
                os.path.join(out_dir, "table_all_systems_main"),
                f"Performance on {TEST_NAME[test]} test (n=300). Mean $\\pm$ SD over runs; "
                f"single-run systems show the value only.")


def draw_run_points(ax, xs, names, metric, by_run, width):
    """Overlay per-run values as dots on systems with 2+ runs. Does nothing if by_run is None.
    Dots are jittered within the bar width with a fixed seed, so the figure is reproducible."""
    if by_run is None:
        return
    rng = np.random.default_rng(0)
    for x0, name in zip(xs, names):
        vals = np.asarray(by_run[name][metric])
        if len(vals) < 2:
            continue
        jitter = rng.uniform(-width * 0.3, width * 0.3, size=len(vals))
        ax.scatter(x0 + jitter, vals, s=5, color="#333333", alpha=0.55, linewidths=0, zorder=4)


def label_tops(s, names, metric, by_run):
    """Height of value labels: max of mean+SD and, if dots are drawn, the largest run (to clear the dots)."""
    tops = (s["point"] + s["sd_runs"].fillna(0)).to_numpy(copy=True)
    if by_run is not None:
        tops = np.maximum(tops, [np.max(by_run[n][metric]) for n in names])
    return tops


def layout(best, dec_order, api_order, show_lora):
    """Figure order (best encoder, LoRA, open LLMs, API). Returns names, x labels, colors, separator positions."""
    thinking = dict(DECODER_MODELS)
    lora_tds = list(itertools.product(LORAS, TRAIN_DATA)) if show_lora else []
    names = ([f"enc:{td}:{best[td]}" for td in TRAIN_DATA] + [f"lora{size}:{td}" for size, td in lora_tds]
             + [f"dec:{m}" for m in dec_order] + [f"api:{c}" for c in api_order])
    labels = ([f"{best[td]}\n({TRAIN_LABEL[td]})" for td in TRAIN_DATA]
              + [f"{LORAS[size]['label']}\n({TRAIN_LABEL[td]})" for size, td in lora_tds]
              + [m.split("_", 1)[1] for m in dec_order] + api_order)
    colors = ([COLOR_TRAIN[td] for td in TRAIN_DATA] + [COLOR_LORA[td] for _, td in lora_tds]
              + [COLOR_THINKING if thinking[m] else COLOR_GREEDY for m in dec_order] + [COLOR_API] * len(api_order))
    bounds = [len(TRAIN_DATA)] + ([len(TRAIN_DATA) + len(lora_tds)] if lora_tds else [])
    if api_order:
        bounds.append(len(TRAIN_DATA) + len(lora_tds) + len(dec_order))
    return names, labels, colors, bounds


def plot_best_vs_decoder(summary, best, dec_order, api_order, metric, test, out_dir, show_lora, by_run=None):
    names, labels, colors, bounds = layout(best, dec_order, api_order, show_lora)
    s = summary[summary.metric == metric].set_index("system").loc[names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.bar(x, s["point"], width=0.75, color=colors, edgecolor="white", linewidth=2, zorder=2)
    # Error bars are the SD over runs (NaN for single-run systems, so none is drawn)
    multi = s["sd_runs"].notna().to_numpy()
    ax.errorbar(x[multi], s["point"][multi], yerr=s["sd_runs"][multi].to_numpy(), fmt="none",
                ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
    draw_run_points(ax, x, names, metric, by_run, 0.75)
    tops = label_tops(s, names, metric, by_run)
    for i, v in enumerate(s["point"]):
        ax.text(i, tops[i] + 0.015, f"{v:.3f}", ha="center", fontsize=7, color=COLOR_INK)
    for b in bounds:
        ax.axvline(b - 0.5, color=COLOR_INK, lw=0.8)
    # Fix the side margins to the bar width (autoscaling leaves a gap on the left)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_TRAIN[td], label=f"encoder: {TRAIN_LABEL[td]} (10 seeds)")
               for td in TRAIN_DATA]
    if show_lora:
        handles += [plt.Rectangle((0, 0), 1, 1, fc=COLOR_LORA[td], ec="white",
                                  label=f"LLM LoRA: {TRAIN_LABEL[td]} ({len(v['seeds'])} seeds)")
                    for v in LORAS.values() for td in TRAIN_DATA]
    handles += [plt.Rectangle((0, 0), 1, 1, color=COLOR_GREEDY, label="LLM, no thinking (1 run)"),
                plt.Rectangle((0, 0), 1, 1, color=COLOR_THINKING,
                              label=f"LLM, thinking ({len(THINK_GEN_SEEDS)} seeds)")]
    if api_order:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=COLOR_API, label=f"OpenAI API ({API_N_REPS} runs)"))
    # Put the legend above the axes (below the title) so it does not cover the bars
    ax.legend(handles=handles, fontsize=7, frameon=False, ncol=(len(handles) + 1) // 2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    # No title, since this is a paper figure (described in the caption)
    fig.tight_layout()
    path = os.path.join(out_dir, f"best_encoder_vs_decoder_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_class_recall(summary, best, dec_order, api_order, test, out_dir, show_lora, by_run=None):
    """Side-by-side bars of accuracy on positives (TPR) and negatives (TNR) per system. Error bars: SD over runs."""
    names, labels, _, bounds = layout(best, dec_order, api_order, show_lora)
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(15, 4.8))
    for off, metric, color in [(-w / 2, "tpr", COLOR_TPR), (w / 2, "tnr", COLOR_TNR)]:
        s = summary[summary.metric == metric].set_index("system").loc[names]
        ax.bar(x + off, s["point"], width=w, color=color, edgecolor="white", linewidth=1,
               label=METRIC_LABEL[metric], zorder=2)
        multi = s["sd_runs"].notna().to_numpy()
        ax.errorbar((x + off)[multi], s["point"][multi], yerr=s["sd_runs"][multi].to_numpy(), fmt="none",
                    ecolor=COLOR_INK, capsize=2, lw=0.8, zorder=3)
        draw_run_points(ax, x + off, names, metric, by_run, w)
        tops = label_tops(s, names, metric, by_run)
        for i, v in enumerate(s["point"]):
            ax.text(x[i] + off, tops[i] + 0.015, f"{v:.2f}", ha="center", fontsize=6, color=COLOR_INK)
    for b in bounds:
        ax.axvline(b - 0.5, color=COLOR_INK, lw=0.8)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall within each label")
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # No title, since this is a paper figure (described in the caption)
    fig.tight_layout()
    path = os.path.join(out_dir, "class_recall.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_abstract(summary, best, dec_order, api_order, test, out_dir, lora_size, by_run=None):
    """Accuracy bar chart for the abstract: best encoder (per training data), LoRA (lora_size; omitted if None),
    best open LLM and best API, one bar each; arrows show the gain from adding training data. Error bars: SD over runs.
    Output: abstract_accuracy.png (with the 31B LoRA, or without LoRA)."""
    show_lora = lora_size is not None
    bars = [(f"enc:{td}:{best[td]}", "Encoder" + ("\n+ SemMed" if td == "pubmed_semmed" else ""),
             COLOR_TRAIN[td]) for td in TRAIN_DATA]
    if show_lora:
        lora_name = "LoRA"
        bars += [(f"lora{lora_size}:{td}", lora_name + ("\n+ SemMed" if td == "pubmed_semmed" else ""),
                  COLOR_LORA[td]) for td in TRAIN_DATA]
    open_llm = dec_order[0]
    thinking = dict(DECODER_MODELS)
    bars.append((f"dec:{open_llm}", f"Open LLM\n({open_llm.split('_', 1)[1].removesuffix('-thinking')})",
                 COLOR_THINKING if thinking[open_llm] else COLOR_GREEDY))
    if api_order:
        bars.append((f"api:{api_order[0]}", f"API LLM\n({api_order[0]})", COLOR_API))
    names = [b[0] for b in bars]
    s = summary[summary.metric == "accuracy"].set_index("system").loc[names]
    x = np.arange(len(bars))
    fig, ax = plt.subplots(figsize=(1.15 * len(bars) + 0.8, 3.6))
    ax.bar(x, s["point"], width=0.72, color=[b[2] for b in bars], zorder=2)
    multi = s["sd_runs"].notna().to_numpy()
    ax.errorbar(x[multi], s["point"][multi], yerr=s["sd_runs"][multi].to_numpy(), fmt="none",
                ecolor=COLOR_INK, capsize=4, lw=1.2, zorder=3)
    draw_run_points(ax, x, names, "accuracy", by_run, 0.72)
    tops = label_tops(s, names, "accuracy", by_run)
    for i, v in enumerate(s["point"]):
        ax.text(i, tops[i] + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=COLOR_INK)
    # Arrows show the change from adding SemMed to the training data (PubMed only -> +SemMed)
    pairs = [(0, 1, COLOR_TRAIN["pubmed_semmed"])] + ([(2, 3, COLOR_LORA["pubmed_semmed"])] if show_lora else [])
    for a, b, color in pairs:
        # Use the difference of the displayed values (rounded to 3 decimals) so it matches what readers compute
        diff = (round(s["point"].iloc[b], 3) - round(s["point"].iloc[a], 3)) * 100
        y0 = max(tops[a], tops[b]) + 0.085
        ax.annotate("", xy=(b, y0), xytext=(a, y0 - 0.02),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, connectionstyle="arc3,rad=-0.3"))
        ax.text((a + b) / 2, y0 + 0.05, f"{diff:+.1f} pt", ha="center", va="center", fontsize=10,
                fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=color, ec="none"))
    # Axis is 0-1; the extra headroom is only for the arrows, so ticks and spine stop at 1.0
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.spines["left"].set_bounds(0, 1)
    ax.set_ylabel("Accuracy", fontsize=11, fontweight="bold")
    ax.set_xticks(x, [b[1] for b in bars], fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(out_dir, "abstract_accuracy.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


# ============================================================================
#  Main
# ============================================================================
def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Compare encoders, LoRA, open LLMs and APIs on PubMed/SemMed test.")
    parser.add_argument("--no_lora_figures", action="store_true",
                        help="Draw figures without LoRA into <output>/no_lora/ (numbers, CSVs, report unchanged).")
    args = parser.parse_args()
    labels = encoders.load_labels()
    for test in TESTS:
        analyze(labels, test, show_lora=not args.no_lora_figures)


def analyze(labels, test, show_lora):
    out_dir = OUT_DIRS[test]
    fig_dir = out_dir if show_lora else os.path.join(out_dir, "no_lora")
    os.makedirs(fig_dir, exist_ok=True)
    test_df = labels["R"][test]
    y = test_df["label"].to_numpy().astype(int)

    systems = {f"enc:{td}:{m}": p for (td, m), p in load_encoder_preds(labels, test).items()}
    if test == "pubmed":
        dec_preds, parse = load_decoder_preds(test_df)
    else:
        dec_preds, parse = load_decoder_preds_semmed(test_df)
    api_preds, api_parse = load_api_preds(test_df, test)
    parse = pd.concat([parse, api_parse], ignore_index=True)
    systems.update({f"dec:{m}": p for m, p in dec_preds.items()})
    lora_preds, lora_parse = load_lora_preds(test_df, test)
    parse = pd.concat([parse, lora_parse], ignore_index=True)
    systems.update(lora_preds)
    systems.update({f"api:{c}": p for c, p in api_preds.items()})
    api_conds = list(api_preds)
    parse.to_csv(os.path.join(out_dir, "decoder_parse_summary.csv"), index=False)

    # Also save per-run metrics; this doubles as a cross-check against the Accuracy saved by the encoder runs
    run_rows, by_run = [], {}
    for name, p in systems.items():
        m = run_metrics(p, y, np.ones((1, len(y))))
        by_run[name] = {k: v[0] for k, v in m.items()}
        for r in range(p.shape[0]):
            run_rows.append(dict(system=name, run=r, **{k: float(v[0, r]) for k, v in m.items()}))
    pd.DataFrame(run_rows).to_csv(os.path.join(out_dir, "metrics_by_run.csv"), index=False)

    point = {name: point_estimate(p, y) for name, p in systems.items()}
    rng = np.random.default_rng(BOOT_SEED)
    item_idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    item_w = np.zeros((N_BOOT, len(y)))
    np.add.at(item_w, (np.repeat(np.arange(N_BOOT), len(y)), item_idx.ravel()), 1.0)
    boot = {name: bootstrap(p, y, item_w, rng) for name, p in systems.items()}
    # Mean of the 12 configurations per training data (overall training-data effect; not in the summary)
    for td in TRAIN_DATA:
        names = [f"enc:{td}:{m}" for m in MODELS]
        point[f"enc:{td}:mean12"] = {k: float(np.mean([point[n][k] for n in names])) for k in METRICS}
        boot[f"enc:{td}:mean12"] = {k: np.mean([boot[n][k] for n in names], axis=0) for k in METRICS}

    sum_rows = []
    for name, p in systems.items():
        for metric in METRICS:
            sum_rows.append(dict(system=name, n_runs=p.shape[0], metric=metric, point=point[name][metric],
                                 sd_runs=float(np.std(by_run[name][metric], ddof=1)) if p.shape[0] > 1 else np.nan,
                                 ci_lo=float(np.percentile(boot[name][metric], 2.5)),
                                 ci_hi=float(np.percentile(boot[name][metric], 97.5))))
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(os.path.join(out_dir, "summary_bootstrap.csv"), index=False)

    # Choose the comparison partners (selected on test performance, which slightly favours the best systems)
    best = {td: max(MODELS, key=lambda m: point[f"enc:{td}:{m}"][BEST_SELECT_METRIC]) for td in TRAIN_DATA}
    dec_names = [m for m, _ in DECODER_MODELS]
    dec_order = sorted(dec_names, key=lambda m: -point[f"dec:{m}"][BEST_SELECT_METRIC])
    top = dec_order[:N_TOP_DECODERS]
    api_order = sorted(api_conds, key=lambda c: -point[f"api:{c}"][BEST_SELECT_METRIC])
    table_order = ([f"enc:{td}:{m}" for td in TRAIN_DATA for m in MODELS]
                   + [f"lora{size}:{td}" for size in LORAS for td in TRAIN_DATA]
                   + [f"dec:{m}" for m in dec_order] + [f"api:{c}" for c in api_order])
    if sorted(table_order) != sorted(systems):
        raise ValueError(f"Table rows do not match systems: {set(table_order) ^ set(systems)}")
    write_system_table(summary, table_order, test, out_dir, best)

    comp = []
    for td in TRAIN_DATA:
        for m in dec_names:
            comp += compare(f"encoder_vs_decoder:{td}", f"enc:{td}:{best[td]}", f"dec:{m}", point, boot)
    comp += compare("train_data_mean12", "enc:pubmed_semmed:mean12", "enc:pubmed:mean12", point, boot)
    for model in MODELS:
        comp += compare("train_data",f"enc:pubmed_semmed:{model}", f"enc:pubmed:{model}", point, boot)
    for a, b in itertools.combinations(top, 2):
        comp += compare("decoder_top", f"dec:{a}", f"dec:{b}", point, boot)
    for td in TRAIN_DATA:
        for c in api_conds:
            comp += compare(f"encoder_vs_api:{td}", f"enc:{td}:{best[td]}", f"api:{c}", point, boot)
    for size, td in itertools.product(LORAS, TRAIN_DATA):
        comp += compare("lora_vs_zeroshot", f"lora{size}:{td}", f"dec:{LORAS[size]['base']}", point, boot)
    for size in LORAS:
        comp += compare("lora_train_data", f"lora{size}:pubmed_semmed", f"lora{size}:pubmed", point, boot)
    for size, td in itertools.product(LORAS, TRAIN_DATA):
        comp += compare("encoder_vs_lora", f"enc:{td}:{best[td]}", f"lora{size}:{td}", point, boot)
    for td in TRAIN_DATA:
        comp += compare("lora31b_vs_top_llm", f"lora31b:{td}", f"dec:{dec_order[0]}", point, boot)
        if api_order:
            comp += compare("lora31b_vs_top_llm", f"lora31b:{td}", f"api:{api_order[0]}", point, boot)
    for c in api_conds:
        comp += compare("open_best_vs_api", f"dec:{dec_order[0]}", f"api:{c}", point, boot)
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["family", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = common.holm(comp.loc[idx, "p"])
    comp.to_csv(os.path.join(out_dir, "comparisons_bootstrap.csv"), index=False)

    report_path = os.path.join(out_dir, "report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(common._Tee(sys.__stdout__, fh)):
        print(f"{TEST_NAME[test]} test n={len(y)} (positives {int(y.sum())}), bootstrap B={N_BOOT} (seed {BOOT_SEED}), "
              f"paired over items; runs are also resampled for multi-run systems")
        print(f"Best encoder configuration (highest mean {BEST_SELECT_METRIC} on {TEST_NAME[test]} test): {best}")
        print(f"Top {N_TOP_DECODERS} decoders: {top}")
        print(f"Best open LLM (reference for open_best_vs_api): {dec_order[0]}\n")
        print("[Unparseable decoder answers (counted as wrong)]")
        for r in parse[parse.n_unparsed > 0].itertuples():
            print(f"  {r.model} gen_seed={r.gen_seed}: {r.n_unparsed}")
        print()
        print("=" * 100)
        print("  Point estimate [bootstrap 95% CI]")
        print("=" * 100)
        order = ([f"enc:{td}:{m}" for td in TRAIN_DATA for m in MODELS] + list(lora_preds)
                 + [f"dec:{m}" for m in dec_order]
                 + [f"api:{c}" for c in api_order])
        print(f"  {'system':52s}{'runs':>5s}" + "".join(f"{METRIC_LABEL[m]:>26s}" for m in METRICS))
        for name in order:
            s = summary[summary.system == name].set_index("metric")
            print(f"  {name:52s}{int(s['n_runs'].iloc[0]):>5d}" + "".join(
                f"{s.loc[m, 'point']:>10.3f} [{s.loc[m, 'ci_lo']:.3f}, {s.loc[m, 'ci_hi']:.3f}]" for m in METRICS))
        print()
        for (fam, metric), sub in comp.groupby(["family", "metric"], sort=False):
            print("=" * 100)
            print(f"  {fam} / {metric} (diff = a - b, paired bootstrap, Holm over {len(sub)})")
            print("=" * 100)
            for r in sub.itertuples():
                print(f"  {r.a:45s} - {r.b:45s}{r.diff:>+8.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                      f"  p={r.p:.4f} holm={r.p_holm:.4f} {common.stars(r.p_holm)}")
            print()
    print(f"[Info] Saved {report_path}")

    for metric in BAR_METRICS:
        plot_best_vs_decoder(summary, best, dec_order, api_order, metric, test, fig_dir, show_lora, by_run)
    plot_class_recall(summary, best, dec_order, api_order, test, fig_dir, show_lora, by_run)
    for lora_size in (list(LORAS) if show_lora else [None]):
        plot_abstract(summary, best, dec_order, api_order, test, fig_dir, lora_size, by_run)


if __name__ == "__main__":
    main()
