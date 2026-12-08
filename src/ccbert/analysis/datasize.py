"""Amount of training data for the encoder (R-ENT + CPT): PubMed {50,100,200,450} x SemMed {0,200,400,800,1200}
and SemMed only (450), 10 seeds each.

    uv run python scripts/18_analyze_datasize.py [--allow_partial]

Reads outputs/encoder/split22/pm{N}_sm{M}/R-ENT-cpt/* (scripts/04 with --n_pubmed/--n_semmed) and, for the
consistency check, outputs/encoder/split22/{pubmed,pubmed_semmed}/R-ENT-cpt/*. Writes outputs/analysis/datasize/
(PubMed test) and outputs/analysis/datasize/semmed/ (SemMed test).

  1. Metrics as in scripts/16; every run's train_ids.csv must have the expected counts and label balance and be
     the same rows for all seeds. Best and stopping epochs are collected.
  2. Bootstrap (B=10000, seed 0): test items resampled jointly for all conditions, seeds resampled per condition.
  3. Comparisons (difference = a - b, Holm per family and metric): pubmed_reduce, semmed_add:pm{p}, catch_up,
     equal_size and vs_main (pm450_sm0 / pm450_sm1200 against the main runs with the same training data).
  4. Figures: x = number of PubMed sentences, one line per SemMed amount (mean +- SD over seeds).
  --allow_partial: analyze only the conditions with all 10 seeds (writes to partial/).

@Author: Mei Yoshikawa
"""
import os
import sys
import argparse
import contextlib
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbert.analysis import common
from ccbert.analysis import encoders
from ccbert.analysis import inputs
from ccbert.analysis import systems as system_cmp

EXP_OUTPUT_DIR = str(inputs.ANALYSIS_DIR / "datasize")
SPLIT = 22
RUN_DIR_SIZES = inputs.ENCODER_DIR / f"split{SPLIT}"

# Conditions of scripts/04 --n_pubmed/--n_semmed (output directory pm{N}_sm{M})
N_PUBMED = [50, 100, 200, 450]
N_SEMMED = [0, 200, 400, 800, 1200]
CONDITIONS = {f"pm{p}_sm{s}": (p, s) for p in N_PUBMED for s in N_SEMMED} | {"pm0_sm450": (0, 450)}
SEMMED_ONLY = "pm0_sm450"
MODEL_TYPE = "R-ENT-CPT"
SEEDS = encoders.SEEDS_ALL
TESTS = encoders.TESTS
TEST_NAME = system_cmp.TEST_NAME
METRICS = system_cmp.METRICS
METRIC_LABEL = system_cmp.METRIC_LABEL
BAR_METRICS = system_cmp.BAR_METRICS
N_BOOT = system_cmp.N_BOOT
BOOT_SEED = system_cmp.BOOT_SEED
REF_MAIN = {"pm450_sm0": "pubmed", "pm450_sm1200": "pubmed_semmed"}   # main runs, same training data (--train_data)

COLOR_INK = common.COLOR_INK
# No SemMed = the light "PubMed only" blue of the encoder analysis; darker blue for more SemMed (a single-hue ramp
# since it is an amount; consistent with "+SemMed = dark blue" in the paper figures)
COLOR_SEMMED = {0: encoders.COLOR_TRAIN["pubmed"], 200: "#5aa2d4", 400: "#2b84c2", 800: "#0f6aa6", 1200: "#0b4f80"}
COLOR_SEMMED_ONLY = "#7a7a7a"


def cond_name(p, s):
    return f"pm{p}_sm{s}"


# ============================================================================
#  1. Loading and checks
# ============================================================================
def check_conditions_dir():
    """Check that the encoder outputs contain no condition directory (pm{N}_sm{M}) with unexpected counts."""
    found = {d.name for d in RUN_DIR_SIZES.iterdir() if d.is_dir() and d.name.startswith("pm")}
    unknown = found - set(CONDITIONS)
    if unknown:
        raise ValueError(f"Unknown condition directories in {RUN_DIR_SIZES}: {sorted(unknown)}")


def run_dir(cond, seed):
    return inputs.encoder_run_dir(SPLIT, cond, MODEL_TYPE, seed)


def is_complete(cond):
    return all((run_dir(cond, s) / "pubmed_test_predictions.csv").exists() for s in SEEDS)


def check_train_ids(cond):
    """Check that train_ids.csv has the expected counts and label balance and the same rows for all seeds
    (the subsample does not depend on the training seed)."""
    n_pm, n_sm = CONDITIONS[cond]
    ref = None
    for seed in SEEDS:
        ids = inputs.read_train_ids(run_dir(cond, seed))
        counts = ids["source"].value_counts().to_dict()
        expected = {k: v for k, v in (("pubmed", n_pm), ("semmed", n_sm)) if v > 0}
        if counts != expected or ids["label"].sum() * 2 != len(ids) or ids["id"].duplicated().any():
            raise ValueError(f"Unexpected train_ids in {cond} seed {seed}: {counts}, positives={ids['label'].sum()}")
        if ref is None:
            ref = ids
        elif not ids.equals(ref):
            raise ValueError(f"train_ids differ across seeds in {cond} (seed {seed})")
    return ref


def load_preds(cond, test, y):
    """(10 x 300) predictions; also checks that the labels in the prediction files match the test set."""
    return np.vstack([inputs.read_pred(run_dir(cond, seed), test, y) for seed in SEEDS])


def load_preds_main(td, test, y):
    """Predictions of the main runs with the same training data (scripts/04 --train_data, R-ENT-cpt)."""
    runs = [inputs.read_pred(inputs.encoder_run_dir(SPLIT, td, MODEL_TYPE, s), test, y) for s in SEEDS]
    return np.vstack(runs)


def collect_epochs(conds):
    rows = []
    for cond in conds:
        n_train = sum(CONDITIONS[cond])
        for seed in SEEDS:
            rows.append(dict(condition=cond, seed=seed, n_train=n_train, **encoders.read_epochs(run_dir(cond, seed), n_train)))
    return pd.DataFrame(rows)


# ============================================================================
#  2. Comparisons
# ============================================================================
def comparison_pairs():
    """List of (family, a, b) (difference = a - b)."""
    pairs = [("pubmed_reduce", cond_name(p, 0), "pm450_sm0") for p in N_PUBMED[:-1]]
    for p in N_PUBMED:
        pairs += [(f"semmed_add:pm{p}", cond_name(p, s), cond_name(p, 0)) for s in N_SEMMED[1:]]
    pairs += [("catch_up", cond_name(p, s), "pm450_sm0") for p in N_PUBMED[:-1] for s in N_SEMMED[1:]]
    pairs.append(("equal_size", SEMMED_ONLY, "pm450_sm0"))
    # With PubMed fixed at 450, the gain from each further SemMed step (to see whether it plateaus)
    pairs += [("semmed_step:pm450", cond_name(450, b), cond_name(450, a)) for a, b in zip(N_SEMMED[1:], N_SEMMED[2:])]
    pairs += [("vs_main", cond, f"main:{td}") for cond, td in REF_MAIN.items()]
    return pairs


# ============================================================================
#  Figures
# ============================================================================
def plot_bars(ax, summary, runs, metric, conds):
    """One group per PubMed amount with one bar per SemMed amount (mean, error bar = SD) and a dot per seed;
    SemMed 450 only at the right. y axis 0-1 (the number of seeds with MCC < 0 is noted)."""
    s = summary[summary.metric == metric].set_index("system")
    rng = np.random.default_rng(0)   # horizontal jitter of the dots (cosmetic only)
    width = 0.8 / len(N_SEMMED)
    n_below = 0
    groups = [(i, p, sm) for i, p in enumerate(N_PUBMED) for sm in N_SEMMED]
    if SEMMED_ONLY in conds:
        groups.append((len(N_PUBMED), 0, None))
    labeled = set()
    for i, p, sm in groups:
        cond = SEMMED_ONLY if sm is None else cond_name(p, sm)
        if cond not in conds:
            continue
        x = i if sm is None else i + (N_SEMMED.index(sm) - (len(N_SEMMED) - 1) / 2) * width
        color = COLOR_SEMMED_ONLY if sm is None else COLOR_SEMMED[sm]
        label = "SemMed 450 only" if sm is None else (f"+SemMed {sm}" if sm else "PubMed only")
        ax.bar(x, s.loc[cond, "point"], width=width, color=color, edgecolor="white", linewidth=1, zorder=2,
               label=None if label in labeled else label)
        labeled.add(label)
        ax.errorbar(x, s.loc[cond, "point"], yerr=s.loc[cond, "sd_runs"], fmt="none", ecolor=COLOR_INK,
                    capsize=1.5, lw=0.8, zorder=3)
        pts = runs[runs.system == cond][metric].to_numpy()
        if len(pts) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} runs for {cond}, got {len(pts)}")
        n_below += int((pts < 0).sum())
        ax.scatter(x + rng.uniform(-width * 0.25, width * 0.25, len(pts)), pts, s=6, color=COLOR_INK,
                   alpha=0.55, linewidths=0, zorder=4)
    if n_below:
        ax.text(0.99, 0.02, f"{n_below} seed values < 0 not shown", transform=ax.transAxes, ha="right",
                fontsize=7, color=COLOR_INK)
    ticks = list(range(len(N_PUBMED))) + ([len(N_PUBMED)] if SEMMED_ONLY in conds else [])
    ax.set_xticks(ticks, [f"PubMed {p}" for p in N_PUBMED] + (["SemMed 450\nonly"] if SEMMED_ONLY in conds else []))
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def legend_handles(ax):
    handles, labels_ = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=COLOR_INK, alpha=0.55, marker="o", ms=3, lw=0))
    labels_.append("each seed")
    return handles, labels_


def plot_metric(summary, runs, metric, conds, test, out_dir):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    plot_bars(ax, summary, runs, metric, conds)
    ax.legend(*legend_handles(ax), fontsize=7, frameon=False, ncol=8, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    # No title: this is a paper figure (described in the caption)
    fig.tight_layout()
    path = os.path.join(out_dir, f"datasize_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def plot_pm450(summary, runs, metric, out_dir):
    """PubMed fixed at 450, varying only the number of SemMed sentences added.
    Bar = mean, error bar = SD over training seeds, dot = each seed; the mean is printed above each bar."""
    s = summary[summary.metric == metric].set_index("system")
    conds = [cond_name(450, sm) for sm in N_SEMMED]
    rng = np.random.default_rng(0)   # horizontal jitter of the dots (cosmetic only)
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for i, (sm, cond) in enumerate(zip(N_SEMMED, conds)):
        v = s.loc[cond, "point"]
        ax.bar(i, v, width=0.7, color=COLOR_SEMMED[sm], edgecolor="white", linewidth=1, zorder=2)
        ax.errorbar(i, v, yerr=s.loc[cond, "sd_runs"], fmt="none", ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
        pts = runs[runs.system == cond][metric].to_numpy()
        if len(pts) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} runs for {cond}, got {len(pts)}")
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(pts)), pts, s=7, color=COLOR_INK, alpha=0.55, linewidths=0,
                   zorder=4)
        top = max(v + s.loc[cond, "sd_runs"], pts.max())
        # Differences are not printed in the figure (they go in the table)
        ax.text(i, top + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7, color=COLOR_INK)
    ax.set_xticks(range(len(N_SEMMED)), ["0\n(PubMed only)"] + [str(sm) for sm in N_SEMMED[1:]])
    ax.set_xlabel("SemMed sentences added to PubMed 450")
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        path = os.path.join(out_dir, f"pm450_semmed_{metric}.{ext}")
        fig.savefig(path, dpi=600, bbox_inches="tight")
        print(f"[Info] Saved {path}")
    plt.close(fig)


def write_pm450_table(summary, comp, test, out_dir):
    """Table per SemMed amount with PubMed fixed at 450: mean ± SD (training seeds) and the difference from no SemMed
    [95% CI] (bootstrap, Holm)."""
    s = summary.set_index(["system", "metric"])
    c = comp[comp.family == "semmed_add:pm450"].set_index(["a", "metric"])
    mets = [("accuracy", "Accuracy"), ("mcc", "MCC")]
    heads = ["SemMed added"] + [x for _, h in mets for x in (h, f"Δ{h} vs 0 [95% CI]")]
    rows = []
    for sm in N_SEMMED:
        cond = cond_name(450, sm)
        row = [str(sm)]
        for k, _ in mets:
            row.append(f"{s.loc[(cond, k), 'point']:.3f} ± {s.loc[(cond, k), 'sd_runs']:.3f}")
            if sm == 0:
                row.append("–")
            else:
                r = c.loc[(cond, k)]
                row.append(f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]{'' if r.p_holm >= 0.05 else star(r.p_holm)}")
        rows.append(row)
    caption = (f"Effect of adding SemMed sentences to the 450 PubMed training sentences (R-ENT-CPT, {TEST_NAME[test]} "
               f"test, n=300). Mean $\\pm$ SD over {len(SEEDS)} training seeds; $\\Delta$ vs no SemMed with 95% CI "
               f"from a bootstrap over test items and seeds, Holm-adjusted (* $p<0.05$, ** $p<0.01$, *** $p<0.001$).")
    base = os.path.join(out_dir, "table_pm450_semmed")
    pd.DataFrame(rows, columns=heads).to_csv(base + ".csv", index=False)
    md = [f"<!-- {caption} -->", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
           "\\begin{tabular}{r c c c c}", "\\toprule",
           " & ".join(h.replace("Δ", "$\\Delta$").replace("%", "\\%") for h in heads) + " \\\\", "\\midrule"]
    tex += [" & ".join(x.replace("±", "$\\pm$").replace("–", "--") for x in r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(base + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(base + ".tex", "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print(f"[Info] Saved {base}.csv/.md/.tex")


def plot_class_recall(summary, runs, conds, test, out_dir):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for ax, metric in zip(axes, ["tpr", "tnr"]):
        plot_bars(ax, summary, runs, metric, conds)
        ax.set_title(METRIC_LABEL[metric], fontsize=10, color=COLOR_INK)
    # No title: this is a paper figure (described in the caption)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(*legend_handles(axes[0]), fontsize=7, frameon=False, ncol=8, loc="upper center",
               bbox_to_anchor=(0.5, 0.955))
    path = os.path.join(out_dir, "datasize_class_recall.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


# ============================================================================
#  main
# ============================================================================
def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Encoder (R-ENT + CPT) vs amount of training data.")
    parser.add_argument("--allow_partial", action="store_true",
                        help="Analyze only conditions with all 10 seeds and write to partial/ (for checking progress).")
    args = parser.parse_args()

    check_conditions_dir()
    complete = [c for c in CONDITIONS if is_complete(c)]
    missing = [c for c in CONDITIONS if c not in complete]
    if missing and not args.allow_partial:
        raise FileNotFoundError(f"Incomplete conditions (use --allow_partial to analyze the rest): {missing}")
    if missing:
        print(f"[Warn] Excluding conditions without all 10 seeds: {missing}")
    if not complete:
        raise FileNotFoundError("No complete condition")
    root = os.path.join(EXP_OUTPUT_DIR, "partial") if missing else EXP_OUTPUT_DIR

    for cond in complete:
        check_train_ids(cond)
    epochs = collect_epochs(complete)
    labels = encoders.load_labels()
    for test in TESTS:
        out_dir = root if test == "pubmed" else os.path.join(root, "semmed")
        os.makedirs(out_dir, exist_ok=True)
        analyze(labels, test, complete, missing, epochs, out_dir)


def analyze(labels, test, conds, missing, epochs, out_dir):
    y = labels["R"][test]["label"].to_numpy().astype(int)
    systems = {c: load_preds(c, test, y) for c in conds}
    systems.update({f"main:{td}": load_preds_main(td, test, y) for td in REF_MAIN.values()})

    run_rows, by_run = [], {}
    for name, p in systems.items():
        m = system_cmp.run_metrics(p, y, np.ones((1, len(y))))
        by_run[name] = {k: v[0] for k, v in m.items()}
        for r in range(p.shape[0]):
            run_rows.append(dict(system=name, seed=SEEDS[r], **{k: float(v[0, r]) for k, v in m.items()}))
    runs = pd.DataFrame(run_rows)
    runs.to_csv(os.path.join(out_dir, "metrics_by_run.csv"), index=False)

    point = {name: system_cmp.point_estimate(p, y) for name, p in systems.items()}
    rng = np.random.default_rng(BOOT_SEED)
    item_idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    item_w = np.zeros((N_BOOT, len(y)))
    np.add.at(item_w, (np.repeat(np.arange(N_BOOT), len(y)), item_idx.ravel()), 1.0)
    boot = {name: system_cmp.bootstrap(p, y, item_w, rng) for name, p in systems.items()}

    ep = epochs.groupby("condition")[["best_epoch", "stop_epoch"]].mean()
    sum_rows = []
    for name, p in systems.items():
        n_pm, n_sm = CONDITIONS.get(name, (np.nan, np.nan))
        for metric in METRICS:
            sum_rows.append(dict(system=name, n_pubmed=n_pm, n_semmed=n_sm, n_runs=p.shape[0], metric=metric,
                                 point=point[name][metric], sd_runs=float(np.std(by_run[name][metric], ddof=1)),
                                 ci_lo=float(np.percentile(boot[name][metric], 2.5)),
                                 ci_hi=float(np.percentile(boot[name][metric], 97.5)),
                                 mean_best_epoch=ep.loc[name, "best_epoch"] if name in ep.index else np.nan,
                                 mean_stop_epoch=ep.loc[name, "stop_epoch"] if name in ep.index else np.nan))
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(os.path.join(out_dir, "summary_bootstrap.csv"), index=False)

    comp, skipped = [], []
    for fam, a, b in comparison_pairs():
        if a in systems and b in systems:
            comp += system_cmp.compare(fam, a, b, point, boot)
        else:
            skipped.append(f"{fam}: {a} - {b}")
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["family", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = common.holm(comp.loc[idx, "p"])
    comp.to_csv(os.path.join(out_dir, "comparisons_bootstrap.csv"), index=False)

    report_path = os.path.join(out_dir, "report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(common._Tee(sys.__stdout__, fh)):
        print(f"{TEST_NAME[test]} test n={len(y)} (positive {int(y.sum())}), R-ENT-CPT x {len(SEEDS)} training seeds, "
              f"bootstrap B={N_BOOT} (seed {BOOT_SEED}), items paired, training seeds also resampled")
        if missing:
            print(f"[Partial] Excluded conditions: {missing}")
            print(f"[Partial] Skipped comparisons: {skipped}")
        print()
        print("=" * 100)
        print("  Point estimate [bootstrap 95% CI] (SD over training seeds); "
              "best/stop = mean epoch of min dev loss / stopping")
        print("=" * 100)
        print(f"  {'system':16s}" + "".join(f"{METRIC_LABEL[m][:14]:>30s}" for m in METRICS) + f"{'best':>7s}{'stop':>6s}")
        for name in systems:
            s = summary[summary.system == name].set_index("metric")
            print(f"  {name:16s}" + "".join(
                f"{s.loc[m, 'point']:>8.3f}±{s.loc[m, 'sd_runs']:.3f} [{s.loc[m, 'ci_lo']:.3f},{s.loc[m, 'ci_hi']:.3f}]"
                for m in METRICS) + f"{s['mean_best_epoch'].iloc[0]:>7.1f}{s['mean_stop_epoch'].iloc[0]:>6.1f}")
        print()
        for (fam, metric), sub in comp.groupby(["family", "metric"], sort=False):
            print("=" * 100)
            print(f"  {fam} / {metric} (difference = a - b, paired bootstrap, Holm over {len(sub)})")
            print("=" * 100)
            for r in sub.itertuples():
                print(f"  {r.a:16s} - {r.b:20s}{r.diff:>+8.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                      f"  p={r.p:.4f} holm={r.p_holm:.4f} {common.stars(r.p_holm)}")
            print()
    print(f"[Info] Saved {report_path}")

    for metric in BAR_METRICS:
        plot_metric(summary, runs, metric, conds, test, out_dir)
    plot_class_recall(summary, runs, conds, test, out_dir)
    if all(cond_name(450, sm) in conds for sm in N_SEMMED):
        for metric in ("accuracy", "mcc"):
            plot_pm450(summary, runs, metric, out_dir)
        write_pm450_table(summary, comp, test, out_dir)


if __name__ == "__main__":
    main()
