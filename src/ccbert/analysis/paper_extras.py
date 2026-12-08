"""Paper tables and numbers that combine the outputs of the other analyses.

    uv run python scripts/22_paper_extras.py      # after scripts 15, 16 and 20

  Table 1 : dataset statistics (dataset_stats/summary.csv, label_types.csv) -> table1_dataset_stats.{csv,md,tex}
  S1      : the QA4RE prompt (ccbert.llm.prompt) -> supp_s1_prompt_qa4re.txt
  S9      : learning curves of the gemma-4-31B LoRA (training_log.csv of scripts/06, 2 training data x 10 seeds)
            -> supp_s9_lora_curves.{png,svg}
  S10     : encoder ANOVA table (encoders/anova.csv, PubMed test, accuracy) -> supp_s10_anova.{csv,md,tex}
  S11     : key comparisons (systems/comparisons_bootstrap.csv, PubMed test, accuracy and MCC)
            -> supp_s11_key_comparisons.{csv,md,tex}
  Numbers quoted in the text -> paper_numbers.md
Writes outputs/analysis/paper/. Colors follow the paper figures (LoRA green; PubMed light, +SemMed dark).

@Author: Mei Yoshikawa
"""

import re
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ccbert import SEEDS
from ccbert.analysis import common, inputs
from ccbert.llm.prompt import PROMPT_TEMPLATE, SYSTEM_PROMPT

OUT_DIR = str(inputs.ANALYSIS_DIR / "paper")
STATS_DIR = str(inputs.ANALYSIS_DIR / "dataset_stats")
ANOVA_CSV = str(inputs.ANALYSIS_DIR / "encoders" / "anova.csv")
TRAIN_COMP_CSV = str(inputs.ANALYSIS_DIR / "encoders" / "train_data_comparison.csv")
BOOT_COMP_CSV = str(inputs.ANALYSIS_DIR / "systems" / "comparisons_bootstrap.csv")
LORA_SEEDS = SEEDS
# Comparison families for S11 and the text (from scripts/16_compare_systems.py, which applies Holm per family and
# metric)
KEY_FAMILIES = {"train_data_mean12": "Training data (encoder, mean of 12 configurations)",
                "lora_train_data": "Training data (LoRA)",
                "lora_vs_zeroshot": "LoRA vs zero-shot (same base model)",
                "encoder_vs_lora": "Best encoder vs LoRA (same training data)",
                "lora31b_vs_top_llm": "LoRA vs best open LLM / best API"}

TRAIN_DATA = common.TRAIN_DATA
TRAIN_LABEL = common.TRAIN_LABEL
COLOR_LORA = common.COLOR_LORA
INK = common.COLOR_INK
N_LORA_SEEDS = len(SEEDS)
N_ENC_SEEDS = len(SEEDS)
TERM_LABEL = {"strategy": "Entity representation", "method": "Classifier", "pretrain": "Pre-training"}

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.family"] = "DejaVu Sans"


def write_simple_table(df, path_base, caption, align):
    """Write df as is to CSV, Markdown and LaTeX (booktabs). Cells must already be strings."""
    df.to_csv(path_base + ".csv", index=False)
    heads = list(df.columns)
    md = [f"<!-- {caption} -->", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    # Replace η²_G with math before escaping "_"
    esc = lambda c: (str(c).replace("η²_G", "@ETA@").replace("p_Holm", "@PH@").replace("±", "$\\pm$")
                     .replace("%", "\\%").replace("_", "\\_").replace("@ETA@", "$\\eta^2_G$")
                     .replace("@PH@", "$p_{\\mathrm{Holm}}$").replace("×", "$\\times$").replace("–", "--"))
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\begin{{tabular}}{{{align}}}",
           "\\toprule", " & ".join(esc(h) for h in heads) + " \\\\", "\\midrule"]
    tex += [" & ".join(esc(c) for c in r) + " \\\\" for r in df.itertuples(index=False)]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(path_base + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(path_base + ".tex", "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print(f"[Info] Saved {path_base}.csv/.md/.tex")


def table1():
    s = pd.read_csv(os.path.join(STATS_DIR, "summary.csv")).set_index("dataset")
    lt = pd.read_csv(os.path.join(STATS_DIR, "label_types.csv")).set_index(["dataset", "relationship"])
    if list(s.index) != ["PubMed", "SemMed"]:
        raise ValueError(f"Unexpected datasets in summary.csv: {list(s.index)}")
    rel = lambda d, r: f"{int(lt.loc[(d, r), 'n'])} ({lt.loc[(d, r), 'fraction'] * 100:.1f}%)"
    rows = [
        ("Sentences", *[f"{int(s.loc[d, 'n']):,}" for d in s.index]),
        ("Label 1 / Label 0", *[f"{int(s.loc[d, 'n_pos'])} / {int(s.loc[d, 'n_neg'])}" for d in s.index]),
        ("  Change", *[rel(d, "change") for d in s.index]),
        ("  Unidirectional", *[rel(d, "unidirectional") for d in s.index]),
        ("  Bidirectional", *[rel(d, "bidirectional") for d in s.index]),
        ("PMIDs", *["—" if pd.isna(s.loc[d, "n_pmid"]) else f"{int(s.loc[d, 'n_pmid']):,}" for d in s.index]),
        ("Distinct cell types", *[f"{int(s.loc[d, 'n_cell_types']):,}" for d in s.index]),
        ("Words / sentence, median (range)",
         *[f"{s.loc[d, 'words_median']:.0f} ({int(s.loc[d, 'words_min'])}–{int(s.loc[d, 'words_max'])})"
           for d in s.index]),
        ("In vitro sentences", *[f"{s.loc[d, 'vitro_rate'] * 100:.0f}%" for d in s.index]),
        ("Split (Train / Dev / Test)", "450 / 50 / 300", "1,200 / – / 300"),
    ]
    write_simple_table(pd.DataFrame(rows, columns=["", "PubMed corpus", "SemMed corpus"]),
                       os.path.join(OUT_DIR, "table1_dataset_stats"),
                       "Statistics of the PubMed and SemMed corpora.", "l r r")


def prompt_s1():
    # Open LLMs get a single user message prefixed with "You are a biomedical expert.\n\n" (ccbert.llm.prompt)
    text = f"{SYSTEM_PROMPT}\n\n" + PROMPT_TEMPLATE
    path = os.path.join(OUT_DIR, "supp_s1_prompt_qa4re.txt")
    with open(path, "w") as fh:
        fh.write(text)
    print(f"[Info] Saved {path}")


def lora_curves_s9():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, td in zip(axes, TRAIN_DATA):
        # Sorted as strings (seed11, seed22, ...); this order sets the line stacking
        logs = sorted(str(inputs.lora_log(td, seed)) for seed in LORA_SEEDS if inputs.lora_log(td, seed).exists())
        if len(logs) != N_LORA_SEEDS:
            raise ValueError(f"{td}: expected {N_LORA_SEEDS} training logs, found {len(logs)}")
        for path in logs:
            d = pd.read_csv(path)
            tr, ev = d.dropna(subset=["loss"]), d.dropna(subset=["eval_loss"])
            if ev.empty:
                raise ValueError(f"No eval_loss rows in {path}")
            ax.plot(tr["epoch"], tr["loss"], color="#bdbdbd", lw=0.8, zorder=1)
            ax.plot(ev["epoch"], ev["eval_loss"], color=COLOR_LORA["pubmed_semmed"], lw=1.2, marker="o", ms=3,
                    zorder=2)
        ax.set_title(f"Training data: {TRAIN_LABEL[td]}", fontsize=10, color=INK)
        ax.set_xlabel("Epoch")
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Loss")
    handles = [plt.Line2D([], [], color="#bdbdbd", lw=1.2), plt.Line2D([], [], color=COLOR_LORA["pubmed_semmed"],
                                                                        lw=1.2, marker="o", ms=3)]
    fig.legend(handles, ["Training loss", "Dev loss (n=50)"], loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "svg"):
        path = os.path.join(OUT_DIR, f"supp_s9_lora_curves.{ext}")
        fig.savefig(path, dpi=600)
        print(f"[Info] Saved {path}")
    plt.close(fig)


def write_grouped_table(groups, top, heads, path_base, caption, align, csv_df):
    r"""Table with a two-level header (top: [(heading, n_columns)]) and rows split into groups
    (groups: [(group_name, [list of cells])]). LaTeX uses \multicolumn and \cmidrule; Markdown flattens the header
    to one row and writes each group name as a bold row. The caller marks p < 0.05 cells as "**...**" (converted to
    \textbf in LaTeX). The CSV is csv_df written as is."""
    csv_df.to_csv(path_base + ".csv", index=False)
    tex_cell = lambda c: re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", str(c)).replace("±", "$\\pm$").replace(
        "η²_G", "$\\eta^2_G$").replace("p_Holm", "$p_{\\mathrm{Holm}}$").replace("×", "$\\times$").replace(
        "−", "$-$").replace("Δ", "$\\Delta$").replace("–", "--").replace("%", "\\%").replace("<", "$<$")
    n = len(heads)
    flat, k = [], 0
    for label, span in top:
        flat += [f"{label} {h}".strip() for h in heads[k:k + span]]
        k += span
    md = [f"<!-- {caption} -->", "| " + " | ".join(flat) + " |", "|" + "---|" * n]
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{tex_cell(caption)}}}",
           f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    cells, rules, k = [], [], 1
    for label, span in top:
        cells.append(f"\\multicolumn{{{span}}}{{c}}{{{label}}}" if span > 1 else label)
        if label and span > 1:
            rules.append(f"\\cmidrule(lr){{{k}-{k + span - 1}}}")
        k += span
    tex += [" & ".join(cells) + " \\\\", " ".join(rules), " & ".join(tex_cell(h) for h in heads) + " \\\\"]
    for gname, rows in groups:
        tex.append("\\midrule")
        tex.append(f"\\multicolumn{{{n}}}{{l}}{{\\textit{{{tex_cell(gname)}}}}} \\\\")
        md.append(f"| **{gname}** |" + " |" * (n - 1))
        for r in rows:
            tex.append(" & ".join(tex_cell(c) for c in r) + " \\\\")
            md.append("| " + " | ".join(str(c) for c in r) + " |")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(path_base + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(path_base + ".tex", "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print(f"[Info] Saved {path_base}.csv/.md/.tex")


def bold_if(p, text):
    return f"**{text}**" if p < 0.05 else text


FACTOR_LABEL = {"strategy": "Representation (R/B)", "method": "Classifier (CLS/ENT/HYB)",
                "pretrain": "Pre-training (base/CPT)"}
FACTOR_SHORT = {"strategy": "Representation", "method": "Classifier", "pretrain": "Pre-training"}


def anova_s10():
    """S10: ANOVA table, main effects and interactions as separate groups; F is given with (term df, residual df)."""
    a = pd.read_csv(ANOVA_CSV)
    a = a[(a.metric == "accuracy") & (a.test == "pubmed")]
    df_res = 12 * N_ENC_SEEDS - 12
    groups = {"Main effects": [], "Interactions": []}
    csv_rows = []
    for term in dict.fromkeys(a["term"]):
        parts = term.split(":")
        label = FACTOR_LABEL[term] if len(parts) == 1 else " × ".join(FACTOR_SHORT[t] for t in parts)
        dfs = a[a.term == term]["df"].unique()
        if len(dfs) != 1:
            raise ValueError(f"df differs between training data for {term}: {dfs}")
        cells = [label, str(int(dfs[0]))]
        for td in TRAIN_DATA:
            r = a[(a.term == term) & (a.train_data == td)]
            if len(r) != 1:
                raise ValueError(f"Expected one ANOVA row for {term}/{td}, got {len(r)}")
            r = r.iloc[0]
            cells += [f"{r.F:.2f}", bold_if(r.p_holm, fmt_p(r.p_holm)), f"{r.eta2_G:.3f}"]
            csv_rows.append(dict(factor=label, train_data=TRAIN_LABEL[td], df=int(r.df), df_residual=df_res,
                                 F=round(r.F, 3), p_holm=r.p_holm, eta2_G=round(r.eta2_G, 4)))
        groups["Main effects" if len(parts) == 1 else "Interactions"].append(cells)
    write_grouped_table(list(groups.items()),
                        [("", 2)] + [(TRAIN_LABEL[td], 3) for td in TRAIN_DATA],
                        ["Factor", "df"] + ["F", "p_Holm", "η²_G"] * len(TRAIN_DATA),
                        os.path.join(OUT_DIR, "supp_s10_anova"),
                        f"Three-way ANOVA of encoder accuracy on PubMed test, separately for each training data "
                        f"(12 configurations × {N_ENC_SEEDS} seeds; residual df = {df_res}). p values are "
                        f"Holm-adjusted over the seven terms; bold, p < 0.05. η²_G, generalized eta squared.",
                        "l c " + "r r r " * len(TRAIN_DATA), pd.DataFrame(csv_rows))


def system_name(name):
    """Convert a system name from the main comparison into the paper notation."""
    kind, rest = name.split(":", 1)
    if kind == "enc":
        td, model = rest.split(":")
        return f"Encoder {'mean of 12' if model == 'mean12' else model} ({TRAIN_LABEL[td]})"
    if kind == "lora31b":
        return f"gemma-4-31B LoRA ({TRAIN_LABEL[rest]})"
    if kind == "dec":
        return rest.split("_", 1)[1]
    if kind == "api":
        return rest
    raise ValueError(f"Unknown system: {name}")


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# Row labels for S11 (family -> group name; row names are built from a and b)
def short_system(name):
    kind, rest = name.split(":", 1)
    if kind == "enc":
        td, model = rest.split(":")
        return f"Encoder {model}" if model != "mean12" else "Encoder", TRAIN_LABEL[td]
    if kind == "lora31b":
        return "LoRA", TRAIN_LABEL[rest]
    if kind == "dec":
        m = rest.split("_", 1)[1]
        return ("gemma-4-31B, thinking" if m.endswith("-thinking") else f"{m.removesuffix('-it')}, zero-shot"), None
    if kind == "api":
        return rest, None
    raise ValueError(f"Unknown system: {name}")


KEY_GROUP = {"train_data_mean12": "Adding SemMed: encoder (mean of 12 configurations)",
             "lora_train_data": "Adding SemMed: gemma-4-31B LoRA",
             "lora_vs_zeroshot": "LoRA vs zero-shot (same base model, gemma-4-31B-it)",
             "encoder_vs_lora": "Best encoder vs LoRA (same training data)",
             "lora31b_vs_top_llm": "LoRA vs best open LLM and best API"}


def comparison_label(fam, a, b):
    (na, ta), (nb, tb) = short_system(a), short_system(b)
    if fam in ("train_data_mean12", "lora_train_data"):
        return f"{ta} − {tb}"
    if fam == "encoder_vs_lora":
        return f"{na} − LoRA (trained on {ta})"
    return f"{na} ({ta}) − {nb}"


def key_comparisons():
    """S11: one row group per family, with Accuracy and MCC as a two-level header.
    Returns (for paper_numbers) one row of strings per comparison: (A − B, ΔAcc, p, ΔMCC, p)."""
    c = pd.read_csv(BOOT_COMP_CSV)
    c = c[c.family.isin(KEY_FAMILIES) & c.metric.isin(["accuracy", "mcc"])]
    missing = set(KEY_FAMILIES) - set(c.family)
    if missing:
        raise ValueError(f"Families missing in {BOOT_COMP_CSV}: {missing}")
    groups, plain, csv_rows = [], [], []
    for fam in KEY_FAMILIES:
        rows = []
        for (a, b), g in c[c.family == fam].groupby(["a", "b"], sort=False):
            g = g.set_index("metric")
            label = comparison_label(fam, a, b)
            cells, prow = [label], {"Comparison": KEY_FAMILIES[fam], "A − B": f"{system_name(a)} − {system_name(b)}"}
            for m, h in (("accuracy", "Accuracy"), ("mcc", "MCC")):
                r = g.loc[m]
                d = f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                cells += [d, bold_if(r.p_holm, fmt_p(r.p_holm))]
                prow[f"Δ {h} [95% CI]"], prow[f"p_Holm ({h})"] = d, fmt_p(r.p_holm)
                csv_rows.append(dict(group=KEY_GROUP[fam], comparison=label, a=a, b=b, metric=m, diff=r["diff"],
                                     ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_holm=r.p_holm))
            rows.append(cells)
            plain.append(prow)
        groups.append((KEY_GROUP[fam], rows))
    write_grouped_table(groups, [("", 1), ("Accuracy", 2), ("MCC", 2)],
                        ["Comparison (A − B)", "Δ [95% CI]", "p_Holm", "Δ [95% CI]", "p_Holm"],
                        os.path.join(OUT_DIR, "supp_s11_key_comparisons"),
                        "Key pairwise comparisons on PubMed test (n = 300). Δ, difference of run means (A − B); "
                        "95% CI and p from a bootstrap over test items and runs (B = 10,000), Holm-adjusted within "
                        "each comparison group and metric; bold, p < 0.05. Best encoders: R-ENT-base (PubMed) and "
                        "B-ENT-base (PubMed+SemMed).", "l r r r r", pd.DataFrame(csv_rows))
    return pd.DataFrame(plain)


def paper_numbers(key):
    """Collect the statistics quoted in the text (for copying into the manuscript)."""
    out = ["# Statistics quoted in the text (PubMed test, generated by paper_extras.py)", ""]
    a = pd.read_csv(ANOVA_CSV)
    a = a[(a.metric == "accuracy") & (a.test == "pubmed")]
    out += ["## Encoder factors (three-way ANOVA, accuracy, 10 seeds x 12 configurations)", ""]
    df_res = 12 * N_ENC_SEEDS - 12   # residual df (12 configs x 10 seeds, no blocking; as in the encoder analysis)
    for td in TRAIN_DATA:
        out.append(f"- Training data {TRAIN_LABEL[td]}:")
        for r in a[a.train_data == td].itertuples():
            label = " × ".join(TERM_LABEL[t] for t in r.term.split(":"))
            out.append(f"  - {label}: F({int(r.df)}, {df_res}) = {r.F:.2f}, p_Holm {fmt_p(r.p_holm)}, η²_G = {r.eta2_G:.3f}")
    t = pd.read_csv(TRAIN_COMP_CSV)
    out += ["", "## Effect of training data (Welch per configuration, Holm over the 12 configurations)", ""]
    for m, h in (("accuracy", "Accuracy"), ("mcc", "MCC")):
        g = t[(t.metric == m) & (t.test == "pubmed")]
        if len(g) != 12:
            raise ValueError(f"Expected 12 configurations for {m}, got {len(g)}")
        n_sig = int((g.p_holm < 0.05).sum())
        out.append(f"- {h}: Δ > 0 in all 12 configs = {bool((g['diff'] > 0).all())}, Δ = {g['diff'].min():+.3f} to "
                   f"{g['diff'].max():+.3f}, significant after Holm {n_sig}/12")
    out += ["", "## Key comparisons (bootstrap, same as S11)", ""]
    for r in key.itertuples(index=False):
        out.append(f"- {r[1]}: ΔAcc {r[2]} (p_Holm {r[3]}); ΔMCC {r[4]} (p_Holm {r[5]})")
    path = os.path.join(OUT_DIR, "paper_numbers.md")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"[Info] Saved {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    table1()
    prompt_s1()
    lora_curves_s9()
    anova_s10()
    paper_numbers(key_comparisons())


if __name__ == "__main__":
    main()
