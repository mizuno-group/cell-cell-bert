"""Dataset statistics for the paper (Table 1 and the dataset figures).

    uv run python scripts/20_dataset_stats.py

Reads the corpus (data/corpus/{pubmed,semmed}.csv; scripts/01) and the splits (data/splits/; scripts/02):
PubMed 800 (split 22: test 300 + train 450 + dev 50) and SemMed 1,500 (train 1,080 + val 120 + test 300).
Writes outputs/analysis/dataset_stats/:

  summary.csv            per corpus: sentences, labels, PMIDs, distinct cell types, sentence length, in vitro rate
  label_types.csv        relation types (no / change / unidirectional / bidirectional)
  vitro_by_label.csv     in vitro sentences by label
  split_composition.csv  test/train/dev of each PubMed split (22, 24, 42) with labels and relation types
  top_cells_pubmed.csv   most frequent cells in PubMed (Cell Ontology id and term)
  label_types.png, label_types_bar.png, sentence_length.png, top_cells_pubmed.png, report.txt

@Author: Mei Yoshikawa
"""

import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ccbert.analysis import inputs

OUT_DIR = str(inputs.ANALYSIS_DIR / "dataset_stats")
SPLITS = [22, 24, 42]
EXPECTED = {"pubmed": 800, "semmed": 1500}
REL_ORDER = ["no", "change", "unidirectional", "bidirectional"]
REL_LABEL = {"no": "No relation (0)", "change": "Change (1)", "unidirectional": "Unidirectional (1)",
             "bidirectional": "Bidirectional (1)"}
# Muted slate palette that does not clash with the result figures (encoders blue/orange, LoRA purple, API green,
# open LLMs pink). Lightness steps keep the classes distinguishable regardless of color vision:
# L* is about 94 / 75 / 55 / 30, darkening from no relation -> change -> unidirectional -> bidirectional.
REL_COLOR = {"no": "#eeeeee", "change": "#a9bccf", "unidirectional": "#6a87a6", "bidirectional": "#2f4a66"}
REL_TEXT = {"no": "#222222", "change": "#222222", "unidirectional": "white", "bidirectional": "white"}
DS_LABEL = {"pubmed": "PubMed", "semmed": "SemMed"}
DS_COLOR = {"pubmed": "#2a78d6", "semmed": "#e8702a"}
DPI = 600
PUBMED_ID_RE = r"^\d+-\d+-CL:\d+-CL:\d+$"


def read_ids(path):
    return inputs.read_ids(path)


def load_pubmed():
    """PubMed 800 (split 22: test 300 + train 450 + dev 50) with relation type, in vitro and cells from the corpus."""
    split_dir = inputs.SPLITS_DIR / "pubmed_split22"
    df = pd.concat([read_ids(split_dir / f"{s}_replacement.csv").assign(split=s) for s in ("test", "train", "dev")],
                   ignore_index=True)
    df = add_original_sentence(df, [split_dir / f"{s}_boundary.csv" for s in ("test", "train", "dev")])
    if len(df) != EXPECTED["pubmed"] or not df["id"].is_unique:
        raise ValueError(f"Unexpected PubMed size: {len(df)}")
    if not df["id"].str.match(PUBMED_ID_RE).all():
        raise ValueError("Unexpected PubMed id format")

    raw = pd.read_csv(inputs.CORPUS_DIR / "pubmed.csv", dtype={"cell_a_id": str, "cell_b_id": str})
    raw["id"] = (raw["pmid"].astype(str) + "-" + raw["sent_id"].astype(str) + "-" + raw["cell_a_id"] + "-"
                 + raw["cell_b_id"])
    raw = raw.rename(columns={"cell_a_id": "ID_A", "cell_b_id": "ID_B", "cell_a": "Selected_Term_A",
                              "cell_b": "Selected_Term_B"})
    if not raw["id"].is_unique:
        raise ValueError("Duplicated ids in data/corpus/pubmed.csv")
    m = df.merge(raw[["id", "pmid", "ID_A", "ID_B", "Selected_Term_A", "Selected_Term_B", "label", "vitro",
                      "relationship"]].rename(columns={"label": "raw_label"}), on="id", how="left",
                 validate="one_to_one")
    check_merge(m, "PubMed")
    return m


def load_semmed():
    """SemMed 1,500 (train 1,080 + val 120 + test 300) with relation type, in vitro, subject/object and PMID."""
    split_dir = inputs.SPLITS_DIR / "semmed"
    df = pd.concat([read_ids(split_dir / f"{s}_replacement.csv").assign(split=s) for s in ("train", "val", "test")],
                   ignore_index=True)
    df = add_original_sentence(df, [split_dir / f"{s}_boundary.csv" for s in ("train", "val", "test")])
    if len(df) != EXPECTED["semmed"] or not df["id"].is_unique:
        raise ValueError(f"Unexpected SemMed size or duplicated ids: {len(df)}")

    raw = pd.read_csv(inputs.CORPUS_DIR / "semmed.csv", dtype={"pred_id": str})
    raw = raw.rename(columns={"pred_id": "id", "subject": "sub_name", "object": "obj_name"})
    if not raw["id"].is_unique:
        raise ValueError("Duplicated pred_ids in data/corpus/semmed.csv")
    m = df.merge(raw[["id", "pmid", "sub_name", "obj_name", "label", "vitro", "relationship"]]
                 .rename(columns={"label": "raw_label"}), on="id", how="left", validate="one_to_one")
    check_merge(m, "SemMed")
    return m


def check_merge(m, name):
    """Check that every row matches the raw data, labels agree, and relation types are consistent with labels."""
    if m["raw_label"].isna().any():
        raise ValueError(f"{name}: {m['raw_label'].isna().sum()} rows not found in the raw data")
    if not (m["raw_label"].astype(int) == m["label"]).all():
        raise ValueError(f"{name}: labels differ from the raw data")
    if not m["relationship"].isin(REL_ORDER).all():
        raise ValueError(f"{name}: unexpected relationship values {set(m['relationship']) - set(REL_ORDER)}")
    if not ((m["relationship"] == "no") == (m["label"] == 0)).all():
        raise ValueError(f"{name}: relationship 'no' does not match label 0")


def add_original_sentence(df, boundary_paths):
    """Add the original sentence for counting sentence length. The replacement format collapses each cell name to
    a single [CELL0] token, so length is counted on the boundary format with the <E0>/<E1> tags removed."""
    b = pd.concat([read_ids(p) for p in boundary_paths], ignore_index=True)
    if not b["id"].is_unique:
        raise ValueError("Duplicated ids in boundary files")
    b["sentence_orig"] = b["sentence"].str.replace(r"</?E[01]>", "", regex=True)
    if b["sentence_orig"].str.contains(r"<[^>]+>|\[CELL", regex=True).any():
        raise ValueError("Unexpected markup left in original sentences")
    m = df.merge(b[["id", "sentence_orig"]], on="id", how="left", validate="one_to_one")
    if m["sentence_orig"].isna().any():
        raise ValueError(f"{m['sentence_orig'].isna().sum()} rows have no boundary sentence")
    return m


def n_words(sentences):
    return sentences.str.split().str.len()










def summarize(name, df, cells):
    lengths = n_words(df["sentence_orig"])
    row = dict(dataset=DS_LABEL[name], n=len(df), n_pos=int((df["label"] == 1).sum()),
               n_neg=int((df["label"] == 0).sum()), pos_rate=(df["label"] == 1).mean(),
               n_cell_types=len(cells), words_median=lengths.median(), words_mean=lengths.mean(),
               words_min=lengths.min(), words_max=lengths.max(), vitro_rate=df["vitro"].astype(bool).mean())
    row["n_pmid"] = df["pmid"].nunique() if "pmid" in df else np.nan
    return row


def plot_label_types(rel):
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    datasets = list(DS_LABEL)
    for i, ds in enumerate(datasets):
        left = 0.0
        sub = rel[rel["dataset"] == DS_LABEL[ds]].set_index("relationship")
        for r in REL_ORDER:
            frac, n = sub.loc[r, "fraction"], sub.loc[r, "n"]
            # thin white gap between adjacent segments
            ax.barh(i, frac, left=left, color=REL_COLOR[r], edgecolor="white", linewidth=1.5, height=0.6)
            if frac >= 0.03:
                ax.text(left + frac / 2, i, f"{n}\n({frac:.0%})", ha="center", va="center",
                        fontsize=7 if frac >= 0.07 else 5.5,
                        color=REL_TEXT[r])
            left += frac
    ax.set_yticks(range(len(datasets)), [f"{DS_LABEL[d]}\n(n={int(rel[rel['dataset'] == DS_LABEL[d]]['n'].sum())})"
                                         for d in datasets])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=REL_COLOR[r], edgecolor="#555555", linewidth=0.6, label=REL_LABEL[r])
               for r in REL_ORDER]
    ax.legend(handles=handles, ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # no title: this is a paper figure, described in the caption
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "label_types_bar.png"), dpi=DPI)
    plt.close(fig)


def plot_label_types_pie(rel):
    """Donut chart of relation types in paper-figure style: panel letters (a)(b) with titles, percentages in the
    wedges, a legend on the right grouped by label 0/1 (label 1 = change + unidirectional + bidirectional), and the
    count in the center. The bar version is label_types_bar.png."""
    from matplotlib.lines import Line2D
    edge = dict(edgecolor="#4d4d4d", linewidth=0.5)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for k, (ax, ds) in enumerate(zip(axes, DS_LABEL)):
        sub = rel[rel["dataset"] == DS_LABEL[ds]].set_index("relationship").loc[REL_ORDER]
        total = int(sub["n"].sum())
        wedges, _ = ax.pie(sub["n"], radius=1.0, colors=[REL_COLOR[r] for r in REL_ORDER], startangle=90,
                           counterclock=False, wedgeprops=dict(width=0.42, **edge))
        for w, r in zip(wedges, REL_ORDER):
            frac = sub.loc[r, "fraction"]
            ang = np.deg2rad((w.theta1 + w.theta2) / 2)
            if frac >= 0.08:
                ax.text(0.79 * np.cos(ang), 0.79 * np.sin(ang), f"{frac * 100:.1f}%", ha="center", va="center",
                        fontsize=7, color=REL_TEXT[r])
            else:
                # narrow wedge: short leader line from just outside the ring, bent horizontally, label kept close
                cx, cy = np.cos(ang), np.sin(ang)
                side = 1 if cx >= 0 else -1
                x1, y1 = 1.08 * cx, 1.08 * cy
                ax.plot([1.0 * cx, x1, x1 + 0.1 * side], [1.0 * cy, y1, y1], color="#4d4d4d", lw=0.5)
                ax.text(x1 + 0.13 * side, y1, f"{frac * 100:.1f}%", ha="left" if side > 0 else "right",
                        va="center", fontsize=7, color="#222222")
        ax.text(0, 0, f"n = {total:,}", ha="center", va="center", fontsize=8, color="#222222")
        ax.set_title(f"({'ab'[k]}) {DS_LABEL[ds]}", fontsize=9, loc="center", color="#222222")
        ax.set_aspect("equal")
    # legend grouped under label 0/1 headings (headings use an empty handle)
    blank = Line2D([], [], linestyle="none")
    handles = [blank, plt.Rectangle((0, 0), 1, 1, facecolor=REL_COLOR["no"], **edge),
               blank] + [plt.Rectangle((0, 0), 1, 1, facecolor=REL_COLOR[r], **edge) for r in REL_ORDER[1:]]
    labels = ["Label 0", "No relation", "Label 1"] + [REL_LABEL[r].split(" (")[0] for r in REL_ORDER[1:]]
    leg = fig.legend(handles, labels, loc="center right", fontsize=7.5, frameon=False, handlelength=1.1,
                     borderaxespad=0.3, labelspacing=0.45)
    for t, lab in zip(leg.get_texts(), labels):
        if lab.startswith("Label"):
            t.set_fontweight("bold")
            t.set_x(-18)   # align headings with the color swatches
    fig.subplots_adjust(left=0.01, right=0.80, top=0.90, bottom=0.03, wspace=0.08)
    fig.savefig(os.path.join(OUT_DIR, "label_types.png"), dpi=DPI)
    plt.close(fig)


def plot_sentence_length(data):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.arange(0, 101, 4)
    for ds, df in data.items():
        lengths = n_words(df["sentence_orig"]).clip(upper=100)
        ax.hist(lengths, bins=bins, density=True, histtype="step", linewidth=2, color=DS_COLOR[ds],
                label=f"{DS_LABEL[ds]} (median {n_words(df['sentence_orig']).median():.0f})")
    ax.set_xlabel("Sentence length (words; >100 shown at 100)")
    ax.set_ylabel("Density")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sentence_length.png"), dpi=DPI)
    plt.close(fig)


def plot_top_cells(top):
    fig, ax = plt.subplots(figsize=(6, 5))
    t = top.head(20).iloc[::-1]
    ax.barh(range(len(t)), t["n"], color=DS_COLOR["pubmed"], height=0.7)
    ax.set_yticks(range(len(t)), t["term"], fontsize=7)
    for i, n in enumerate(t["n"]):
        ax.text(n + 0.5, i, str(n), va="center", fontsize=6, color="#444444")
    ax.set_xlabel("Occurrences in PubMed 800 (cell A or B)")
    # no title: this is a paper figure, described in the caption
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "top_cells_pubmed.png"), dpi=DPI)
    plt.close(fig)


def split_composition(pubmed):
    """Counts, labels and relation types of test/train/dev per split; checks each split covers exactly PubMed 800."""
    rel = pubmed.set_index("id")["relationship"]
    rows = []
    for s in SPLITS:
        d = inputs.SPLITS_DIR / f"pubmed_split{s}"
        df = pd.concat([read_ids(d / f"{p}_replacement.csv").assign(part=p) for p in ("test", "train", "dev")],
                       ignore_index=True)
        if set(df["id"]) != set(pubmed["id"]) or len(df) != len(pubmed):
            raise ValueError(f"split{s} does not cover exactly the PubMed 800")
        df["relationship"] = df["id"].map(rel)
        for part, g in df.groupby("part"):
            row = dict(split=f"split{s}", part=part, n=len(g), n_pos=int((g["label"] == 1).sum()),
                       n_neg=int((g["label"] == 0).sum()))
            row.update({r: int((g["relationship"] == r).sum()) for r in REL_ORDER})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pubmed, semmed = load_pubmed(), load_semmed()
    data = {"pubmed": pubmed, "semmed": semmed}

    pubmed_cells = Counter(list(pubmed["ID_A"]) + list(pubmed["ID_B"]))
    id2term = {}
    for a, b in (("ID_A", "Selected_Term_A"), ("ID_B", "Selected_Term_B")):
        for i, t in zip(pubmed[a], pubmed[b]):
            id2term.setdefault(i, Counter())[t] += 1
    semmed_cells = Counter(list(semmed["sub_name"].str.lower()) + list(semmed["obj_name"].str.lower()))

    summary = pd.DataFrame([summarize("pubmed", pubmed, pubmed_cells), summarize("semmed", semmed, semmed_cells)])
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

    rel_rows = []
    for ds, df in data.items():
        counts = df["relationship"].value_counts()
        for r in REL_ORDER:
            rel_rows.append(dict(dataset=DS_LABEL[ds], relationship=r, label=0 if r == "no" else 1,
                                 n=int(counts.get(r, 0)), fraction=counts.get(r, 0) / len(df)))
    rel = pd.DataFrame(rel_rows)
    rel.to_csv(os.path.join(OUT_DIR, "label_types.csv"), index=False)

    vitro = pd.concat([pd.crosstab(df["label"], df["vitro"].astype(bool)).assign(dataset=DS_LABEL[ds])
                       for ds, df in data.items()]).reset_index()
    vitro.to_csv(os.path.join(OUT_DIR, "vitro_by_label.csv"), index=False)

    comp = split_composition(pubmed)
    comp.to_csv(os.path.join(OUT_DIR, "split_composition.csv"), index=False)

    top = pd.DataFrame([dict(cl_id=i, term=id2term[i].most_common(1)[0][0], n=n)
                        for i, n in pubmed_cells.most_common()])
    top.to_csv(os.path.join(OUT_DIR, "top_cells_pubmed.csv"), index=False)

    plot_label_types(rel)
    plot_label_types_pie(rel)
    plot_sentence_length(data)
    plot_top_cells(top)

    with open(os.path.join(OUT_DIR, "report.txt"), "w") as f:
        f.write("Dataset statistics\n\n")
        f.write("Overall (cell types: distinct CL ids for PubMed, distinct names for SemMed; PMIDs for PubMed only):\n")
        f.write(summary.round(3).to_string(index=False) + "\n\n")
        f.write("Relation types:\n" + rel.round(3).to_string(index=False) + "\n\n")
        f.write("In vitro (column: vitro):\n" + vitro.to_string(index=False) + "\n\n")
        f.write("Composition of each PubMed split:\n" + comp.to_string(index=False) + "\n\n")
        f.write("Most frequent cells in PubMed (top 20):\n" + top.head(20).to_string(index=False) + "\n")
    print(open(os.path.join(OUT_DIR, "report.txt")).read())


if __name__ == "__main__":
    main()
