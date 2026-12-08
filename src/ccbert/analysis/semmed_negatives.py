"""Are SemMed negatives harder than PubMed negatives? (SemRep detected a cell-cell relation, a human said no.)

    uv run python scripts/19_semmed_negatives.py extract    # once; streams the SemMedDB tables (~10 min)
    uv run python scripts/19_semmed_negatives.py analyze

Stage extract: from the SemMedDB release (UMLS license required; semmedVER43_2024_R_{SENTENCE,PREDICATION,
PREDICATION_AUX}.csv.gz, by default in data/; see --semmed_dir) take every sentence of the PMIDs of the 800 PubMed
sentences and its SemRep predications with the subject and object text.

Stage analyze: split the 800 PubMed sentences by what SemRep found for the two cell mentions (interacts: an
INTERACTS_WITH predication between them, as SemMed was collected; pair_other: another predication between them;
cellcell: a cell-cell predication not between them; none; unmatched: sentence not in SemMedDB) and compare the
accuracy on negatives (TNR) and positives (TPR) with the SemMed test set. Judges are the systems not trained on
either corpus (open LLMs of scripts/05 and the first API run of scripts/07; thinking models: mean over
generation seeds); the PubMed-only encoders are shown as a supplement. 95% CIs by item bootstrap
(B=10000, seed 0); differences with Holm per judge and metric.

Writes outputs/analysis/semmed_negatives/.

@Author: Mei Yoshikawa
"""
import os
import re
import sys
import argparse
import difflib
import contextlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbert.analysis import inputs
from ccbert.data.sources import semmed_rows, semmed_text

EXP_OUTPUT_DIR = str(inputs.ANALYSIS_DIR / "semmed_negatives")
SEMMED_DIR = str(inputs.DATA_DIR)
SEMMED_FILES = {"sentence": "semmedVER43_2024_R_SENTENCE.csv.gz", "predication": "semmedVER43_2024_R_PREDICATION.csv.gz",
                "aux": "semmedVER43_2024_R_PREDICATION_AUX.csv.gz"}
# Columns (0-based) of the SemMedDB CSV dumps (read with ccbert.data.sources.semmed_rows). SENTENCE is read with the
# default CSV dialect (unescape_quotes=False) as for the annotated SemMed sentences; PREDICATION and PREDICATION_AUX
# with the escaped quotes decoded
# SENTENCE: SENTENCE_ID, PMID, TYPE, NUMBER, SENT_START_INDEX, SENTENCE, ...
SENT_COLS = {"sent_id": 0, "pmid": 1, "type": 2, "num": 3, "sentence": 5}
# PREDICATION: PREDICATION_ID, SENTENCE_ID, PMID, PREDICATE, SUBJECT_CUI, SUBJECT_NAME, SUBJECT_SEMTYPE,
# SUBJECT_NOVELTY, OBJECT_CUI, OBJECT_NAME, OBJECT_SEMTYPE, ...
PRED_COLS = {"pred_id": 0, "sent_id": 1, "pmid": 2, "predicate": 3, "sub_name": 5, "sub_ty": 6, "obj_name": 9,
             "obj_ty": 10}
# PREDICATION_AUX: PREDICATION_AUX_ID, PREDICATION_ID, SUBJECT_TEXT, ..., OBJECT_TEXT (12th column), ...
AUX_COLS = {"pred_id": 1, "sub_text": 2, "obj_text": 11}
N_PUBMED = 800
SENT_PATH = os.path.join(EXP_OUTPUT_DIR, "semmeddb_sentences.csv")
PRED_PATH = os.path.join(EXP_OUTPUT_DIR, "semmeddb_predications.csv")


# ============================================================================
#  Stage 1: extraction from SemMedDB
# ============================================================================
def load_pubmed():
    """PubMed 800 (boundary format, corpus order) with PMIDs."""
    df = inputs.full_pubmed("boundary")
    if len(df) != N_PUBMED or not df["id"].is_unique:
        raise ValueError(f"Unexpected PubMed 800: n={len(df)}")
    df["pmid"] = df["id"].str.split("-").str[0].astype(float).astype(int)
    return df


def _scan(args):
    """Rows of one SemMedDB table whose key column is in ``keys`` (only the columns in ``cols``)."""
    path, cols, key, keys, unescape_quotes = args
    out, n_latin1 = [], 0
    for n, row in enumerate(semmed_rows(path, unescape_quotes), start=1):
        if int(row[cols[key]]) in keys:
            rec, latin1 = {}, False
            for c, i in cols.items():
                rec[c], flag = semmed_text(row[i])
                latin1 |= flag
            out.append(rec)
            n_latin1 += latin1
        if n % 20_000_000 == 0:
            print(f"[Info] {os.path.basename(path)}: {n:,} rows, kept {len(out):,}", flush=True)
    print(f"[Info] {os.path.basename(path)}: kept {len(out):,} rows ({n_latin1} decoded as Latin-1)", flush=True)
    return pd.DataFrame(out, columns=list(cols))


def extract(semmed_dir=SEMMED_DIR):
    pmids = set(load_pubmed()["pmid"].unique().tolist())
    paths = {k: os.path.join(semmed_dir, f) for k, f in SEMMED_FILES.items()}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"SemMedDB files not found: {missing}")
    os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)
    with Pool(2) as pool:
        sents, preds = pool.map(_scan, [(paths["sentence"], SENT_COLS, "pmid", pmids, False),
                                        (paths["predication"], PRED_COLS, "pmid", pmids, True)])
    aux = _scan((paths["aux"], AUX_COLS, "pred_id", set(preds["pred_id"].astype(int)), True))
    for df, c in ((sents, "sent_id"), (preds, "pred_id"), (aux, "pred_id")):
        df[c] = df[c].astype(int)
    sents["pmid"] = sents["pmid"].astype(int)
    preds["pmid"] = preds["pmid"].astype(int)
    preds["sent_id"] = preds["sent_id"].astype(int)
    preds = preds.merge(aux, on="pred_id", how="left")   # one row per (predication, AUX row)
    sents = sents.sort_values(["pmid", "sent_id"]).reset_index(drop=True)[
        ["pmid", "sent_id", "type", "num", "sentence"]]
    preds = preds.sort_values(["pmid", "sent_id", "pred_id"]).reset_index(drop=True)[
        ["pmid", "sent_id", "pred_id", "predicate", "sub_name", "sub_ty", "obj_name", "obj_ty", "sub_text", "obj_text"]]
    sents.to_csv(SENT_PATH, index=False)
    preds.to_csv(PRED_PATH, index=False)
    print(f"[Info] PMIDs found: {sents['pmid'].nunique()}/{len(pmids)}, sentences {len(sents)}, "
          f"predications {len(preds)} (without AUX row: {preds['sub_text'].isna().sum()})")
    print(f"[Info] Saved {SENT_PATH}, {PRED_PATH}")


# ============================================================================
#  Stage 2: analysis
# ============================================================================



MATCH_RATIO = 0.9
N_BOOT = 10000
BOOT_SEED = 0
# interacts = an INTERACTS_WITH predication links the two mentions (as SemMed was collected); pair_other = a
# predication links them but none is INTERACTS_WITH (PART_OF, LOCATION_OF, ...)
GROUPS = ["interacts", "pair_other", "cellcell", "none", "unmatched"]
GROUP_LABEL = {"interacts": "PubMed: SemRep INTERACTS_WITH between the two cells",
               "pair_other": "PubMed: other SemRep predicate between the two cells",
               "cellcell": "PubMed: other cell-cell predication",
               "none": "PubMed: no cell-cell predication", "unmatched": "PubMed: sentence not in SemMedDB",
               "semmed": "SemMed test (all)", "semmed_interacts": "SemMed test: INTERACTS_WITH"}
# short tick labels for the figure (full definitions in report.txt and GROUP_LABEL)
SHORT_LABEL = {"none": "PubMed\nno cell-cell\npred.", "cellcell": "PubMed\nother\ncell-cell", "pair_other":
               "PubMed\npair: other\npredicate", "interacts": "PubMed\npair:\nINTERACTS", "unmatched":
               "PubMed\nnot in\nSemMedDB", "semmed": "SemMed\n(all)", "semmed_interacts": "SemMed\nINTERACTS"}
COLOR = {"interacts": "#d45a1e", "pair_other": "#f5b07a", "cellcell": "#f0d2b8", "none": "#2a78d6",
         "unmatched": "#c8c8c8", "semmed": "#8f3a10", "semmed_interacts": "#5c240a"}


def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def mentions(sentence):
    m0 = re.search(r"<E0>(.*?)</E0>", sentence)
    m1 = re.search(r"<E1>(.*?)</E1>", sentence)
    if m0 is None or m1 is None:
        raise ValueError(f"Entity tags not found: {sentence}")
    return norm(m0.group(1)), norm(m1.group(1))


def same_mention(a, b):
    return bool(a) and bool(b) and (a in b or b in a)


def assign_groups(pubmed, sents, preds):
    """For each of the PubMed 800, match the sentence in SemMedDB and assign its group."""
    sents = sents.assign(norm=sents["sentence"].map(norm))
    preds = preds.assign(sub_n=preds["sub_text"].map(norm), obj_n=preds["obj_text"].map(norm))
    by_pmid = dict(tuple(sents.groupby("pmid")))
    rows = []
    for r in pubmed.itertuples():
        text = norm(re.sub(r"</?E[01]>", "", r.sentence))
        e0, e1 = mentions(r.sentence)
        cand = by_pmid.get(r.pmid)
        match, ratio = None, np.nan
        if cand is not None:
            exact = cand[cand["norm"] == text]
            if len(exact):
                match, ratio = exact.iloc[0], 1.0
            else:
                ratios = cand["norm"].map(lambda s: difflib.SequenceMatcher(None, s, text).ratio())
                if ratios.max() >= MATCH_RATIO:
                    match, ratio = cand.loc[ratios.idxmax()], float(ratios.max())
        group, n_pred, n_cell, pair_pred = "unmatched", 0, 0, ""
        if match is not None:
            p = preds[preds["sent_id"] == match["sent_id"]]
            cell = p[(p["sub_ty"] == "cell") & (p["obj_ty"] == "cell")]
            pair = p[p.apply(lambda q: (same_mention(q.sub_n, e0) and same_mention(q.obj_n, e1))
                             or (same_mention(q.sub_n, e1) and same_mention(q.obj_n, e0)), axis=1)] if len(p) else p
            n_pred, n_cell = p["pred_id"].nunique(), cell["pred_id"].nunique()
            pair_pred = ";".join(sorted(pair["predicate"].unique()))
            group = ("interacts" if "INTERACTS_WITH" in set(pair["predicate"]) else "pair_other" if len(pair)
                     else "cellcell" if len(cell) else "none")
        rows.append(dict(id=r.id, pmid=r.pmid, label=int(r.label), group=group, match_ratio=ratio,
                         n_predications=n_pred, n_cell_predications=n_cell, pair_predicates=pair_pred,
                         semmeddb_sentence=None if match is None else match["sentence"]))
    return pd.DataFrame(rows)


SEMMED_CORPUS_PATH = str(inputs.CORPUS_DIR / "semmed.csv")


def semmed_predicates(sm_df):
    """Predicate of each SemMed test row. pred_ids can repeat in the raw data, so check that all rows with the same
    pred_id share a single predicate (raise otherwise)."""
    raw = pd.read_csv(SEMMED_CORPUS_PATH, dtype={"pred_id": str})
    preds = raw.groupby("pred_id")["predicate"].agg(lambda s: sorted(s.unique()))
    pid = sm_df["id"].str.replace(r"\.0$", "", regex=True)
    missing = ~pid.isin(preds.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} SemMed test ids are not found in {SEMMED_CORPUS_PATH}")
    found = preds.loc[pid]
    ambiguous = found.map(len) != 1
    if ambiguous.any():
        raise ValueError(f"{ambiguous.sum()} SemMed test ids have more than one predicate: {found[ambiguous].head()}")
    return found.map(lambda v: v[0]).to_numpy()


def load_judges(system_cmp, resplit, test_df, test):
    """{judge name: (runs x n) predictions}. test is pubmed (800) or semmed (300)."""
    if test == "pubmed":
        dec, _ = system_cmp.load_decoder_preds(test_df)
        api, _ = resplit.load_api_preds(test_df)
    else:
        dec, _ = system_cmp.load_decoder_preds_semmed(test_df)
        api, _ = system_cmp.load_api_preds(test_df, "semmed")
        api = {f"api:{k}": v for k, v in api.items()}
    return {f"dec:{k}": v for k, v in dec.items()} | api


def load_encoders(system_cmp, labels, test):
    """Stacked (120 x 300) predictions of the PubMed-only encoders of scripts/04 (12 configurations x 10 seeds)."""
    preds = system_cmp.load_encoder_preds(labels, test)
    return np.vstack([preds[("pubmed", m)] for m in system_cmp.MODELS])


def recall_matrix(judges, y):
    """(judges x items) fraction correct per item (averaged over runs)."""
    return np.vstack([(p == y[None, :]).mean(axis=0) for p in judges.values()])


def analyze():
    from ccbert.analysis import common
    from ccbert.analysis import encoders
    from ccbert.analysis import resplit
    from ccbert.analysis import systems as system_cmp
    pubmed = load_pubmed()
    sents, preds = pd.read_csv(SENT_PATH), pd.read_csv(PRED_PATH)
    groups = assign_groups(pubmed, sents, preds)
    groups.to_csv(os.path.join(EXP_OUTPUT_DIR, "item_groups.csv"), index=False)

    # judge predictions on the R-format 800 (check the id order matches the boundary-format 800)
    pm_r = inputs.full_pubmed()
    if not pm_r["id"].equals(pubmed["id"]) or not np.array_equal(pm_r["label"], pubmed["label"]):
        raise ValueError("R and B versions of PubMed 800 differ in id or label order")
    labels = encoders.load_labels()
    sm_df = labels["R"]["semmed"]
    y_pm, y_sm = pm_r["label"].to_numpy().astype(int), sm_df["label"].to_numpy().astype(int)
    judges_pm, judges_sm = load_judges(system_cmp, resplit, pm_r, "pubmed"), load_judges(system_cmp, resplit, sm_df, "semmed")
    if list(judges_pm) != list(judges_sm):
        raise ValueError("Judges differ between PubMed and SemMed")
    acc_pm, acc_sm = recall_matrix(judges_pm, y_pm), recall_matrix(judges_sm, y_sm)   # (judges x 800), (judges x 300)

    # PubMed-only encoders: split 22 test 300 only
    pm300 = labels["R"]["pubmed"]
    pos300 = pd.Series(np.arange(len(pm_r)), index=pm_r["id"]).loc[pm300["id"]].to_numpy()
    enc_pm = (load_encoders(system_cmp, labels, "pubmed") == pm300["label"].to_numpy()[None, :]).mean(axis=0)
    enc_sm = (load_encoders(system_cmp, labels, "semmed") == y_sm[None, :]).mean(axis=0)

    # also save per-item fraction correct (mean over judges); SemMed items get the raw SemRep predicate by id
    groups["zeroshot_correct"] = acc_pm.mean(axis=0)
    groups.to_csv(os.path.join(EXP_OUTPUT_DIR, "item_groups.csv"), index=False)
    sm_items = sm_df[["id", "sentence", "label"]].assign(zeroshot_correct=acc_sm.mean(axis=0),
                                                         predicate=semmed_predicates(sm_df))
    sm_items.to_csv(os.path.join(EXP_OUTPUT_DIR, "semmed_items.csv"), index=False)

    # item sets: name -> (per-item fraction correct (mean over judges), labels)
    g = groups["group"].to_numpy()
    sets = {grp: (acc_pm[:, g == grp].mean(axis=0), y_pm[g == grp]) for grp in GROUPS}
    sets["semmed"] = (acc_sm.mean(axis=0), y_sm)
    sm_int = (sm_items["predicate"] == "INTERACTS_WITH").to_numpy()
    sets["semmed_interacts"] = (acc_sm.mean(axis=0)[sm_int], y_sm[sm_int])
    g300 = g[pos300]
    enc_sets = {grp: (enc_pm[g300 == grp], pm300["label"].to_numpy()[g300 == grp]) for grp in GROUPS}
    enc_sets["semmed"] = (enc_sm, y_sm)
    enc_sets["semmed_interacts"] = (enc_sm[sm_int], y_sm[sm_int])

    zs_label = f"zero-shot ({acc_pm.shape[0]} systems)"
    rng = np.random.default_rng(BOOT_SEED)
    boot, rows = {}, []
    for judge, ss in ((zs_label, sets), ("encoder PubMed-only (120 runs)", enc_sets)):
        for name, (acc, y) in ss.items():
            for label, metric in ((0, "tnr"), (1, "tpr")):
                v = acc[y == label]
                if len(v) == 0:
                    rows.append(dict(judge=judge, set=name, metric=metric, n=0, point=np.nan, ci_lo=np.nan, ci_hi=np.nan))
                    continue
                b = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
                boot[(judge, name, metric)] = b
                rows.append(dict(judge=judge, set=name, metric=metric, n=len(v), point=float(v.mean()),
                                 ci_lo=float(np.percentile(b, 2.5)), ci_hi=float(np.percentile(b, 97.5))))
    rec = pd.DataFrame(rows)
    rec.to_csv(os.path.join(EXP_OUTPUT_DIR, "group_recall.csv"), index=False)

    comp = []
    for judge in (zs_label, "encoder PubMed-only (120 runs)"):
        for metric in ("tnr", "tpr"):
            for a, b in (("interacts", "none"), ("pair_other", "none"), ("semmed", "none"),
                         ("semmed_interacts", "interacts")):
                if (judge, a, metric) not in boot or (judge, b, metric) not in boot:
                    continue
                d = boot[(judge, a, metric)] - boot[(judge, b, metric)]   # independent resamples: the item sets differ
                pa = rec.set_index(["judge", "set", "metric"]).loc[(judge, a, metric), "point"]
                pb = rec.set_index(["judge", "set", "metric"]).loc[(judge, b, metric), "point"]
                comp.append(dict(judge=judge, metric=metric, a=a, b=b, diff=pa - pb,
                                 ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)),
                                 p=system_cmp.boot_p(d)))
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["judge", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = common.holm(comp.loc[idx, "p"])
    comp.to_csv(os.path.join(EXP_OUTPUT_DIR, "comparisons.csv"), index=False)

    report_path = os.path.join(EXP_OUTPUT_DIR, "report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(common._Tee(sys.__stdout__, fh)):
        print(f"PubMed 800 matching: PMID in SemMedDB {groups['pmid'].isin(sents['pmid']).sum()}, "
              f"sentence found {(groups['group'] != 'unmatched').sum()} "
              f"(exact {(groups['match_ratio'] == 1).sum()}, similarity >= {MATCH_RATIO} "
              f"{((groups['match_ratio'] < 1) & groups['match_ratio'].notna()).sum()})")
        print("\n[Group x label (PubMed 800)]")
        print(pd.crosstab(groups["group"], groups["label"]).reindex(GROUPS).to_string())
        print("\n[Predicates of the pair groups]")
        print(groups.loc[groups["group"].isin(["interacts", "pair_other"]),
                         ["pair_predicates", "label"]].value_counts().to_string())
        print(f"\n[Judges] {list(judges_pm)}")
        print(f"\n[Accuracy per group (mean over judges) [95% CI, item bootstrap], B={N_BOOT}]")
        for r in rec.itertuples():
            print(f"  {r.judge:32s} {r.metric}  {GROUP_LABEL[r.set]:40s} n={r.n:>4d}  "
                  f"{r.point:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]")
        print(f"\n[Accuracy on negatives per predicate (mean over {acc_pm.shape[0]} untrained systems; "
              "few items, indicative only)]")
        neg = groups[(groups["label"] == 0) & groups["group"].isin(["interacts", "pair_other"])]
        for pred, sub in neg.groupby("pair_predicates"):
            print(f"  PubMed pair  {pred:24s} n={len(sub):>4d}  {sub['zeroshot_correct'].mean():.3f}")
        for pred, sub in sm_items[sm_items["label"] == 0].groupby("predicate"):
            print(f"  SemMed       {pred:24s} n={len(sub):>4d}  {sub['zeroshot_correct'].mean():.3f}")
        print("\n[Comparisons (diff = a - b; Holm per judge x metric; independent resamples as the item sets differ)]")
        for r in comp.itertuples():
            print(f"  {r.judge:32s} {r.metric}  {r.a:8s} - {r.b:8s} {r.diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                  f"  p={r.p:.4f} holm={r.p_holm:.4f} {common.stars(r.p_holm)}")
    print(f"[Info] Saved {report_path}")
    plot_recall(rec, common.COLOR_INK)


def plot_recall(rec, ink):
    order = ["none", "cellcell", "pair_other", "interacts", "unmatched", "semmed", "semmed_interacts"]
    judges = rec["judge"].unique()
    fig, axes = plt.subplots(len(judges), 2, figsize=(11, 3.4 * len(judges)), sharey=True, squeeze=False)
    for i, judge in enumerate(judges):
        for j, metric in enumerate(["tnr", "tpr"]):
            ax = axes[i, j]
            s = rec[(rec.judge == judge) & (rec.metric == metric)].set_index("set").reindex(order)
            x = np.arange(len(order))
            ok = s["n"].fillna(0).to_numpy() > 0
            ax.bar(x[ok], s["point"][ok], color=[COLOR[o] for o in np.array(order)[ok]], width=0.7,
                   edgecolor="white", linewidth=2, zorder=2)
            ax.errorbar(x[ok], s["point"][ok], yerr=[(s["point"] - s["ci_lo"])[ok], (s["ci_hi"] - s["point"])[ok]],
                        fmt="none", ecolor=ink, capsize=3, lw=1, zorder=3)
            for k in x[ok]:
                ax.text(k, s["ci_hi"].iloc[k] + 0.02, f"{s['point'].iloc[k]:.2f}\n(n={int(s['n'].iloc[k])})",
                        ha="center", fontsize=7, color=ink)
            ax.set_xticks(x, [SHORT_LABEL[o] for o in order], fontsize=7)
            ax.set_ylim(0, 1.15)
            ax.set_title(f"{judge}: {'TNR (label 0)' if metric == 'tnr' else 'TPR (label 1)'}", fontsize=9, color=ink)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, "group_recall.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Analysis of how hard SemMed negatives are.")
    parser.add_argument("stage", choices=["extract", "analyze"])
    parser.add_argument("--semmed_dir", default=SEMMED_DIR,
                        help="extract: directory with semmedVER43_2024_R_{SENTENCE,PREDICATION,PREDICATION_AUX}.csv.gz")
    args = parser.parse_args()
    if args.stage == "extract":
        extract(args.semmed_dir)
    else:
        analyze()


if __name__ == "__main__":
    main()
