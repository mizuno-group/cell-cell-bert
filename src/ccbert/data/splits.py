"""Train/dev/test splits.

PubMed (benchmark, 800 sentences)
    Rows sharing a PMID, a PubMed sentence ID or the same sentence text are grouped, and groups are assigned
    to test (150 per label), dev (25 per label) and train (the remaining 450) so that no paper or sentence is
    shared between parts.

SemMed (auxiliary training data, 1,500 sentences)
    Stratified split into test (300) and train/val (1,080/120). SemMed train/val rows whose sentence also
    occurs in PubMed are removed; the remaining train + val rows are the "+SemMed" training data.

Every file is written in two formats: ``*_boundary.csv`` (B) and ``*_replacement.csv`` (R), with the columns
``id, sentence, label``.

@Author: Mei Yoshikawa
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ccbert.data.markup import (TAG_RE, apply_boundary_tags, normalize_boundary_tags, restore_boundary_from_replacement,
                                strip_bracket_annotations, to_replacement)

SEMMED_SPLIT_SEED = 22   # the SemMed split is the same for every PubMed split
SEMMED_TEST_SIZE = 300
SEMMED_VAL_RATIO = 0.1


def pubmed_boundary(corpus: pd.DataFrame) -> pd.DataFrame:
    """``id, sentence, label`` (boundary format) for the 800 PubMed rows, in corpus order."""
    df = corpus.copy()
    df["sentence"] = [restore_boundary_from_replacement(s, a, b)
                      for s, a, b in zip(df["sentence"], df["cell_a"], df["cell_b"])]
    df["id"] = (df["pmid"].astype(str) + "-" + df["sent_id"].astype(str) + "-" + df["cell_a_id"] + "-"
                + df["cell_b_id"])
    if df["id"].duplicated().any():
        raise ValueError("Duplicated PubMed ids")
    return df[["id", "sentence", "label", "pmid", "sent_id"]].reset_index(drop=True)


def semmed_boundary(corpus: pd.DataFrame) -> pd.DataFrame:
    """``id, sentence, label`` (boundary format) for the 1,500 SemMed rows: label-0 rows first, then label-1 rows."""
    df = corpus.copy()
    df["sentence"] = (df["sentence"].map(apply_boundary_tags).map(normalize_boundary_tags)
                      .map(strip_bracket_annotations))
    df["id"] = df["pred_id"].astype(str)
    df = pd.concat([df[df["label"] == 0], df[df["label"] == 1]])
    return df[["id", "sentence", "label"]].reset_index(drop=True)


def text_key(sentence: str) -> str:
    """Key for comparing sentences: tags removed, alphanumerics only, lower case."""
    return re.sub(r"[^a-z0-9]", "", TAG_RE.sub("", str(sentence)).lower())


def assign_groups(df: pd.DataFrame) -> np.ndarray:
    """Group rows that share a PMID, a sentence ID or a sentence (union-find)."""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for col in ("pmid", "sent_id", "text_key"):
        first = {}
        for i, key in enumerate(df[col]):
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    return np.array([find(i) for i in range(len(df))])


def select_groups(df: pd.DataFrame, n_per_label: int, seed: int) -> set:
    """Visit groups in random order and keep those that fit; the selection must reach n_per_label for each label."""
    counts = df.groupby("group")["label"].value_counts().unstack(fill_value=0)
    order = np.random.RandomState(seed).permutation(counts.index.to_numpy())
    chosen, n0, n1 = [], 0, 0
    for g in order:
        c0, c1 = int(counts.at[g, 0]), int(counts.at[g, 1])
        if n0 + c0 <= n_per_label and n1 + c1 <= n_per_label:
            chosen.append(g)
            n0, n1 = n0 + c0, n1 + c1
    if (n0, n1) != (n_per_label, n_per_label):
        raise ValueError(f"Could not fill the selection: label0={n0}, label1={n1}, expected {n_per_label} each")
    return set(chosen)


def split_pubmed(pubmed: pd.DataFrame, seed: int, n_test: int = 300, n_dev: int = 50) -> dict[str, pd.DataFrame]:
    """Group split of PubMed into test / train / dev."""
    df = pubmed.copy()
    df["pmid"], df["sent_id"] = df["pmid"].astype(str), df["sent_id"].astype(str)
    df["text_key"] = df["sentence"].map(text_key)
    df["group"] = assign_groups(df)
    is_test = df["group"].isin(select_groups(df, n_test // 2, seed))
    test, rest = df[is_test], df[~is_test]
    is_dev = rest["group"].isin(select_groups(rest, n_dev // 2, seed))
    parts = {"test": test, "train": rest[~is_dev], "dev": rest[is_dev]}
    for col in ("pmid", "sent_id", "text_key"):
        for a in parts:
            for b in parts:
                if a < b and set(parts[a][col]) & set(parts[b][col]):
                    raise AssertionError(f"{col} shared between {a} and {b}")
    return parts


def split_semmed(semmed: pd.DataFrame, pubmed: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """SemMed test / train / val; train and val rows with the same sentence as a PubMed row are removed."""
    train_all, test = train_test_split(semmed, test_size=SEMMED_TEST_SIZE, stratify=semmed["label"],
                                       random_state=SEMMED_SPLIT_SEED)
    train, val = train_test_split(train_all, test_size=SEMMED_VAL_RATIO, stratify=train_all["label"],
                                  random_state=SEMMED_SPLIT_SEED)
    pubmed_keys = set(pubmed["sentence"].map(text_key))
    parts, removed = {"test": test}, []
    for name, df in (("train", train), ("val", val)):
        hit = df["sentence"].map(text_key).isin(pubmed_keys)
        removed.append(df[hit].assign(part=name))
        parts[name] = df[~hit]
    return parts, pd.concat(removed)


def write_both_formats(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    b = df[["id", "sentence", "label"]]
    b.to_csv(out_dir / f"{name}_boundary.csv", index=False)
    b.assign(sentence=b["sentence"].map(to_replacement)).to_csv(out_dir / f"{name}_replacement.csv", index=False)
