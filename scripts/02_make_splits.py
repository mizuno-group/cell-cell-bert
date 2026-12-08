"""Make the train/dev/test splits from the reconstructed corpus.

    uv run python scripts/02_make_splits.py                      # main split (seed 22)
    uv run python scripts/02_make_splits.py --split_seeds 22 24 42   # + the two alternative splits

The paper's splits are also released as id lists (data/release/splits.csv, downloaded from the Hugging Face dataset
if missing): for the split seeds listed there, the script checks that the algorithm gives exactly the released
splits and writes the released ones (so the paper's splits are kept even if a library changes the algorithm's result).
Use --no_release to skip the check.

Outputs (per split seed S):
    data/splits/semmed/{train,val,test}_{boundary,replacement}.csv     (same for every S)
    data/splits/pubmed_splitS/{train,dev,test}_{boundary,replacement}.csv

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.data import splits
from ccbert.data.sources import ensure_release


def fixed(parts: dict, df: pd.DataFrame, released: pd.DataFrame, name: str) -> dict:
    """The released split (rows of ``df`` in the released order); it must equal the algorithm's ``parts``."""
    if released.empty:
        return parts
    by_id = df.set_index("id", drop=False)
    out = {}
    for part, rows in released.groupby("part", sort=False):
        out[part] = by_id.loc[rows["id"].astype(str).to_numpy()].reset_index(drop=True)
    if set(out) != set(parts):
        raise ValueError(f"{name}: released parts {sorted(out)} differ from {sorted(parts)}")
    for part in parts:
        if out[part]["id"].tolist() != parts[part]["id"].astype(str).tolist():
            raise AssertionError(f"{name} {part}: the algorithm does not reproduce the released split")
    print(f"{name}: identical to the released split")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus_dir", type=Path, default=Path("data/corpus"))
    p.add_argument("--out_dir", type=Path, default=Path("data/splits"))
    p.add_argument("--split_seeds", type=int, nargs="+", default=[22])
    p.add_argument("--release_dir", type=Path, default=Path("data/release"))
    p.add_argument("--hf_revision", default="main")
    p.add_argument("--no_release", action="store_true", help="Do not use or check the released splits")
    args = p.parse_args()
    if args.no_release:
        rel = pd.DataFrame(columns=["dataset", "split_seed", "part", "id"])
    else:
        ensure_release(args.release_dir, ["splits.csv"], args.hf_revision)
        rel = pd.read_csv(args.release_dir / "splits.csv", dtype={"id": str})

    pubmed = splits.pubmed_boundary(pd.read_csv(args.corpus_dir / "pubmed.csv",
                                                dtype={"cell_a_id": str, "cell_b_id": str}))
    semmed = splits.semmed_boundary(pd.read_csv(args.corpus_dir / "semmed.csv"))
    for df, n in ((pubmed, 400), (semmed, 750)):
        if df["label"].value_counts().to_dict() != {0: n, 1: n}:
            raise ValueError(f"Unexpected label counts: {df['label'].value_counts().to_dict()}")

    sem_parts, removed = splits.split_semmed(semmed, pubmed)
    sem_parts = fixed(sem_parts, semmed, rel[rel["dataset"] == "semmed"], "SemMed")
    for name, df in sem_parts.items():
        splits.write_both_formats(df, args.out_dir / "semmed", name)
    print(f"SemMed: " + ", ".join(f"{k} {len(v)}" for k, v in sem_parts.items())
          + f" ({len(removed)} train/val rows removed: same sentence as a PubMed row)")

    for seed in args.split_seeds:
        parts = splits.split_pubmed(pubmed, seed)
        parts = fixed(parts, pubmed, rel[(rel["dataset"] == "pubmed") & (rel["split_seed"] == seed)],
                      f"PubMed split {seed}")
        for name, df in parts.items():
            splits.write_both_formats(df, args.out_dir / f"pubmed_split{seed}", name)
        print(f"PubMed split {seed}: " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()))


if __name__ == "__main__":
    main()
