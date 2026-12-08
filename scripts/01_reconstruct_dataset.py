"""Rebuild the sentence text from the offset-only release (Hugging Face: DevWithKaiju/cell-cell-communication).

    # benchmark corpus (PubMed 800 + SemMed 1,500)
    uv run python scripts/01_reconstruct_dataset.py \
        --semmed_sentence_csv data/semmedVER43_2024_R_SENTENCE.csv.gz

    # cell-pair pool for the CCC comparison (scripts 09-14) and the CPT corpus: ~940,000 PubMed abstracts
    uv run python scripts/01_reconstruct_dataset.py --ccc

    # either step from downloaded PubMed baseline files instead of E-utilities
    uv run python scripts/01_reconstruct_dataset.py --ccc --pubmed_baseline_dir /path/to/pubmed25_baseline

The release files are downloaded into data/release/ if they are not there yet (a local copy takes precedence).
PubMed text is fetched with NCBI E-utilities (set NCBI_API_KEY: 10 instead of 3 requests per second), or read from
downloaded PubMed baseline files (pubmed*n*.xml.gz) with --pubmed_baseline_dir. The release was built from the
PubMed 2025 baseline: E-utilities returns the current version of each record, so records revised since then fail
the hash check, while the 2025 baseline files reproduce every abstract. SemMed sentences are read from your copy of
the SemMedDB SENTENCE table (requires a UMLS license).
Every sentence is checked against the released SHA-256; rows that do not match are listed and the script stops.

Benchmark
    Inputs:  data/release/{pubmed,semmed}_offsets.csv
    Outputs: data/corpus/pubmed.csv (800 rows), data/corpus/semmed.csv (1,500 rows)

CCC (--ccc)
    Every abstract of the pool is fetched (the CCC datasets are selected by words in the title + abstract, see
    ccbert.ccc.literature). With NCBI_API_KEY this takes a few hours; the download is cached in
    data/cache/pubmed_pool_records.jsonl and resumes after an interruption.
    The pool offsets refer to the abstract sections joined by one space without the section labels (the abstract of
    the PubMed 2025 baseline the pool was extracted from); records revised since then fail the hash check.
    Inputs:  data/release/cell_pair_pool.csv
    Outputs: data/cell_pairs/cell_pairs.csv   pmid, sent_id, ID_A, ID_B, Selected_Term_A, Selected_Term_B,
                                              replaced_sentence ([CELL0] = ID_A, [CELL1] = ID_B)
             data/cell_pairs/abstracts.csv.gz pmid, title, abstract (every pool abstract returned by E-utilities)
             data/cpt/cpt_corpus.csv          id, pmid, sentence (the same rows in the boundary format, <E0> = ID_A;
                                              the input of scripts/03_run_cpt.py)
    --allow_mismatch writes the outputs without the rows that fail the hash check (listed in
    data/cell_pairs/mismatched_rows.csv) instead of stopping.

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.data import offsets
from ccbert.data.sources import ensure_release, fetch_pubmed_records, read_pubmed_baseline, read_semmed_sentences


def benchmark(args):
    ensure_release(args.release_dir, ["pubmed_offsets.csv", "semmed_offsets.csv"], args.hf_revision)
    pub_off = pd.read_csv(args.release_dir / "pubmed_offsets.csv")
    sem_off = pd.read_csv(args.release_dir / "semmed_offsets.csv")

    if args.pubmed_baseline_dir:
        records = read_pubmed_baseline(args.pubmed_baseline_dir, pub_off["pmid"], args.n_workers)
    else:
        records = fetch_pubmed_records(pub_off["pmid"], args.abstract_cache)
    missing = set(pub_off["pmid"].astype(int)) - set(records)
    if missing:
        raise RuntimeError(f"{len(missing)} PMIDs have no PubMed record: {sorted(missing)[:10]}")
    sections = {p: r["sections"] for p, r in records.items()}
    abstracts = {pmid: offsets.abstract_text(s) for pmid, s in sections.items()}
    pubmed = offsets.reconstruct_pubmed(pub_off, abstracts)

    source = read_semmed_sentences(args.semmed_sentence_csv, sem_off["sentence_id"], args.semmed_id_col,
                                   args.semmed_text_col)
    semmed = offsets.reconstruct_semmed(sem_off, source)

    bad = pd.concat([offsets.check_hashes(pubmed, "PubMed").assign(source="pubmed"),
                     offsets.check_hashes(semmed, "SemMed").assign(source="semmed")])
    if len(bad):
        args.out_dir.mkdir(parents=True, exist_ok=True)
        bad.to_csv(args.out_dir / "mismatched_rows.csv", index=False)
        raise SystemExit(f"{len(bad)} sentences differ from the release (see {args.out_dir / 'mismatched_rows.csv'}). "
                         "A PubMed record may have been revised, or the SemMedDB version/columns differ.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pubmed.drop(columns="sha256").to_csv(args.out_dir / "pubmed.csv", index=False)
    semmed.drop(columns="sha256").to_csv(args.out_dir / "semmed.csv", index=False)
    print(f"Wrote {args.out_dir / 'pubmed.csv'} ({len(pubmed)} rows) and {args.out_dir / 'semmed.csv'} ({len(semmed)} rows)")


def ccc(args):
    ensure_release(args.release_dir, ["cell_pair_pool.csv"], args.hf_revision)
    off = pd.read_csv(args.release_dir / "cell_pair_pool.csv", dtype={"cell0_spans": str, "cell1_spans": str})
    if list(off.columns) != offsets.POOL_COLUMNS:
        raise ValueError(f"Unexpected columns in cell_pair_pool.csv: {list(off.columns)}")
    pmids = sorted(off["pmid"].astype(int).unique())
    if args.limit_pmids:   # quick test on the first N abstracts
        pmids = pmids[:args.limit_pmids]
        off = off[off["pmid"].isin(set(pmids))].reset_index(drop=True)
    print(f"Pool: {len(off)} cell pairs in {len(pmids)} abstracts")
    if args.pubmed_baseline_dir:
        records = read_pubmed_baseline(args.pubmed_baseline_dir, pmids, args.n_workers)
    else:
        records = fetch_pubmed_records(pmids, args.pool_cache)
    missing = set(pmids) - set(records)
    abstracts = {p: offsets.abstract_text(r["sections"], labels=False) for p, r in records.items()}

    has_text = off["pmid"].isin(set(records))
    rebuilt = offsets.reconstruct_pool(off[has_text].reset_index(drop=True), abstracts)
    bad = offsets.check_hashes(rebuilt, "cell-pair pool", column="replaced_sentence")
    lost = off[~has_text]
    print(f"[cell-pair pool] {len(lost)} rows of {len(missing)} abstracts without a PubMed record")
    args.ccc_out_dir.mkdir(parents=True, exist_ok=True)
    if len(bad) or len(lost):
        report = pd.concat([bad.assign(reason="hash"),
                            lost.rename(columns={"cell_a_id": "ID_A", "cell_b_id": "ID_B"})
                            [["pmid", "sent_id", "ID_A", "ID_B", "sha256"]].assign(reason="record not returned")])
        report.to_csv(args.ccc_out_dir / "mismatched_rows.csv", index=False)
        msg = (f"{len(bad)} sentences differ from the release and {len(lost)} rows have no record "
               f"(see {args.ccc_out_dir / 'mismatched_rows.csv'}); PubMed records may have been revised or deleted.")
        if not args.allow_mismatch:
            raise SystemExit(msg + " Re-run with --allow_mismatch to continue without these rows.")
        print("[warning] " + msg + " These rows are left out.")
        rebuilt = rebuilt.drop(index=bad.index)

    rebuilt[offsets.POOL_TEXT_COLUMNS].to_csv(args.ccc_out_dir / "cell_pairs.csv", index=False)
    args.cpt_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": range(len(rebuilt)), "pmid": rebuilt["pmid"].to_numpy(),
                  "sentence": rebuilt["boundary_sentence"].to_numpy()}).to_csv(args.cpt_out, index=False)
    pd.DataFrame({"pmid": sorted(records),
                  "title": [records[p]["title"] for p in sorted(records)],
                  "abstract": [abstracts[p] for p in sorted(records)]}).to_csv(
        args.ccc_out_dir / "abstracts.csv.gz", index=False)
    print(f"Wrote {args.ccc_out_dir / 'cell_pairs.csv'} and {args.cpt_out} ({len(rebuilt)} rows) and "
          f"{args.ccc_out_dir / 'abstracts.csv.gz'} ({len(records)} abstracts)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release_dir", type=Path, default=Path("data/release"))
    p.add_argument("--hf_revision", default="main", help="Revision of the Hugging Face dataset to download")
    p.add_argument("--ccc", action="store_true", help="Rebuild the cell-pair pool for the CCC comparison")
    p.add_argument("--semmed_sentence_csv", type=Path, help="SemMedDB SENTENCE dump (semmedVER43_*_SENTENCE.csv[.gz]; benchmark only)")
    p.add_argument("--semmed_id_col", type=int, default=0, help="Column of SENTENCE_ID (0-based)")
    p.add_argument("--semmed_text_col", type=int, default=5, help="Column of SENTENCE (0-based)")
    p.add_argument("--abstract_cache", type=Path, default=Path("data/cache/pubmed_abstracts.jsonl"))
    p.add_argument("--pubmed_baseline_dir", type=Path,
                   help="Read PubMed from downloaded baseline files (pubmed*n*.xml.gz) instead of E-utilities")
    p.add_argument("--n_workers", type=int, default=4, help="--pubmed_baseline_dir: processes reading the files")
    p.add_argument("--out_dir", type=Path, default=Path("data/corpus"))
    p.add_argument("--pool_cache", type=Path, default=Path("data/cache/pubmed_pool_records.jsonl"))
    p.add_argument("--ccc_out_dir", type=Path, default=Path("data/cell_pairs"))
    p.add_argument("--cpt_out", type=Path, default=Path("data/cpt/cpt_corpus.csv"),
                   help="--ccc: the continued-pretraining corpus (the pool in the boundary format)")
    p.add_argument("--allow_mismatch", action="store_true", help="--ccc: leave out rows that fail the hash check")
    p.add_argument("--limit_pmids", type=int, default=0, help="--ccc: only the first N abstracts (for a quick test)")
    args = p.parse_args()
    if args.ccc:
        ccc(args)
    else:
        if args.semmed_sentence_csv is None:
            p.error("--semmed_sentence_csv is required (or use --ccc)")
        if args.allow_mismatch or args.limit_pmids:
            p.error("--allow_mismatch and --limit_pmids only apply to --ccc")
        benchmark(args)


if __name__ == "__main__":
    main()
