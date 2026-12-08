"""Literature network of one CCC dataset from the LoRA predictions, compared with the LIANA reference network.

    uv run --project ccc python scripts/11_ccc_literature_network.py --dataset ccl4

A sentence is positive when at least 5 of the 10 LoRA models answer 1; a cell-type pair is in the literature
network when it has at least 1 (or 2) positive sentences. Needs scripts/08 (reference), 09 (cell pairs) and 10
(predictions). Cell-type pairs are undirected (the LoRA model does not predict a direction).

Outputs: outputs/ccc/{dataset}/literature/
    sentence_predictions.csv   cell pairs with votes and positive (without the sentence text)
    literature_pairs.csv       per reference pair in LIANA rank order: a, b, n_sig, rank, n_cooccur, n_positive,
                               cooccur, lora_min1, lora_min2 (input of scripts/14_ccc_scoring.py)
    recall_at_k_min{t}.csv, recall_curve_min{t}.png/.svg
    network_min{t}.png/.svg    literature network next to the top-k LIANA pairs (k = pairs with >= 1 positive sentence)
    summary.txt

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.ccc import network
from ccbert.ccc.scrna import DATASETS, N_PAIRS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--output_root", type=Path, default=Path("outputs/ccc"))
    args = p.parse_args()

    ds = args.dataset
    out = args.output_root / ds / "literature"
    ref = network.ranked_reference(pd.read_csv(args.output_root / ds / "scrna" / "reference_pairs.csv"))
    if len(ref) != N_PAIRS[ds]:
        raise ValueError(f"Expected {N_PAIRS[ds]} reference pairs, got {len(ref)}")
    pairs = pd.read_csv(out / "cell_pairs.csv")
    pairs["votes"] = network.load_votes(pairs, args.output_root / ds / "llm").to_numpy()
    pairs["positive"] = pairs["votes"] >= network.MIN_VOTES
    pairs.drop(columns=["replaced_sentence"]).to_csv(out / "sentence_predictions.csv", index=False)

    lp = network.literature_pairs(pairs, ref)
    lp.to_csv(out / "literature_pairs.csv", index=False)
    top_k = int(lp["lora_min1"].sum())   # same number of edges as the literature network (>= 1 sentence)
    curves = {}
    for t in network.MIN_POSITIVE_SENTENCES:
        curves[t] = network.recall_curve(lp, t, out)
        network.plot_network(lp, t, top_k, out)
    lines = network.summary(ds, pairs, lp, curves)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
