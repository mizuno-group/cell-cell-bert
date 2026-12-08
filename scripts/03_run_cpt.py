"""Continued pretraining (MLM) of PubMedBERT on the CPT corpus.

    uv run python scripts/03_run_cpt.py --variant R          # or B, notag

Input: data/cpt/cpt_corpus.csv (id, pmid, sentence): the cell-pair pool in the boundary format (<E0>...</E0>,
<E1>...</E1>), written by ``scripts/01_reconstruct_dataset.py --ccc`` from the Hugging Face release.
Output: outputs/cpt/{variant}/ (best checkpoint by eval loss, tokenizer, log_history.csv).
Settings of the paper: lr 2e-5, batch 128 x 4 accumulation, weight decay 1e-4, warmup 10%, at most 2 epochs,
max length 128, 15% masking, 5% of the sentences for evaluation, early stopping (patience 5), seed 42.

The R and B checkpoints of the paper are released (mizuno-group/ccbert-{R,B}-pretrained), so this step is
only needed to reproduce them or for the tag ablation (--variant notag), whose checkpoint is not released.
Fine-tune on a checkpoint of this script with scripts/04_finetune_encoder.py --pretrain cpt --cpt_checkpoint
outputs/cpt/{variant}.

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

from ccbert.encoder.cpt import VARIANTS, run_cpt

CPT_DATA_DIR = Path("data/cpt")
OUTPUT_DIR = Path("outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--corpus", type=Path, default=CPT_DATA_DIR / "cpt_corpus.csv")
    parser.add_argument("--output_dir", type=Path, default=None, help="Default: outputs/cpt/{variant}")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N sentences (smoke test)")
    parser.add_argument("--max_epochs", type=int, default=2)
    args = parser.parse_args()
    run_cpt(args.corpus, args.variant, args.output_dir or OUTPUT_DIR / "cpt" / args.variant, seed=args.seed,
            max_epochs=args.max_epochs, limit=args.limit)


if __name__ == "__main__":
    main()
