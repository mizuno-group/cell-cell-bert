"""Dataset statistics (Table 1 inputs, relation types, sentence length, frequent cells) and the dataset figure.

    uv run python scripts/20_dataset_stats.py

Outputs: outputs/analysis/dataset_stats/. Details: ``ccbert.analysis.dataset_stats`` and
``ccbert.analysis.dataset_figure``.

@Author: Mei Yoshikawa
"""

import argparse

from ccbert.analysis import dataset_figure, dataset_stats

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    dataset_stats.main()
    dataset_figure.main()
