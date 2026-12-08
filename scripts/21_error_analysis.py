"""Error analysis on PubMed test: the best system of each kind.

    uv run python scripts/21_error_analysis.py

Outputs: outputs/analysis/errors/. Details: ``ccbert.analysis.errors``.

@Author: Mei Yoshikawa
"""

import argparse

from ccbert.analysis.errors import main

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
