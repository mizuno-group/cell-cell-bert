"""Encoder (R-ENT + CPT) trained on PubMed {50,100,200,450} x SemMed {0,200,400,800,1200} and SemMed only.

    uv run python scripts/18_analyze_datasize.py [--allow_partial]

Outputs: outputs/analysis/datasize/ (SemMed test: datasize/semmed/). Details: ``ccbert.analysis.datasize``.

@Author: Mei Yoshikawa
"""

from ccbert.analysis.datasize import main

if __name__ == "__main__":
    main()
