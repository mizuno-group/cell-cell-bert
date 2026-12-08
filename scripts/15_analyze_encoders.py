"""Encoder results on PubMed test (split 22): metrics, ANOVA, training-data comparison, tables and figures.

    uv run python scripts/15_analyze_encoders.py

Outputs: outputs/analysis/encoders/. Details: ``ccbert.analysis.encoders``.

@Author: Mei Yoshikawa
"""

from ccbert.analysis.encoders import main

if __name__ == "__main__":
    main()
