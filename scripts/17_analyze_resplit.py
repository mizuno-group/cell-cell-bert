"""The system comparison on three PubMed splits (22, 24, 42) and pooled over them (no LoRA).

    uv run python scripts/17_analyze_resplit.py [--splits 22 24 42]

Outputs: outputs/analysis/resplit/. Details: ``ccbert.analysis.resplit``.

@Author: Mei Yoshikawa
"""

from ccbert.analysis.resplit import main

if __name__ == "__main__":
    main()
