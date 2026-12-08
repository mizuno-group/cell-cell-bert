"""Difficulty of SemMed negatives compared with PubMed sentences grouped by what SemRep found.

    uv run python scripts/19_semmed_negatives.py extract   # once (SemMedDB tables, see --semmed_dir)
    uv run python scripts/19_semmed_negatives.py analyze

Outputs: outputs/analysis/semmed_negatives/. Details: ``ccbert.analysis.semmed_negatives``.

@Author: Mei Yoshikawa
"""

from ccbert.analysis.semmed_negatives import main

if __name__ == "__main__":
    main()
