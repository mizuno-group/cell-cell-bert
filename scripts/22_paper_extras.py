"""Table 1, the QA4RE prompt (S1), LoRA learning curves (S9), the ANOVA table (S10), key comparisons (S11) and the numbers quoted in the text.

    uv run python scripts/22_paper_extras.py      # after scripts 15, 16 and 20

Outputs: outputs/analysis/paper/. Details: ``ccbert.analysis.paper_extras``.

@Author: Mei Yoshikawa
"""

import argparse

from ccbert.analysis.paper_extras import main

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
