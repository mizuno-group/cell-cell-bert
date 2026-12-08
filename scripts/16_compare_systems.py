"""Comparison of all systems (encoders, LoRA, open LLMs, API) on PubMed test and SemMed test.

    uv run python scripts/16_compare_systems.py [--no_lora_figures]

Outputs: outputs/analysis/systems/ (SemMed test: systems/semmed/). Details: ``ccbert.analysis.systems``.

@Author: Mei Yoshikawa
"""

from ccbert.analysis.systems import main

if __name__ == "__main__":
    main()
