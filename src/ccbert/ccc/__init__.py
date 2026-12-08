"""Cell-cell communication (CCC) comparison: literature networks from the LoRA model vs. CCC inferred from scRNA-seq.

Runs in its own environment (``uv sync --project ccc``); see README "Cell-cell communication".

@Author: Mei Yoshikawa
"""

from ccbert import SEEDS

# Training seeds of the LoRA models (scripts/06_llm_lora.py, PubMed + SemMed) whose votes form the literature network
LORA_SEEDS = SEEDS
