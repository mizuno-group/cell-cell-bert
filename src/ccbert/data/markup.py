"""Entity markup.

Two input formats are used for the encoders:

- boundary (B): each mention is wrapped, ``<E0>T cells</E0> activate <E1>B cells</E1>``
- replacement (R): each mention is replaced by a token, ``[CELL0] activate [CELL1]``

The entity that appears first in the sentence is always entity 0.

@Author: Mei Yoshikawa
"""

import re

TAG_RE = re.compile(r"</?E[01]>")


def apply_boundary_tags(sentence: str) -> str:
    """``【T cell】s`` -> ``<E0>T cells</E0>`` (numbered by order of appearance; a plural suffix goes inside)."""
    counter = [0]

    def repl(m):
        n = counter[0]
        counter[0] += 1
        return f"<E{n}>{m.group(1)}{m.group(2)}</E{n}>"

    return re.sub(r"【(.*?)】((?:es|s)?)", repl, sentence)


def strip_bracket_annotations(sentence: str) -> str:
    """Remove the full-width brackets left by the annotators (【】 around mentions, 「」 around qualifiers)."""
    return re.sub(r"[【】「」]", "", sentence)


def normalize_boundary_tags(sentence: str) -> str:
    """Swap E0/E1 so that ``<E0>`` comes first."""
    m = re.search(r"<E[01]>", sentence)
    if not m or m.group() == "<E0>":
        return sentence
    tmp_open, tmp_close = "<TMP_SWAP_TAG>", "</TMP_SWAP_TAG>"
    sentence = sentence.replace("<E0>", tmp_open).replace("</E0>", tmp_close)
    sentence = sentence.replace("<E1>", "<E0>").replace("</E1>", "</E0>")
    return sentence.replace(tmp_open, "<E1>").replace(tmp_close, "</E1>")


def restore_boundary_from_replacement(sentence: str, term_a: str, term_b: str) -> str:
    """PubMed annotation format -> boundary format.

    ``[CELL0]`` is replaced by ``<E0>term_a</E0>`` (a following plural suffix ``s``/``es`` goes inside the tag,
    as for SemMed) and ``[CELL1]`` likewise with ``term_b``.
    """
    out = re.sub(r"\[CELL0\](?:(es|s)\b)?", lambda m: f"<E0>{term_a}{m.group(1) or ''}</E0>", sentence)
    out = re.sub(r"\[CELL1\](?:(es|s)\b)?", lambda m: f"<E1>{term_b}{m.group(1) or ''}</E1>", out)
    if "[CELL0]" in out or "[CELL1]" in out:
        raise ValueError(f"[CELLn] left after restoring boundary tags: {sentence}")
    return normalize_boundary_tags(out)


def to_replacement(sentence: str) -> str:
    """Boundary format -> replacement format (a plural suffix after the token is dropped)."""
    t = re.sub(r"<E0>.*?</E0>", "[CELL0]", str(sentence))
    t = re.sub(r"<E1>.*?</E1>", "[CELL1]", t)
    t = re.sub(r"\[CELL([01])\]s\b", r"[CELL\1]", t)
    t = re.sub(r"\[CELL([01])\]es\b", r"[CELL\1]", t)
    m = re.search(r"\[CELL[01]\]", t)
    if m and m.group() == "[CELL1]":
        tmp = "[TMP_CELL_TOKEN]"
        t = t.replace("[CELL0]", tmp).replace("[CELL1]", "[CELL0]").replace(tmp, "[CELL1]")
    return t

