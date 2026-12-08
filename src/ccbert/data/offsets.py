"""Offset-only release of the corpus and its reconstruction.

Sentence text cannot be redistributed, so the released files store where each sentence comes from:

PubMed rows (``pubmed_offsets.csv``)
    ``pmid``, ``sentence_start``/``sentence_end`` (character offsets into the abstract text, see
    :func:`abstract_text`) and ``cell0_spans``/``cell1_spans`` (``start:end`` pairs relative to the sentence,
    ``;``-separated when a cell type is mentioned more than once). The annotated sentence replaces each span
    with ``[CELL0]``/``[CELL1]``.

SemMed rows (``semmed_offsets.csv``)
    ``sentence_id`` (SemMedDB SENTENCE_ID) and ``insertions``: the markup the annotators inserted into the
    SemMedDB sentence (``<E0>``, ``</E0>``, ``<E1>``, ``</E1>``, ``【``, ``】``, ``「``, ``」``) as a JSON list of
    ``[position, text]`` in source-sentence coordinates.

Every row also has ``sha256`` (first 16 hex digits of the SHA-256 of the annotated sentence) so that the
reconstruction can be checked row by row.

@Author: Mei Yoshikawa
"""

import hashlib
import json
import re

import pandas as pd

# Unicode spaces in PubMed records (no-break space, thin space, ...) are written as a plain space, as in the
# annotated sentences. The replacement is one character for one, so offsets are unchanged.
_UNICODE_SPACES = re.compile("[\u00a0\u2000-\u200a\u202f\u205f\u3000]")

PUBMED_COLUMNS = ["pmid", "sent_id", "cell_a_id", "cell_b_id", "cell_a", "cell_b", "sentence", "label", "vitro",
                  "relationship"]
POOL_COLUMNS = ["pmid", "sent_id", "cell_a_id", "cell_b_id", "sentence_start", "sentence_end", "cell0_spans",
                "cell1_spans", "sha256"]
# Columns of the reconstructed cell-pair pool (the input of the CCC step)
POOL_TEXT_COLUMNS = ["pmid", "sent_id", "ID_A", "ID_B", "Selected_Term_A", "Selected_Term_B",
                     "replaced_sentence"]
SEMMED_COLUMNS = ["pred_id", "sentence_id", "pmid", "subject", "object", "predicate", "sentence", "label", "vitro",
                  "relationship"]


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def abstract_text(sections: list[dict], labels: bool = True) -> str:
    """Abstract text the PubMed offsets refer to.

    ``sections`` are the ``<AbstractText>`` elements of the PubMed record in order, as
    ``{"label": <Label attribute or None>, "text": <text content>}``. The sections are joined by one space.

    ``labels=True`` (benchmark, ``pubmed_offsets.csv``): each section is written as ``"LABEL: text"`` (or ``"text"``
    without a label). ``labels=False`` (cell-pair pool, ``cell_pair_pool.csv``): the section texts only, which is the
    abstract of the PubMed 2025 baseline database the pool was extracted from.
    """
    parts = [f"{s['label']}: {s['text']}" if labels and s.get("label") else s["text"] for s in sections if s["text"]]
    return _UNICODE_SPACES.sub(" ", " ".join(parts))


def _parse_spans(value):
    return [tuple(int(x) for x in p.split(":")) for p in str(value).split(";") if p]


def reconstruct_pubmed(offsets: pd.DataFrame, abstracts: dict[int, str]) -> pd.DataFrame:
    """Annotated PubMed rows (:data:`PUBMED_COLUMNS`) from ``pubmed_offsets.csv`` and ``{pmid: abstract_text}``."""
    sentences = []
    for r in offsets.itertuples(index=False):
        sent = abstracts[int(r.pmid)][r.sentence_start:r.sentence_end]
        spans = [(s, e, "[CELL0]") for s, e in _parse_spans(r.cell0_spans)]
        spans += [(s, e, "[CELL1]") for s, e in _parse_spans(r.cell1_spans)]
        for s, e, tok in sorted(spans, reverse=True):
            sent = sent[:s] + tok + sent[e:]
        sentences.append(sent)
    out = offsets.assign(sentence=sentences)
    return out[PUBMED_COLUMNS + ["sha256"]]


def reconstruct_semmed(offsets: pd.DataFrame, source: dict[int, str]) -> pd.DataFrame:
    """Annotated SemMed rows (:data:`SEMMED_COLUMNS`) from ``semmed_offsets.csv`` and ``{SENTENCE_ID: sentence}``."""
    sentences = []
    for r in offsets.itertuples(index=False):
        sent = source[int(r.sentence_id)]
        for pos, piece in sorted(json.loads(r.insertions), key=lambda x: x[0], reverse=True):
            sent = sent[:pos] + piece + sent[pos:]
        sentences.append(sent)
    out = offsets.assign(sentence=sentences)
    return out[SEMMED_COLUMNS + ["sha256"]]


def reconstruct_pool(offsets: pd.DataFrame, abstracts: dict[int, str]) -> pd.DataFrame:
    """Cell-pair pool rows (:data:`POOL_TEXT_COLUMNS` + ``boundary_sentence`` + ``sha256``) from
    ``cell_pair_pool.csv`` and ``{pmid: abstract_text(sections, labels=False)}``.

    ``replaced_sentence`` has every mention replaced by ``[CELL0]``/``[CELL1]`` (the input of the CCC step).
    ``boundary_sentence`` is the same sentence in the boundary format (``<E0>``mention``</E0>``, a plural suffix
    outside the tag), the input of the continued pretraining. ``Selected_Term_A/B`` are the mention texts of the
    first ``[CELL0]``/``[CELL1]`` span; they are only used to label ``cell_type_map.csv``.
    """
    sentences, boundaries, term_a, term_b = [], [], [], []
    for r in offsets.itertuples(index=False):
        sent = abstracts[int(r.pmid)][r.sentence_start:r.sentence_end]
        s0, s1 = _parse_spans(r.cell0_spans), _parse_spans(r.cell1_spans)
        term_a.append(sent[s0[0][0]:s0[0][1]])
        term_b.append(sent[s1[0][0]:s1[0][1]])
        spans = [(s, e, "0") for s, e in s0] + [(s, e, "1") for s, e in s1]
        replaced, boundary = sent, sent
        for s, e, n in sorted(spans, reverse=True):
            replaced = replaced[:s] + f"[CELL{n}]" + replaced[e:]
            boundary = boundary[:s] + f"<E{n}>" + boundary[s:e] + f"</E{n}>" + boundary[e:]
        sentences.append(replaced)
        boundaries.append(boundary)
    out = pd.DataFrame({"pmid": offsets["pmid"].to_numpy(), "sent_id": offsets["sent_id"].to_numpy(),
                        "ID_A": offsets["cell_a_id"].to_numpy(), "ID_B": offsets["cell_b_id"].to_numpy(),
                        "Selected_Term_A": term_a, "Selected_Term_B": term_b, "replaced_sentence": sentences,
                        "boundary_sentence": boundaries, "sha256": offsets["sha256"].to_numpy()})
    return out


def check_hashes(df: pd.DataFrame, name: str, column: str = "sentence") -> pd.DataFrame:
    """Rows whose reconstructed sentence does not match the released hash (empty if all match)."""
    bad = df[df[column].map(sha16) != df["sha256"]]
    print(f"[{name}] {len(df) - len(bad)}/{len(df)} sentences match the released hashes")
    return bad
