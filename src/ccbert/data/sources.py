"""Sources of the sentence text: PubMed abstracts (E-utilities or baseline XML files) and SemMedDB sentences.

@Author: Mei Yoshikawa
"""

import csv
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from lxml import etree

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
HF_DATASET = "DevWithKaiju/cell-cell-communication"
# local file name in data/release/ -> path in the Hugging Face dataset
RELEASE_FILES = {"pubmed_offsets.csv": "pubmed/offsets.csv", "semmed_offsets.csv": "semmed/offsets.csv",
                 "splits.csv": "splits.csv", "cell_pair_pool.csv": "pool/cell_pair_pool.csv"}


def ensure_release(release_dir: Path, names, revision: str = "main") -> None:
    """Download the release files ``names`` (keys of :data:`RELEASE_FILES`) from the Hugging Face dataset into
    ``release_dir`` unless they are already there (a local copy always takes precedence)."""
    import shutil

    from huggingface_hub import hf_hub_download

    release_dir = Path(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        dst = release_dir / name
        if dst.exists():
            continue
        src = hf_hub_download(HF_DATASET, RELEASE_FILES[name], repo_type="dataset", revision=revision)
        shutil.copyfile(src, dst)
        print(f"[release] {HF_DATASET}:{RELEASE_FILES[name]} -> {dst}", file=sys.stderr)


def _parse_article(art) -> tuple[int, str, list[dict]]:
    """(pmid, title, sections) of one ``<PubmedArticle>`` element (E-utilities and baseline files share the format)."""
    pmid = int(art.findtext(".//MedlineCitation/PMID"))
    title_el = art.find(".//Article/ArticleTitle")
    title = "".join(title_el.itertext()).strip() if title_el is not None else ""
    sections = []
    for el in art.findall(".//Abstract/AbstractText"):
        text = "".join(el.itertext()).strip()
        if text:
            sections.append({"label": el.get("Label"), "text": text})
    return pmid, title, sections


def _read_baseline_file(args) -> tuple[dict, set]:
    path, wanted = args
    found, deleted = {}, set()
    with gzip.open(path, "rb") as fh:
        for _, el in etree.iterparse(fh, events=("end",), tag=("PubmedArticle", "DeleteCitation")):
            if el.tag == "DeleteCitation":
                deleted |= {int(x.text) for x in el.iter("PMID")} & wanted
            else:
                pmid = int(el.findtext(".//MedlineCitation/PMID"))
                if pmid in wanted:
                    _, title, sections = _parse_article(el)
                    found[pmid] = {"title": title, "sections": sections}
                    deleted.discard(pmid)
            el.clear()
            while el.getprevious() is not None:
                del el.getparent()[0]
    return found, deleted


_WANTED = None


def _init_baseline_worker(wanted):
    global _WANTED
    _WANTED = wanted


def _read_baseline_file_worker(path):
    return _read_baseline_file((path, _WANTED))


def read_pubmed_baseline(baseline_dir: Path, pmids, n_workers: int = 4) -> dict:
    """``{pmid: {"title": ..., "sections": [...]}}`` from downloaded PubMed baseline files (``pubmed*n*.xml.gz``).

    The paper used the PubMed 2025 baseline (``pubmed25n0001.xml.gz`` ... ``pubmed25n1274.xml.gz``); with these files
    every abstract is the version the release was built from. Files are read in name order and a later file
    overrides an earlier one (update files can be added after the baseline files); ``<DeleteCitation>`` removes a
    record. PMIDs not found are absent from the result.
    """
    from multiprocessing import Pool

    files = sorted(str(p) for p in Path(baseline_dir).glob("pubmed*n*.xml.gz"))
    if not files:
        raise FileNotFoundError(f"No pubmed*n*.xml.gz files in {baseline_dir}")
    wanted = {int(p) for p in pmids}
    records = {}
    with Pool(n_workers, initializer=_init_baseline_worker, initargs=(wanted,)) as pool:
        for i, (found, deleted) in enumerate(pool.imap(_read_baseline_file_worker, files)):
            records.update(found)
            for pmid in deleted:
                records.pop(pmid, None)
            if (i + 1) % 50 == 0 or i + 1 == len(files):
                print(f"[PubMed baseline] {i + 1}/{len(files)} files, {len(records)}/{len(wanted)} records",
                      file=sys.stderr, flush=True)
    return records


def fetch_pubmed_records(pmids, cache_path: Path, batch_size: int = 200, api_key: str | None = None,
                         max_retries: int = 8) -> dict:
    """``{pmid: {"title": ..., "sections": [{"label": ..., "text": ...}, ...]}}`` for many records.

    Used for the benchmark (800 sentences) and the cell-pair pool (~940,000 abstracts): records are fetched with
    E-utilities (efetch, XML) and appended to a JSON-lines cache (``cache_path``), so an interrupted run resumes where it stopped. PMIDs that E-utilities does not
    return (deleted or withdrawn records) are written as ``{"pmid": ..., "missing": true}`` and returned as absent.
    Requests that fail (HTTP errors, timeouts) are retried with exponential back-off.
    """
    cache_path = Path(cache_path)
    records, done = {}, set()
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                done.add(int(rec["pmid"]))
                if not rec.get("missing"):
                    records[int(rec["pmid"])] = {"title": rec["title"], "sections": rec["sections"]}
    wanted = {int(p) for p in pmids}
    todo = sorted(wanted - done)
    api_key = api_key or os.environ.get("NCBI_API_KEY")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(cache_path, "a", encoding="utf-8") as out:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            data = {"db": "pubmed", "id": ",".join(map(str, batch)), "retmode": "xml", "tool": "ccbert"}
            if api_key:
                data["api_key"] = api_key
            for attempt in range(max_retries):
                try:
                    r = requests.post(EFETCH_URL, data=data, timeout=180)
                    r.raise_for_status()
                    root = etree.fromstring(r.content)
                    break
                except (requests.RequestException, etree.XMLSyntaxError) as e:
                    if attempt == max_retries - 1:
                        raise
                    wait = 2 ** attempt
                    print(f"[PubMed] retry in {wait}s after {type(e).__name__}: {e}", file=sys.stderr)
                    time.sleep(wait)
            got = set()
            for art in root.iter("PubmedArticle"):
                pmid, title, sections = _parse_article(art)
                rec = {"pmid": pmid, "title": title, "sections": sections}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records[pmid] = {"title": title, "sections": sections}
                got.add(pmid)
            for pmid in sorted(set(batch) - got):
                out.write(json.dumps({"pmid": pmid, "missing": True}) + "\n")
            out.flush()
            n = min(i + batch_size, len(todo))
            if (i // batch_size) % 50 == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[PubMed] fetched {n}/{len(todo)} records ({rate:.0f}/s)", file=sys.stderr, flush=True)
            time.sleep(0.11 if api_key else 0.34)
    return {p: records[p] for p in wanted if p in records}


# An unquoted \N field (MySQL NULL); every other field of the SemMedDB dumps is quoted
_SEMMED_NULL = re.compile(r"(?<![^,\n])\\N(?=,|\r?\n|$)")


def semmed_rows(path: Path, unescape_quotes: bool = True):
    """Rows of a SemMedDB CSV dump (plain or ``.gz``, no header); NULL fields are ``None``.

    The dumps are MySQL exports: every field is enclosed in double quotes, a double quote inside a field is written
    as ``\\"`` and NULL as an unquoted ``\\N``. ``unescape_quotes=False`` reads the file with Python's default CSV
    dialect instead, which leaves an escaped quote as a backslash followed by a quote that closes the field. They are
    UTF-8 except for some Latin-1 bytes, so the bytes are read losslessly here and :func:`semmed_text` decodes a
    field. The file is streamed, so it does not have to fit in memory.
    """
    csv.field_size_limit(sys.maxsize)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8", errors="surrogateescape") as fh:
        lines = (_SEMMED_NULL.sub("\0", line) if "\\N" in line else line for line in fh)
        dialect = dict(escapechar="\\", doublequote=False) if unescape_quotes else {}
        for row in csv.reader(lines, **dialect):
            yield [None if v == "\0" else v for v in row]


def semmed_text(value):
    """A field of :func:`semmed_rows` as text (``None`` stays ``None``), and whether it was decoded as Latin-1."""
    if value is None:
        return None, False
    try:
        value.encode("utf-8")
        return value, False
    except UnicodeEncodeError:
        return value.encode("utf-8", errors="surrogateescape").decode("latin-1"), True


def read_semmed_sentences(sentence_csv: Path, sentence_ids, id_col: int = 0, text_col: int = 5) -> dict[int, str]:
    """``{SENTENCE_ID: sentence}`` for the given IDs from the SemMedDB SENTENCE dump (``semmedVER43_*_SENTENCE.csv``,
    plain or ``.gz``).

    The annotated SemMed sentences were taken from the dump read with Python's default CSV dialect, so it is read
    the same way here (:func:`semmed_rows` with ``unescape_quotes=False``): in the 7 sentences with an escaped quote
    (``\\"word\\"``) the text reads ``\\word\\"`` and the rest of the sentence, as in the released hashes.

    The columns are SENTENCE_ID, PMID, TYPE, NUMBER, SENT_START_INDEX, SENTENCE, ...; change ``id_col``/``text_col``
    if your copy differs.
    """
    wanted = {int(s) for s in sentence_ids}
    found = {}
    for row in semmed_rows(sentence_csv, unescape_quotes=False):
        sid = int(row[id_col])
        if sid in wanted:
            found[sid] = semmed_text(row[text_col])[0]
            if len(found) == len(wanted):
                break
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"{len(missing)} SENTENCE_IDs not found in {sentence_csv}: {sorted(missing)[:10]}")
    return found
