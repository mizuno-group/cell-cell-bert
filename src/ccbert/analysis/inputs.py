"""Where the analyses read their inputs: the splits (scripts 01-02) and the run outputs of scripts 04-07.

All paths are relative to the repository root (run the analysis scripts from there).

    data/corpus/pubmed.csv                       the 800 PubMed rows in corpus order (defines "PubMed 800")
    data/splits/pubmed_split{S}/{train,dev,test}_{replacement,boundary}.csv
    data/splits/semmed/{train,val,test}_{replacement,boundary}.csv
    outputs/encoder/split{S}/{run}/{R,B}-{CLS,ENT,HYB}-{base,cpt}/{seed}/   scripts/04_finetune_encoder.py
    outputs/llm_zeroshot/{model}[-thinking]/{pubmed,semmed}/results[_genseed{g}].csv   scripts/05_llm_zeroshot.py
    outputs/llm_lora/{model}/split22/{train_data}/seed{seed}/                scripts/06_llm_lora.py
    outputs/llm_api/{condition}/{pubmed,semmed}/results_rep{r}.csv           scripts/07_llm_api.py

Zero-shot LLMs and the API were run once on all 800 PubMed sentences; the test set of a split is cut out by id.

@Author: Mei Yoshikawa
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ccbert.llm.parse import parse_prediction

DATA_DIR = Path("data")
SPLITS_DIR = DATA_DIR / "splits"
CORPUS_DIR = DATA_DIR / "corpus"
OUTPUTS_DIR = Path("outputs")
ANALYSIS_DIR = OUTPUTS_DIR / "analysis"
ENCODER_DIR = OUTPUTS_DIR / "encoder"
ZEROSHOT_DIR = OUTPUTS_DIR / "llm_zeroshot"
LORA_DIR = OUTPUTS_DIR / "llm_lora"
API_DIR = OUTPUTS_DIR / "llm_api"
LORA_MODEL = "google_gemma-4-31B-it"
LORA_SPLIT = 22

SUFFIX = {"R": "replacement", "B": "boundary"}
TEST_SIZE = 300
N_PUBMED = 800
PRED_COLUMNS = ["id", "label", "logit_0", "logit_1", "pred"]


def read_ids(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    if not df["id"].is_unique:
        raise ValueError(f"Duplicated ids: {path}")
    return df


def test_set(test: str, strategy: str, split: int = 22) -> pd.DataFrame:
    """PubMed test (300) of a split or SemMed test (300) in the R (replacement) or B (boundary) format."""
    d = SPLITS_DIR / (f"pubmed_split{split}" if test == "pubmed" else "semmed")
    df = read_ids(d / f"test_{SUFFIX[strategy]}.csv")
    if len(df) != TEST_SIZE or set(df["label"].unique()) != {0, 1}:
        raise ValueError(f"Unexpected {test} test (split {split}, {strategy}): n={len(df)}")
    return df


def corpus_ids() -> pd.Series:
    """Ids of the 800 PubMed rows in corpus order (the order of the full PubMed set in the paper's analyses)."""
    c = pd.read_csv(CORPUS_DIR / "pubmed.csv", dtype={"cell_a_id": str, "cell_b_id": str})
    ids = c["pmid"].astype(str) + "-" + c["sent_id"].astype(str) + "-" + c["cell_a_id"] + "-" + c["cell_b_id"]
    if len(ids) != N_PUBMED or not ids.is_unique:
        raise ValueError(f"Unexpected corpus: n={len(ids)}")
    return ids


def full_pubmed(fmt: str = "replacement") -> pd.DataFrame:
    """All 800 PubMed rows (``id, sentence, label``) in corpus order, from the split-22 files."""
    d = SPLITS_DIR / f"pubmed_split{LORA_SPLIT}"
    df = pd.concat([read_ids(d / f"{n}_{fmt}.csv") for n in ("train", "dev", "test")], ignore_index=True)
    ids = corpus_ids()
    if not df["id"].is_unique or set(df["id"]) != set(ids):
        raise ValueError("The split-22 files do not cover exactly the 800 PubMed rows of the corpus")
    return df.set_index("id").loc[ids].reset_index()[["id", "sentence", "label"]]


def encoder_run_dir(split: int, run: str, model: str, seed: int) -> Path:
    """``model`` is ``{R,B}-{CLS,ENT,HYB}-{base,CPT}`` (the directory uses ``cpt`` in lower case)."""
    strategy, method, pretrain = model.split("-")
    return ENCODER_DIR / f"split{split}" / run / f"{strategy}-{method}-{pretrain.lower()}" / str(seed)


def read_pred(run_dir: Path, test: str, y: np.ndarray) -> np.ndarray:
    """Predictions of one encoder run on a test set (0/1, in test-file order).

    The label column must equal the test labels (row alignment) and ``pred`` must be the argmax of the logits.
    """
    path = Path(run_dir) / f"{test}_test_predictions.csv"
    df = pd.read_csv(path, dtype={"id": str})
    if list(df.columns) != PRED_COLUMNS or len(df) != len(y):
        raise ValueError(f"Unexpected predictions in {path}: {list(df.columns)}, n={len(df)}")
    if not np.array_equal(df["label"].to_numpy().astype(int), y):
        raise ValueError(f"Labels in {path} do not match the test set")
    pred = df["pred"].to_numpy().astype(int)
    if not np.array_equal(pred, df[["logit_0", "logit_1"]].to_numpy().argmax(axis=1)):
        raise ValueError(f"pred is not the argmax of the logits in {path}")
    return pred


def read_train_ids(run_dir: Path) -> pd.DataFrame:
    """``id, label, source`` of the training rows of an encoder run (source: PubMed ids are pmid-sent_id-CL-CL)."""
    ids = pd.read_csv(Path(run_dir) / "train_ids.csv", dtype={"id": str})
    if list(ids.columns) != ["id", "label"]:
        raise ValueError(f"Unexpected train_ids.csv in {run_dir}: {list(ids.columns)}")
    return ids.assign(source=np.where(ids["id"].str.contains("-CL:"), "pubmed", "semmed"))


def read_llm(path: Path) -> pd.DataFrame:
    # output is read as text (an empty answer would turn the whole column into floats)
    return pd.read_csv(path, dtype={"id": str, "output": str}, encoding="utf-8-sig")


def zeroshot_path(model: str, dataset: str, fname: str) -> Path:
    return ZEROSHOT_DIR / model / dataset / fname


def lora_path(train_data: str, seed: int, test: str) -> Path:
    return LORA_DIR / LORA_MODEL / f"split{LORA_SPLIT}" / train_data / f"seed{seed}" / test / "results.csv"


def lora_log(train_data: str, seed: int) -> Path:
    return LORA_DIR / LORA_MODEL / f"split{LORA_SPLIT}" / train_data / f"seed{seed}" / "training_log.csv"


def api_path(condition: str, dataset: str, rep: int) -> Path:
    return API_DIR / condition / dataset / f"results_rep{rep}.csv"


def parse_outputs(res: pd.DataFrame) -> np.ndarray:
    """0/1/-1 from the generated answers (the same parser as when the outputs were written)."""
    return res["output"].fillna("").apply(parse_prediction).to_numpy(copy=True)
