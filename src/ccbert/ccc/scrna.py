"""scRNA-seq of the three CCC datasets: download, cell-type annotation and the LIANA reference network.

Datasets (all mouse):
    ccl4   CCl4-injured liver, 8 doses (Filliol et al. 2022, GSE212039; RS045, RS046). QC, clustering and the cell-type
           annotation of the Leiden clusters (clusters 2 and 3 are split by subclustering). Doublets are then removed:
           scrublet per sample on the QC-passed raw counts; the top-N cells by doublet score are removed, with
           N = n_cells x the expected 10x Chromium multiplet rate (0.8% per 1,000 recovered cells). Annotation is done on all cells
           (as the clustering), and doublets are removed afterwards.
    liver  normal liver, steady state (Liver Cell Atlas, Guilliams et al. 2022, GSE192742). Author annotation; nuclei
           are excluded and every cell type is downsampled to 5,000 cells.
    brain  normal brain, 3 months (Tabula Muris Senis, FACS / Smart-seq2). Official ``cell_ontology_class``;
           every cell type is downsampled to 5,000 cells.

Counts are normalized to 1e4 per cell and log1p-transformed. The reference network is LIANA's rank_aggregate with
the ``mouseconsensus`` resource: a ligand-receptor interaction is significant when ``magnitude_rank <= 0.05``, and an
undirected cell-type pair is scored by the number of significant interactions in both directions (pairs of the
same cell type are dropped).

@Author: Mei Yoshikawa
"""

import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ("ccl4", "liver", "brain")
N_TYPES = {"ccl4": 12, "liver": 14, "brain": 11}
N_PAIRS = {ds: n * (n - 1) // 2 for ds, n in N_TYPES.items()}
SEED = 22
MIN_CELLS = 20
EXPR_PROP = 0.1
N_PERMS = 1000
PAIR_RANK_THRESHOLD = 0.05
MAX_CELLS_PER_TYPE = 5000

# ---------------------------------------------------------------- CCl4 liver (GSE212039)
CCL4_SAMPLES = {"RS045": "GSM6507612", "RS046": "GSM6507613"}
CCL4_URL = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6507nnn/{gsm}/suppl/{gsm}_{name}_filtered_feature_bc_matrix.h5"
CCL4_QC = dict(min_genes=200, max_pct_mt=20, n_hvg=3000, n_pcs=30, leiden_resolution=0.8, sub_resolution=0.5)
DOUBLET_RATE_PER_1000 = 0.008   # expected 10x Chromium multiplet rate per 1,000 recovered cells
# Annotation of the Leiden clusters from marker genes
CCL4_FIXED = {"0": "hepatocyte", "6": "hepatocyte", "7": "hepatocyte", "8": "hepatocyte", "9": "hepatocyte",
              "12": "hepatocyte", "15": "hepatocyte", "1": "B cell", "5": "hepatic stellate cell",
              "10": "neutrophil", "11": "endothelial cell of hepatic sinusoid", "13": "monocyte",
              "14": "plasmacytoid dendritic cell", "16": "cholangiocyte"}
CCL4_EXCLUDE = {"4", "17"}   # erythroid cells; endothelial-Kupffer doublets
# (cluster, genes, name of the subclusters with high expression, name of the others)
CCL4_SPLITS = [("2", ["Clec4f", "Vsig4"], "Kupffer cell", "macrophage"),
               ("3", ["Cd3e"], "T cell", "natural killer cell")]
CCL4_SHOW = ["Clec4f", "Vsig4", "Marco", "Ccr2", "Cx3cr1", "Ly6c2", "Cd3e", "Cd8a", "Cd4", "Nkg7", "Klrb1c", "Gzma"]
CCL4_CL = {"hepatocyte": "CL:0000182", "B cell": "CL:0000236", "hepatic stellate cell": "CL:0000632",
           "neutrophil": "CL:0000775", "endothelial cell of hepatic sinusoid": "CL:1000398", "monocyte": "CL:0000576",
           "plasmacytoid dendritic cell": "CL:0000784", "cholangiocyte": "CL:1000488", "Kupffer cell": "CL:0000091",
           "macrophage": "CL:0000235", "T cell": "CL:0000084", "natural killer cell": "CL:0000623"}

# ---------------------------------------------------------------- normal liver (Liver Cell Atlas)
LCA_BASE = "https://www.livercellatlas.org/data_files/toDownload/"
LCA_ZIP, LCA_ANNOT = "rawData_mouseStSt.zip", "annot_mouseStStAll.csv"
LCA_EXCLUDE_TYPE_SAMPLES = ["nucSeq"]
LIVER_TYPE_MAP = {"Hepatocytes": "hepatocyte", "Endothelial cells": "endothelial cell of hepatic sinusoid",
                  "Kupffer cells": "Kupffer cell", "Monocytes & Monocyte-derived cells": "monocyte",
                  "T cells": "T cell", "pDCs": "plasmacytoid dendritic cell", "B cells": "B cell",
                  "cDC1s": "conventional dendritic cell", "cDC2s": "conventional dendritic cell",
                  "Mig. cDCs": "conventional dendritic cell", "Fibroblasts": "hepatic stellate cell",
                  "Neutrophils": "neutrophil", "ILC1s": "group 1 innate lymphoid cell",
                  "NK cells": "natural killer cell", "Cholangiocytes": "cholangiocyte", "Basophils": "basophil",
                  "HsPCs": None}
LIVER_CL = {"hepatocyte": "CL:0000182", "endothelial cell of hepatic sinusoid": "CL:1000398",
            "Kupffer cell": "CL:0000091", "monocyte": "CL:0000576", "T cell": "CL:0000084",
            "plasmacytoid dendritic cell": "CL:0000784", "B cell": "CL:0000236",
            "conventional dendritic cell": "CL:0000990", "hepatic stellate cell": "CL:0000632",
            "neutrophil": "CL:0000775", "group 1 innate lymphoid cell": "CL:0001067",
            "natural killer cell": "CL:0000623", "cholangiocyte": "CL:1000488", "basophil": "CL:0000767"}

# ---------------------------------------------------------------- normal brain (Tabula Muris Senis)
TMS_URL = "https://ndownloader.figshare.com/files/23939711"   # figshare 8273102, official raw object for scanpy
TMS_FILE, TMS_SIZE = "tabula-muris-senis-facs-official-raw-obj.h5ad", 2365256176
TMS_TISSUES = ["Brain_Myeloid", "Brain_Non-Myeloid"]
TMS_AGES = ["3m"]
BRAIN_TYPE_MAP = {"microglial cell": "microglial cell", "endothelial cell": "endothelial cell",
                  "oligodendrocyte": "oligodendrocyte", "astrocyte": "astrocyte", "brain pericyte": "brain pericyte",
                  "neuron": "neuron", "interneuron": "neuron", "medium spiny neuron": "neuron",
                  "oligodendrocyte precursor cell": "oligodendrocyte precursor cell", "macrophage": "macrophage",
                  "neuronal stem cell": "neuronal stem cell", "Bergmann glial cell": "Bergmann glial cell",
                  "T cell": "T cell", "CD8-positive, alpha-beta T cell": "T cell", "mature NK T cell": "T cell",
                  "ependymal cell": None, "neuroepithelial cell": None}
BRAIN_CL = {"microglial cell": "CL:0000129", "endothelial cell": "CL:0000115", "oligodendrocyte": "CL:0000128",
            "astrocyte": "CL:0000127", "brain pericyte": "CL:2000043", "neuron": "CL:0000540",
            "oligodendrocyte precursor cell": "CL:0002453", "macrophage": "CL:0000235",
            "neuronal stem cell": "CL:0000047", "Bergmann glial cell": "CL:0000644", "T cell": "CL:0000084"}

CL = {"ccl4": CCL4_CL, "liver": LIVER_CL, "brain": BRAIN_CL}


def download(url: str, dst: Path, size: int | None = None, max_retries: int = 20) -> Path:
    """Download ``url`` to ``dst`` (skipped if it exists), resuming an interrupted transfer with HTTP Range."""
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    if size is None:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            size = int(r.headers["Content-Length"])
    for attempt in range(max_retries):
        done = part.stat().st_size if part.exists() else 0
        if done == size:
            break
        print(f"Downloading {dst.name}: {done}/{size} bytes (attempt {attempt + 1})", flush=True)
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(req) as r, open(part, "ab" if done else "wb") as f:
                if done and r.status != 206:
                    raise RuntimeError(f"The server ignored the Range request (status {r.status})")
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except (OSError, urllib.error.URLError) as e:
            print(f"Interrupted: {e}", flush=True)
    if part.stat().st_size != size:
        raise RuntimeError(f"{dst.name}: incomplete after {max_retries} attempts ({part.stat().st_size}/{size})")
    os.replace(part, dst)
    return dst


def _normalize(ad):
    import scanpy as sc
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)


# ---------------------------------------------------------------- CCl4
def scrublet_doublets(a):
    """Scrublet on one sample (QC-passed raw counts). The top-N cells by doublet score are doublets, with
    N = round(n_cells x rate) and rate = DOUBLET_RATE_PER_1000 x n_cells / 1000. Returns (score, is_doublet, summary)."""
    import scanpy as sc
    sc.pp.scrublet(a, random_state=SEED)
    score = a.obs["doublet_score"].to_numpy()
    rate = DOUBLET_RATE_PER_1000 * a.n_obs / 1000
    n = int(round(a.n_obs * rate))
    order = np.argsort(-score, kind="stable")
    is_dbl = np.zeros(a.n_obs, dtype=bool)
    is_dbl[order[:n]] = True
    info = dict(n_cells=a.n_obs, expected_rate=rate, n_removed=n, threshold_score=float(score[order[n - 1]]),
                n_auto=int(a.obs["predicted_doublet"].sum()), auto_threshold=float(a.uns["scrublet"]["threshold"]))
    return score, is_dbl, info


def ccl4_cluster(data_dir: Path, out_dir: Path):
    """QC, merge of the two mice, normalization, HVG (per sample), PCA, neighbours, Leiden and UMAP."""
    import scanpy as sc
    q = CCL4_QC
    adatas, qc, dbl, dsum = [], [], [], []
    for name, gsm in CCL4_SAMPLES.items():
        url = CCL4_URL.format(gsm=gsm, name=name)
        dst = data_dir / os.path.basename(url)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, str(dst) + ".part")
            os.replace(str(dst) + ".part", dst)
        a = sc.read_10x_h5(dst)
        a.var_names_make_unique()
        a.obs_names = [f"{name}_{b}" for b in a.obs_names]
        a.obs["sample"] = name
        a.var["mt"] = a.var_names.str.startswith("mt-")
        sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
        n0 = a.n_obs
        a = a[(a.obs["n_genes_by_counts"] >= q["min_genes"]) & (a.obs["pct_counts_mt"] < q["max_pct_mt"])].copy()
        qc.append(dict(sample=name, gsm=gsm, cells_before=n0, cells_after=a.n_obs,
                       median_genes_after=float(a.obs["n_genes_by_counts"].median())))
        # doublets on a copy, so that the clustering below uses exactly the QC-passed cells and counts
        score, is_dbl, info = scrublet_doublets(a.copy())
        dbl.append(pd.DataFrame({"cell": a.obs_names, "sample": name, "doublet_score": score, "is_doublet": is_dbl}))
        dsum.append(dict(sample=name, **info))
        adatas.append(a)
    pd.DataFrame(qc).to_csv(out_dir / "qc.csv", index=False)
    print(pd.DataFrame(qc).to_string())
    pd.concat(dbl, ignore_index=True).to_csv(out_dir / "doublets.csv", index=False)
    pd.DataFrame(dsum).to_csv(out_dir / "doublet_summary.csv", index=False)
    print(pd.DataFrame(dsum).to_string())

    ad = sc.concat(adatas, join="inner")
    ad.obs_names_make_unique()
    sc.pp.filter_genes(ad, min_cells=3)
    ad.layers["counts"] = ad.X.copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=q["n_hvg"], batch_key="sample")
    sc.pp.pca(ad, n_comps=q["n_pcs"], mask_var="highly_variable", random_state=SEED)
    sc.pp.neighbors(ad, n_pcs=q["n_pcs"], random_state=SEED)
    sc.tl.leiden(ad, resolution=q["leiden_resolution"], random_state=SEED, flavor="igraph", n_iterations=2,
                 directed=False)
    sc.tl.umap(ad, random_state=SEED)
    return ad


def _split_cluster(ad, cl, genes, high, low, rows):
    import scanpy as sc
    sub = ad[ad.obs["leiden"] == cl].copy()
    sc.pp.neighbors(sub, use_rep="X_pca", random_state=SEED)
    sc.tl.leiden(sub, resolution=CCL4_QC["sub_resolution"], random_state=SEED, flavor="igraph", n_iterations=2,
                 directed=False, key_added="sub")
    expr = pd.DataFrame(sub[:, CCL4_SHOW].X.toarray(), columns=CCL4_SHOW, index=sub.obs_names)
    means = expr.groupby(sub.obs["sub"], observed=True).mean()
    score = means[genes].mean(axis=1)
    thr = (score.max() + score.min()) / 2
    if score.max() - score.min() < 0.5:
        raise ValueError(f"The subclusters of cluster {cl} are not separated by {genes}: {score.to_dict()}")
    label = {s: (high if v >= thr else low) for s, v in score.items()}
    for s in means.index:
        rows.append(dict(cluster=cl, sub=s, n_cells=int((sub.obs["sub"] == s).sum()), score=round(score[s], 2),
                         assigned=label[s], **means.loc[s].round(2).to_dict()))
    return pd.Series(sub.obs["sub"].map(label).astype(str).values, index=sub.obs_names)


def load_ccl4(data_dir: Path, out_dir: Path):
    ad = ccl4_cluster(data_dir, out_dir)
    ad.obs["cell_type"] = ad.obs["leiden"].astype(str).map(CCL4_FIXED)
    rows = []
    for cl, genes, high, low in CCL4_SPLITS:
        lab = _split_cluster(ad, cl, genes, high, low, rows)
        ad.obs.loc[lab.index, "cell_type"] = lab
    pd.DataFrame(rows).to_csv(out_dir / "subclusters.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    dbl = pd.read_csv(out_dir / "doublets.csv")
    if set(dbl["cell"]) != set(ad.obs_names):
        raise ValueError("doublets.csv does not match the QC-passed cells")
    is_dbl = ad.obs_names.isin(dbl.loc[dbl["is_doublet"], "cell"])
    ad = ad[~ad.obs["leiden"].astype(str).isin(CCL4_EXCLUDE) & ~is_dbl].copy()
    if ad.obs["cell_type"].isna().any():
        raise ValueError(f"Unannotated clusters: {sorted(ad.obs.loc[ad.obs['cell_type'].isna(), 'leiden'].unique())}")
    n_cells = ad.obs["cell_type"].value_counts()
    return ad, n_cells


# ---------------------------------------------------------------- normal liver
def load_liver(data_dir: Path):
    import scanpy as sc
    import scipy.io
    zpath = download(LCA_BASE + LCA_ZIP, data_dir / LCA_ZIP)
    annot = download(LCA_BASE + LCA_ANNOT, data_dir / LCA_ANNOT)
    mtx_dir = data_dir / "extracted" / "rawData_mouseStSt" / "countTable_mouseStSt"
    if not mtx_dir.exists():
        if not zipfile.is_zipfile(zpath):
            raise ValueError(f"Not a zip file (failed download?): {zpath}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(data_dir / "extracted")
    an = pd.read_csv(annot)
    unknown = set(an["annot"]) - set(LIVER_TYPE_MAP)
    if unknown:
        raise ValueError(f"Annotations missing from LIVER_TYPE_MAP: {unknown}")
    an = an[~an["typeSample"].isin(LCA_EXCLUDE_TYPE_SAMPLES)]
    an = an.assign(cell_type=an["annot"].map(LIVER_TYPE_MAP)).dropna(subset=["cell_type"])
    n_before = an["cell_type"].value_counts()
    an = (an.groupby("cell_type", group_keys=False)
          .apply(lambda d: d.sample(min(len(d), MAX_CELLS_PER_TYPE), random_state=SEED)))

    barcodes = pd.read_csv(mtx_dir / "barcodes.tsv.gz", header=None)[0]
    genes = pd.read_csv(mtx_dir / "features.tsv.gz", header=None)[0]
    pos = pd.Series(np.arange(len(barcodes)), index=barcodes.values)
    if not pos.index.is_unique or not an["cell"].isin(pos.index).all():
        raise ValueError("The annotated cells do not map one-to-one to the matrix barcodes")
    print(f"Reading the matrix ({len(genes)} genes x {len(barcodes)} cells)", flush=True)
    mat = scipy.io.mmread(mtx_dir / "matrix.mtx.gz").tocsc()
    if mat.shape != (len(genes), len(barcodes)):
        raise ValueError(f"Unexpected matrix shape: {mat.shape}")
    x = mat[:, pos[an["cell"]].values].T.tocsr().astype(np.float32)
    del mat
    ad = sc.AnnData(X=x, obs=an.set_index("cell")[["sample", "annot", "typeSample", "cell_type"]])
    ad.var_names = genes.values
    ad.var_names_make_unique()
    _normalize(ad)
    return ad, n_before


# ---------------------------------------------------------------- normal brain
def load_brain(data_dir: Path):
    import scanpy as sc
    ad = sc.read_h5ad(download(TMS_URL, data_dir / TMS_FILE, size=TMS_SIZE))
    missing = set(TMS_TISSUES) - set(ad.obs["tissue"].astype(str))
    if missing:
        raise ValueError(f"Brain tissues not found: {missing}")
    ad = ad[ad.obs["tissue"].isin(TMS_TISSUES)].copy()
    ad = ad[ad.obs["age"].isin(TMS_AGES)].copy()
    cls = ad.obs["cell_ontology_class"].astype(str)
    unknown = set(cls) - set(BRAIN_TYPE_MAP)
    if unknown:
        raise ValueError(f"Annotations missing from BRAIN_TYPE_MAP: {unknown}")
    ad.obs["cell_type"] = cls.map(BRAIN_TYPE_MAP)
    ad = ad[ad.obs["cell_type"].notna()].copy()
    n_before = ad.obs["cell_type"].value_counts()
    keep = (ad.obs.groupby("cell_type", group_keys=False)
            .apply(lambda d: d.sample(min(len(d), MAX_CELLS_PER_TYPE), random_state=SEED)).index)
    ad = ad[keep].copy()
    small = ad.obs["cell_type"].value_counts()
    small = small[small < MIN_CELLS]
    if len(small):
        raise ValueError(f"Cell types with fewer than {MIN_CELLS} cells: {small.to_dict()}")
    _normalize(ad)
    return ad, n_before


# ---------------------------------------------------------------- reference network
def reference_network(ad, cl: dict, out_dir: Path) -> pd.DataFrame:
    """LIANA rank_aggregate (mouseconsensus) and the undirected cell-type pairs with their significant LR counts."""
    import liana as li
    ad.obs["cell_type"] = ad.obs["cell_type"].astype("category")
    li.mt.rank_aggregate(ad, groupby="cell_type", resource_name="mouseconsensus", expr_prop=EXPR_PROP,
                         min_cells=MIN_CELLS, use_raw=False, n_perms=N_PERMS, seed=SEED, verbose=True)
    res = ad.uns["liana_res"]
    res.to_csv(out_dir / "liana_rank_aggregate.csv", index=False)
    res["sig"] = res["magnitude_rank"] <= PAIR_RANK_THRESHOLD
    cp = res.groupby(["source", "target"], observed=True).agg(
        n_lr=("sig", "size"), n_sig=("sig", "sum"), min_magnitude_rank=("magnitude_rank", "min")).reset_index()
    cp.to_csv(out_dir / "cell_pairs.csv", index=False)
    und = cp[cp["source"] != cp["target"]].copy()
    und["a"] = und[["source", "target"]].min(axis=1)
    und["b"] = und[["source", "target"]].max(axis=1)
    ref = und.groupby(["a", "b"]).agg(n_sig=("n_sig", "sum"),
                                      min_magnitude_rank=("min_magnitude_rank", "min")).reset_index()
    ref["cl_a"] = ref["a"].map(cl)
    ref["cl_b"] = ref["b"].map(cl)
    ref["in_reference"] = ref["n_sig"] > 0
    # Written sorted by n_sig only; later steps break ties by min_magnitude_rank (stable sort on this order)
    ref.sort_values("n_sig", ascending=False).to_csv(out_dir / "reference_pairs.csv", index=False)
    return ref
