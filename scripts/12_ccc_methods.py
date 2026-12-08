"""CCC inference methods of LIANA+ on one dataset, each with its own ligand-receptor resource.

    uv run --project ccc python scripts/12_ccc_methods.py --dataset ccl4

Methods (resource): CellPhoneDB (cellphonedb), CellChat (CellChatDB.mouse of the original package), NATMI
(connectomedb2020), Connectome (ramilowski2015), SingleCellSignalR (lrdb), log2FC and geometric mean
(mouseconsensus); LIANA consensus is the reference network of scripts/08_ccc_scrna.py. Human resources are mapped
to mouse with HCOP. Significance rules: see ``ccbert.ccc.methods``. Needs ``annotated.h5ad`` of scripts/08.
LIANA results that already exist are read instead of recomputed.

Outputs: outputs/ccc/{dataset}/methods/
    liana_{method}.csv   full LIANA results
    pair_scores.csv      method, a, b, n_sig, n_lr, cl_a, cl_b (all methods + rank_aggregate)
    resources.csv        resource, LR pairs before / after the mouse mapping, LR pairs in the data, significance rule

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ccbert.ccc import methods
from ccbert.ccc.scrna import CL, DATASETS, N_PAIRS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--output_root", type=Path, default=Path("outputs/ccc"))
    args = p.parse_args()

    import scanpy as sc

    ds = args.dataset
    cl = CL[ds]
    out = args.output_root / ds / "methods"
    out.mkdir(parents=True, exist_ok=True)
    hcop = methods.hcop_orthologs()
    saved = {m: out / f"liana_{m}.csv" for m in methods.METHODS}
    ad = None
    if not all(f.exists() for f in saved.values()):
        ad = sc.read_h5ad(args.output_root / ds / "scrna" / "annotated.h5ad")
        ad.obs["cell_type"] = ad.obs["cell_type"].astype("category")
        print(f"{ds}: {ad.n_obs} cells, {ad.obs['cell_type'].nunique()} cell types", flush=True)

    scores, info = [], []
    for method, rname in methods.METHODS.items():
        resource, n_before, n_after = methods.get_resource(rname, hcop, args.output_root / "CellChatDB.mouse.rda")
        print(f"{ds} / {method} ({rname}: {n_before} -> {n_after} LR pairs)", flush=True)
        if saved[method].exists():
            res = pd.read_csv(saved[method])
        else:
            res = methods.run_method(ad, method, resource)
            res.to_csv(saved[method], index=False)
        ps, rule = methods.pair_scores(res, method, cl)
        if len(ps) != N_PAIRS[ds]:
            raise ValueError(f"{ds}/{method}: expected {N_PAIRS[ds]} cell-type pairs, got {len(ps)}")
        scores.append(ps)
        n_lr_data = res[["ligand_complex", "receptor_complex"]].drop_duplicates().shape[0]
        info.append(dict(method=method, resource=rname, n_lr_resource=n_before, n_lr_mouse=n_after,
                         n_lr_in_data=n_lr_data, sig_rule=rule, n_sig_total=int(ps["n_sig"].sum())))

    ref = pd.read_csv(args.output_root / ds / "scrna" / "reference_pairs.csv")
    ra = ref[["a", "b", "cl_a", "cl_b", "n_sig"]].assign(method="rank_aggregate", n_lr=np.nan)
    scores.append(ra[["method", "a", "b", "n_sig", "n_lr", "cl_a", "cl_b"]])
    info.append(dict(method="rank_aggregate", resource="mouseconsensus", sig_rule="magnitude_rank <= 0.05",
                     n_sig_total=int(ref["n_sig"].sum())))
    pd.concat(scores, ignore_index=True).to_csv(out / "pair_scores.csv", index=False)
    info = pd.DataFrame(info)
    info.to_csv(out / "resources.csv", index=False)
    print(info.to_string(index=False))


if __name__ == "__main__":
    main()
