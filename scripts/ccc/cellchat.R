# scripts/ccc/cellchat.R
# The original CellChat (jinworks/CellChat, pinned commit; environment of scripts/ccc/setup_cellchat_env.sh) on the
# normalized expression written by scripts/13_ccc_cellchat_r.py.
# Usage: Rscript cellchat.R <in_dir> <out_dir> <min_cells> <seed>
#   in_dir:  matrix.mtx (genes x cells, normalized + log1p), genes.tsv, meta.csv (cell, cell_type)
#   out_dir: lr.csv (all interactions of subsetCommunication(thresh = 1): source, target, ligand, receptor, prob,
#            pval, ...), session_info.txt
# Standard workflow of the CellChat tutorial: CellChatDB.mouse (Secreted Signaling, ECM-Receptor, Cell-Cell
# Contact), triMean, population.size = FALSE.
suppressPackageStartupMessages({
  library(CellChat)
  library(Matrix)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) stop("Usage: <in_dir> <out_dir> <min_cells> <seed>")
in_dir <- args[1]; out_dir <- args[2]; min_cells <- as.integer(args[3]); seed <- as.integer(args[4])
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

x <- readMM(file.path(in_dir, "matrix.mtx"))
genes <- readLines(file.path(in_dir, "genes.tsv"))
meta <- read.csv(file.path(in_dir, "meta.csv"), stringsAsFactors = FALSE)
if (nrow(x) != length(genes) || ncol(x) != nrow(meta)) stop("The matrix shape does not match genes / meta")
x <- as(x, "CsparseMatrix")
rownames(x) <- genes
colnames(x) <- meta$cell
rownames(meta) <- meta$cell
meta$cell_type <- factor(meta$cell_type)
cat("[Info]", ncol(x), "cells,", nlevels(meta$cell_type), "cell types\n")

cc <- createCellChat(object = x, meta = meta, group.by = "cell_type")
db <- subsetDB(CellChatDB.mouse, search = c("Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact"), key = "annotation")
cc@DB <- db
cc <- subsetData(cc)
future::plan("sequential")
cc <- identifyOverExpressedGenes(cc)
cc <- identifyOverExpressedInteractions(cc)
set.seed(seed)
cc <- computeCommunProb(cc, type = "triMean", population.size = FALSE, seed.use = seed)
cc <- filterCommunication(cc, min.cells = min_cells)
lr <- subsetCommunication(cc, thresh = 1)
cat("[Info] LR rows:", nrow(lr), ", pval <= 0.05:", sum(lr$pval <= 0.05), "\n")
write.csv(lr, file.path(out_dir, "lr.csv"), row.names = FALSE)
writeLines(c(paste("CellChat", as.character(packageVersion("CellChat"))), capture.output(sessionInfo())),
           file.path(out_dir, "session_info.txt"))
