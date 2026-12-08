#!/bin/bash
# R environment for the original CellChat (scripts/13_ccc_cellchat_r.py), built with micromamba.
#
#   bash scripts/ccc/setup_cellchat_env.sh            # creates envs/cellchat (CELLCHAT_ENV_ROOT to change envs/)
#
# Dependencies come from conda-forge / bioconda builds with R 4.5, except three installed inside R:
#   ComplexHeatmap  from Bioconductor (the bioconda build was made for an old R and does not load)
#   NMF             from CRAN (conda-forge has 0.21.0; CellChat needs >= 0.23.0)
#   CellChat        jinworks/CellChat at a pinned commit, and presto (fast Wilcoxon test used by
#                   identifyOverExpressedGenes) at a pinned commit
# All conda dependencies are installed in one `create` so that R is not upgraded afterwards. The environment is not
# activated, so its bin/ is put on PATH for the compilers. An existing environment with CellChat only gets presto.
set -euo pipefail
echo "host $(hostname), CPU $(uname -m)"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_ROOT="${CELLCHAT_ENV_ROOT:-${REPO_ROOT}/envs}"
ENV_DIR="${ENV_ROOT}/cellchat"
MAMBA_DIR="${ENV_ROOT}/micromamba"
CELLCHAT_SHA="75253cd0c9e68410e6e721a6d3a0419a1d7e358f"   # 2026-03-04, version 2.2.0.9001
PRESTO_SHA="b5df6ee6097eb62522f2e557aa93ac21bab2d05f"     # 2026-09-20

if [ -e "${ENV_DIR}/bin/Rscript" ] && "${ENV_DIR}/bin/Rscript" -e 'library(CellChat)' >/dev/null 2>&1; then
    echo "CellChat environment exists: ${ENV_DIR}"
    export PATH="${ENV_DIR}/bin:${PATH}"
    "${ENV_DIR}/bin/Rscript" -e "
if (!requireNamespace('presto', quietly = TRUE)) {
  options(repos = c(CRAN = 'https://cloud.r-project.org'))
  remotes::install_github('immunogenomics/presto@${PRESTO_SHA}', upgrade = 'never', dependencies = c('Depends', 'Imports', 'LinkingTo'))
}
library(presto)
cat('CellChat', as.character(packageVersion('CellChat')), ' presto', as.character(packageVersion('presto')), '\n')
"
    exit 0
fi
if [ -e "${ENV_DIR}" ]; then
    echo "Removing an environment without CellChat: ${ENV_DIR}"
    rm -rf "${ENV_DIR}"
fi

mkdir -p "${MAMBA_DIR}"
if [ ! -x "${MAMBA_DIR}/bin/micromamba" ]; then
    case "$(uname -m)" in
        x86_64) PLATFORM="linux-64" ;;
        aarch64) PLATFORM="linux-aarch64" ;;
        *) echo "Unsupported CPU: $(uname -m)" >&2; exit 1 ;;
    esac
    curl -fsSL "https://micro.mamba.pm/api/micromamba/${PLATFORM}/latest" -o "${MAMBA_DIR}/micromamba.tar.bz2"
    tar -xjf "${MAMBA_DIR}/micromamba.tar.bz2" -C "${MAMBA_DIR}" bin/micromamba
fi
MM="${MAMBA_DIR}/bin/micromamba"
export MAMBA_ROOT_PREFIX="${MAMBA_DIR}/root"
"${MM}" --version

"${MM}" create -y -p "${ENV_DIR}" -c conda-forge -c bioconda --strict-channel-priority \
    r-base=4.5 r-remotes r-biocmanager r-dplyr r-igraph r-ggplot2 r-future r-future.apply r-pbapply r-irlba \
    r-ggalluvial r-stringr r-svglite r-matrix r-ggrepel r-circlize r-rcolorbrewer r-cowplot \
    r-rspectra r-rcpp r-rcppeigen r-reticulate r-scales r-sna r-reshape2 r-fnn r-shape r-magrittr \
    r-patchwork r-colorspace r-plyr r-ggpubr r-ggnetwork r-plotly r-shiny r-bslib r-collapse \
    r-registry r-rngtools r-cluster r-gridbase r-digest r-foreach r-doparallel r-codetools \
    r-getoptlong r-globaloptions r-clue r-png r-matrixstats r-iterators \
    bioconductor-biobase bioconductor-biocgenerics bioconductor-biocneighbors bioconductor-iranges \
    bioconductor-s4vectors \
    compilers make pkg-config

export PATH="${ENV_DIR}/bin:${PATH}"
command -v x86_64-conda-linux-gnu-c++ || command -v aarch64-conda-linux-gnu-c++ || { echo "No C++ compiler in the environment" >&2; exit 1; }

"${ENV_DIR}/bin/Rscript" -e "
options(repos = c(CRAN = 'https://cloud.r-project.org'))
cat('R', R.version.string, '\n')
BiocManager::install('ComplexHeatmap', update = FALSE, ask = FALSE)
install.packages('NMF')
if (packageVersion('NMF') < '0.23.0') stop('NMF >= 0.23.0 is required')
library(ComplexHeatmap)
cat('NMF', as.character(packageVersion('NMF')), ' ComplexHeatmap', as.character(packageVersion('ComplexHeatmap')), '\n')
remotes::install_github('jinworks/CellChat@${CELLCHAT_SHA}', upgrade = 'never', dependencies = c('Depends', 'Imports', 'LinkingTo'))
library(CellChat)
cat('CellChat', as.character(packageVersion('CellChat')), '\n')
remotes::install_github('immunogenomics/presto@${PRESTO_SHA}', upgrade = 'never', dependencies = c('Depends', 'Imports', 'LinkingTo'))
library(presto)
"
"${ENV_DIR}/bin/Rscript" -e 'sessionInfo()'
