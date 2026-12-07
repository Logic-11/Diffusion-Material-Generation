#!/bin/bash
# DiffCSP++ environment as used for RESULTS.md (python 3.9.19, torch 2.1.2+cu118, PyG 2.5.2, PL 2.0.3, hydra 1.3.2,
# pymatgen 2024.4.13, pyxtal 0.6.7). Same versions as DiffCSP-PP/environment.yml, but torch / PyG come from the official
# pip wheels instead of conda (much smaller on disk). Not installed: jupyter, pre-commit. Fully non-interactive.
# Usage: bash install_env.sh ENV_PREFIX        e.g.  bash install_env.sh $HOME/envs/diffcsp_pp
set -e
E=${1:?usage: install_env.sh ENV_PREFIX}; HERE=$(cd "$(dirname "$0")" && pwd)
export PIP_NO_INPUT=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mamba create -y -q -p "$E" -c conda-forge python=3.9.19 pip setuptools=68.2.2 wheel=0.41.2 < /dev/null   # or: conda create -y ...
P=$E/bin/pip
$P install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
$P install torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
$P install torch_geometric==2.5.2 pytorch-lightning==2.0.3 lightning-utilities==0.9.0 torchmetrics==1.1.2 "numpy<2.0" \
  joblib==1.4.0 psutil==5.9.0 pysocks==1.7.1 pyyaml==6.0.1 requests==2.31.0 sympy==1.12 typing-extensions==4.9.0 yarl==1.9.3
$P install -r "$HERE/requirements_pip.txt"
"$E/bin/python" -c "import torch, torch_scatter, torch_geometric, pytorch_lightning as pl, hydra, pymatgen.core, pyxtal; print('versions', torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch_geometric.__version__, pl.__version__, hydra.__version__)"
$P check || true
echo ENV_CREATE_OK
