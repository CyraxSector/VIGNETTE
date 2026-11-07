#!/bin/bash -l
# Create the training environment on ULHPC iris. Modules exist only on compute nodes, so run it in a short job:
#   srun -p interactive --qos debug -G 1 -c 4 --time 00:30:00 bash -l hpc/setup_env.sh
# PyTorch comes from the CUDA 12.6 index: the default PyPI wheel (CUDA 13.0) has no kernels for the V100 (sm_70).
set -euo pipefail
VENV=${VIGNETTE_VENV:-$HOME/venvs/vignette}

module load lang/Python/3.11.5-GCCcore-13.2.0
if [ ! -e "$VENV" ]; then
    python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q torch==2.12.0 --index-url https://download.pytorch.org/whl/cu126
pip install -q numpy==2.2.6 scipy==1.14.1 scikit-learn==1.7.2 pandas==2.3.3 duckdb==1.5.6 tqdm==4.68.2 pytest==6.2.5 \
    statsmodels==0.14.6 joblib==1.5.3

python - <<'PY'
import torch
assert torch.cuda.is_available(), 'no GPU visible'
cc = 'sm_%d%d' % torch.cuda.get_device_capability(0)
assert cc in torch.cuda.get_arch_list(), f'{cc} not supported by this PyTorch build'
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'on', torch.cuda.get_device_name(0), cc)
PY
