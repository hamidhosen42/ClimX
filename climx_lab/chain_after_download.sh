#!/bin/zsh
# Waits for downloads, then: transpose -> full-res CV (ssp370) -> ssp245 run -> assemble submission.
cd "$(dirname "$0")/.."
while pgrep -f "climx_lab.fetch_full" >/dev/null; do sleep 60; done
echo "[chain] downloads finished $(date)"
for f in data/full_land/*.done.npy; do .venv/bin/python -c "import numpy as np,sys; a=np.load('$f'); sys.exit(0 if a.all() else 1)" || { echo "[chain] INCOMPLETE $f"; exit 1; }; done
.venv/bin/python -W ignore -m climx_lab.transpose_land || exit 1
echo "[chain] transposed $(date)"
.venv/bin/python -W ignore -m climx_lab.full_pipeline ssp370 full_cv370 K=50 workers=5 block=800 || exit 1
.venv/bin/python -W ignore -m climx_lab.assemble cv full_cv370 ssp370
echo "[chain] cv done $(date)"
.venv/bin/python -W ignore -m climx_lab.full_pipeline ssp245 full_analog_k50 K=50 workers=5 block=800 || exit 1
.venv/bin/python -W ignore -m climx_lab.assemble submit full_analog_k50 || exit 1
echo "[chain] ALL DONE $(date)"
