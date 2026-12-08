#!/bin/zsh
# Full-res CV (ssp370) -> ssp245 run -> assemble submission.
cd "$(dirname "$0")/.."
.venv/bin/python -W ignore -m climx_lab.full_pipeline ssp370 full_cv370 K=50 workers=5 block=800 || exit 1
.venv/bin/python -W ignore -m climx_lab.assemble cv full_cv370 ssp370
echo "[chain] cv done $(date)"
.venv/bin/python -W ignore -m climx_lab.full_pipeline ssp245 full_analog_k50 K=50 workers=5 block=800 || exit 1
.venv/bin/python -W ignore -m climx_lab.assemble submit full_analog_k50 || exit 1
echo "[chain] ALL DONE $(date)"
