#!/bin/bash
cd "$(dirname "$0")/.."
B="K=160 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 qdm=1 qs=0.8 qc=0.5 pw=0 wd=1.0 tw=0.3 tshrink=0.9"
.venv/bin/python -W ignore -m climx_lab.v5 cv ssp126,ssp370 H0 $B half=0
.venv/bin/python -W ignore -m climx_lab.v5 cv ssp126,ssp370 H1 $B half=1
.venv/bin/python -W ignore -m climx_lab.v5 cv ssp126,ssp370 HF $B
echo DONE
