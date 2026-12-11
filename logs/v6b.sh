#!/bin/bash
cd "$(dirname "$0")/.."
B="K=160 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95 qdm=1 qs=0.8 qc=0.5 pw=0"
H=ssp126,ssp370,ssp585
.venv/bin/python -W ignore -m climx_lab.v5 cv $H T10 $B wd=1.0
.venv/bin/python -W ignore -m climx_lab.v5 cv $H T07 $B wd=0.7
.venv/bin/python -W ignore -m climx_lab.v5 cv $H T07K220 $B wd=0.7 K=220
.venv/bin/python -W ignore -m climx_lab.v5 cv $H T15 $B wd=1.5
echo DONE
