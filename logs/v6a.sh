#!/bin/bash
cd "$(dirname "$0")/.."
B="K=160 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95 qdm=1 qs=0.8 qc=0.5"
H=ssp126,ssp370,ssp585
.venv/bin/python -W ignore -m climx_lab.v5 cv $H W05 $B wd=0.5
.venv/bin/python -W ignore -m climx_lab.v5 cv $H W10 $B wd=1.0
.venv/bin/python -W ignore -m climx_lab.v5 cv $H W03 $B wd=0.3
.venv/bin/python -W ignore -m climx_lab.v5 cv $H V0 $B vscale=0
echo DONE
