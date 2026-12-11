#!/bin/bash
cd "$(dirname "$0")/.."
B="K=160 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95 qdm=1 qs=0.8 qc=0.5 pw=0 wd=1.0"
H=ssp126,ssp370,ssp585
.venv/bin/python -W ignore -m climx_lab.v5 cv $H C_tw03 $B tw=0.3
.venv/bin/python -W ignore -m climx_lab.v5 cv $H C_tw1 $B tw=1.0
.venv/bin/python -W ignore -m climx_lab.v5 cv $H C_sh09 $B tshrink=0.9
echo DONE
