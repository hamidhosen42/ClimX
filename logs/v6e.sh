#!/bin/bash
cd "$(dirname "$0")/.."
B="Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 qdm=1 qs=0.8 qc=0.5 pw=0 wd=1.0 tw=0.3"
H=ssp126,ssp370,ssp585
.venv/bin/python -W ignore -m climx_lab.v5 cv $H E_sh09 $B K=160 tshrink=0.9
.venv/bin/python -W ignore -m climx_lab.v5 cv $H E_sh09_K200 $B K=200 tshrink=0.9 wd=1.2
echo DONE
