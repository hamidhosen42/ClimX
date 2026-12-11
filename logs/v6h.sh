#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q "ASSEMBLED\|Traceback" logs/v6_c.log; do /bin/sleep 15; done
B="Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 qdm=1 qs=0.8 qc=0.5 pw=0 wd=1.0 tw=0.3 tshrink=0.9"
H=ssp126,ssp370,ssp585
.venv/bin/python -W ignore -m climx_lab.v5 cv $H TQ1_K160 $B K=160 tqm=1
.venv/bin/python -W ignore -m climx_lab.v5 cv $H TQ1_K220 $B K=220 tqm=1
.venv/bin/python -W ignore -m climx_lab.v5 cv $H TQ1_K220_wd2 $B K=220 tqm=1 wd=2.0
echo DONE
