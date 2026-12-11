#!/bin/bash
cd "$(dirname "$0")/.."
B="K=160 Kp=220 same=0.6 resid=1 qdm=1 qs=0.8 qc=0.5 pw=0 wd=1.0 tw=0.3 tshrink=0.9"
H=ssp126,ssp370,ssp585
.venv/bin/python -W ignore -m climx_lab.v5 cv $H F_v0 $B rct=0.5 rcp=0.5 vscale=0
.venv/bin/python -W ignore -m climx_lab.v5 cv $H F_rc1 $B rct=1.0 rcp=1.0
echo DONE
# full run for the 2026-12-12 slot: CV-best combined config (tw=0.3, tshrink=0.9)
n=0; until PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.v5 run v6_b K=160 Kp=300 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.9 tw=0.3 qdm=1 qs=0.8 qc=0.5 wd=1.0 pw=0 block=500 workers=5; do n=$((n+1)); [ $n -ge 5 ] && exit 1; echo RETRY; /bin/sleep 5; done
PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.assemble submit v6_b && echo ASSEMBLED
