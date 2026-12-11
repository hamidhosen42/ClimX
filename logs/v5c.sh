r() { t=$1; shift; PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.v5 cv ssp126,ssp370,ssp585 $t "$@" 2>&1 | grep -E "\||Error"; }
r v3ref K=100 Kp=200
r A160 K=160 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95
r A160_rc1 K=160 Kp=220 rct=1 rcp=1 same=0.6 resid=1 tshrink=0.95
r A160_s9 K=160 Kp=220 rct=0.5 rcp=0.5 same=0.9 sdec=2.5 resid=1 rdec=5 tshrink=0.95
r A160_so2 K=160 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95 so2=0.25
r A220 K=220 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95
