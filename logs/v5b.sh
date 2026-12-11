r() { t=$1; shift; PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.v5 cv ssp126,ssp370,ssp585 $t K=60 Kp=60 "$@" 2>&1 | grep -E "\||Error"; }
r b60
r so2_05 so2=0.5
r so2_10 so2=1.0
r shr09 tshrink=0.9
r rc05 rct=0.5 rcp=0.5
r same6 same=0.6 resid=1
r tw0 tw=0
r all so2=0.5 tshrink=0.9 rct=0.5 rcp=0.5 same=0.6 resid=1
