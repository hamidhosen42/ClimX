r() { t=$1; shift; PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.v5 cv ssp126,ssp370,ssp585 $t K=160 Kp=220 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95 "$@" 2>&1 | grep -E "\||Error|Traceback"; }
r Q_s08_c05 qdm=1 qs=0.8 qc=0.5
r Q_s10_c05 qdm=1 qs=1.0 qc=0.5
r Q_s08_c0 qdm=1 qs=0.8 qc=0
r Q_s08_c10 qdm=1 qs=0.8 qc=1.0
echo V5D DONE
