cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
g() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.gexp "$@" 2>&1 | grep -E "FULL|Error|Traceback" ; }
g ssp126,ssp585 tag=g_m50
g ssp370,ssp126,ssp585 tmode=mquad tag=g_q50
g ssp370,ssp126,ssp585 K=30 Kp=150 tag=g_m30
g ssp370,ssp126,ssp585 K=100 Kp=200 tag=g_m100
g ssp370,ssp126,ssp585 tf=v1 tmode=annual K=50 Kp=50 tag=v1_sub
echo GQ1 DONE
