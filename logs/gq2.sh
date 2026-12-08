cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
g() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.gexp "$@" sub=3 2>&1 | grep -E "SUB|Error|Traceback" ; }
H=ssp370,ssp126,ssp585
g $H tf=v1 tmode=annual K=50 Kp=50 tag=REF_v1
g $H tag=g_m50
g $H tmode=mquad tag=g_q50
g $H vscale=True tag=g_mv50
g $H K=30 tag=g_m30
g $H K=100 Kp=200 tag=g_m100
echo GQ2 DONE
