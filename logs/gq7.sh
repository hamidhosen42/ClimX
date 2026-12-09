cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
g() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.gexp "$@" sub=3 2>&1 | grep -E "SUB|Error|Traceback" ; }
H=ssp370,ssp126
g $H tw=0.5 K=100 Kp=200 tq=11 tag=v3_tq11
g $H tw=0.5 K=100 Kp=200 tq=11 vscale=True tag=v3_tq11v
echo GQ7 DONE
