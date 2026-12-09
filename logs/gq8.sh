cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
g() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.gexp "$@" sub=3 2>&1 | grep -E "SUB|Error|Traceback" ; }
H=ssp370,ssp126
g $H tw=0.5 K=100 Kp=200 vscale=True rct=1 rcp=1 tag=v3_rc1
g $H tw=0.5 K=100 Kp=200 vscale=True rct=0.5 rcp=0.5 tag=v3_rc05
echo GQ8 DONE
