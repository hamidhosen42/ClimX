cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
g() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.gexp "$@" sub=3 2>&1 | grep -E "SUB|Error|Traceback" ; }
H=ssp370,ssp126
g $H tw=0.5 K=150 Kp=300 vscale=True tag=tw05_k150v
g $H tw=0.5 K=100 Kp=300 vscale=True tag=tw05_k100p300v
g $H tw=0.3 K=100 Kp=200 vscale=True tag=tw03_k100v
g $H tw=0.7 K=100 Kp=200 vscale=True tag=tw07_k100v
echo GQ5 DONE
