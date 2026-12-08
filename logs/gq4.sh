cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
while pgrep -f gq3.sh >/dev/null; do sleep 20; done
g() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.gexp "$@" sub=3 2>&1 | grep -E "SUB|Error|Traceback" ; }
H=ssp370,ssp126,ssp585
g $H tw=0.5 K=50 tag=tw05
g $H tw=1.0 K=50 tag=tw10
g $H tw=0.5 K=100 Kp=200 vscale=True tag=tw05_k100v
echo GQ4 DONE
