cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
while pgrep -f gq2.sh >/dev/null; do sleep 20; done
g() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.gexp "$@" sub=3 2>&1 | grep -E "SUB|Error|Traceback" ; }
H=ssp370,ssp126,ssp585
g $H mode=fixed K=50 Kp=150 tag=fix50
g $H mode=fixed K=50 Kp=150 tmode=mquad vscale=True tag=fix50qv
g $H mode=fixed K=100 Kp=200 tmode=mquad vscale=True tag=fix100qv
g $H mode=fixedhist K=54 Kp=162 tmode=mquad vscale=True tag=fixh54qv
echo GQ3 DONE
